"""Compute-vs-quality benchmark: PyTorch side (NAR-GT + classical solvers).

Produces, per (model, T) cell on ACS L4 24 GB GPU:
  - Nash gap (mean / median / p95 / max) on the first --n-eval EIS test games.
  - Inference wall-clock (median / p5 / p95 ms per game, amortised in a fixed
    batch).

Produces, per (solver, T) cell:
  - Per-iteration Nash gap curve `gap_per_iter[k]` for k = 0..K_max.
  - Per-iteration wall-clock `ms_per_iter_per_game` from the full K_max run.
  - Optional uniformity-check timings at K in {10, 100, K_max} to verify
    per-iter cost is linear (used to certify ms_per_iter is well-defined).

JAX-trained NfgT is handled in a sibling script `bench_compute_quality_jax.py`
because it lives in a separate venv (`venv-nfgt`) and uses a different CUDA
context. Both scripts emit the same JSON schema so the plotter is family-
agnostic.

Design locks (see task #20):
  - Aligned with Table 5.4 (`tab:selfsup_results_2p`).
  - Same n-eval slice used by quality AND solver gap curves (asserted in
    plotter). Same hardware. Excluded from timed region: checkpoint loading,
    test-set loading, PyG batch construction (built once before timing loop),
    CPU<->GPU transfers, result `.cpu()` pulls, solver Nash-gap recomputation.
  - OMWU canonical eta: T=5 -> 0.1, T=16 -> 0.05, T=64 -> 0.05 (matches
    plot_nar_vs_solver_pairs_grid.py:39, which is what Figures 5.4/5.5 use).
  - Solver convention: FP Cesaro, OMWU last-iterate, RM+ Cesaro.

Usage
-----
  source venv/bin/activate
  python -u scripts/eval/bench_compute_quality_torch.py \
      --T-values 5 16 64 --batch-size 512 --n-eval 10000 \
      --solver-k-max 1000 --warmup 10 --repeats 50 --uniformity-check \
      --out-dir results/compute_quality

  # Smoke test (faster):
  python -u scripts/eval/bench_compute_quality_torch.py \
      --T-values 5 --batch-size 64 --n-eval 200 --solver-k-max 50 \
      --warmup 3 --repeats 5 --out-dir /tmp/cq_smoke
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Batch, Data

current_file = Path(__file__).resolve()
project_root = current_file.parent.parent.parent
sys.path.insert(0, str(project_root))

from src.models.gnn import NARGNN
from src.data.torch_traces import TRACE_GENERATORS


# ----- Canonical convention (matches plot_nar_vs_solver_pairs_grid.py:39) -----

OMWU_ETA = {5: 0.1, 16: 0.05, 64: 0.05}
SOLVER_CESARO = {'fp': True, 'omwu': False, 'rmplus': True}
SOLVER_LABEL = {
    'fp':     'FP (Cesàro)',
    'omwu':   'OMWU (last-iter)',
    'rmplus': 'RM+ (Cesàro)',
}

NARGNN_BASE = Path('results/exp_nargnn_eis_scaled')


# ----- Helpers ---------------------------------------------------------------

def build_pyg_batch(payoffs: torch.Tensor, device: torch.device) -> Batch:
    """payoffs: [B, 2, T, T] -> PyG Batch matching BimatrixGraphDataset format.
    Identical bipartite skeleton across all games of size T; computed once."""
    B, _, T, _ = payoffs.shape
    p1_nodes = torch.tensor([[1.0, 0.0]], device=device).repeat(T, 1)
    p2_nodes = torch.tensor([[0.0, 1.0]], device=device).repeat(T, 1)
    x_per = torch.cat([p1_nodes, p2_nodes], dim=0)
    src_fwd = torch.arange(T, device=device).repeat_interleave(T)
    dst_fwd = torch.arange(T, device=device).repeat(T) + T
    edge_index_fwd = torch.stack([src_fwd, dst_fwd], dim=0)
    edge_index_bwd = torch.stack([dst_fwd, src_fwd], dim=0)
    edge_index_per = torch.cat([edge_index_fwd, edge_index_bwd], dim=1)

    data_list = []
    for b in range(B):
        A = payoffs[b, 0]
        Bm = payoffs[b, 1]
        edge_attr_fwd = torch.stack([A.reshape(-1), Bm.reshape(-1)], dim=1)
        edge_attr_bwd = edge_attr_fwd.clone()
        edge_attr = torch.cat([edge_attr_fwd, edge_attr_bwd], dim=0)
        data_list.append(Data(x=x_per, edge_index=edge_index_per, edge_attr=edge_attr))
    return Batch.from_data_list(data_list)


def nash_gap_torch(p1: torch.Tensor, p2: torch.Tensor,
                   A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Per-game Nash gap. Matches scripts/eval/eval_nargnn_on_eis.py."""
    u1 = torch.einsum('bi,bij,bj->b', p1, A, p2)
    br1 = torch.einsum('bij,bj->bi', A, p2).amax(dim=-1)
    u2 = torch.einsum('bi,bij,bj->b', p1, B, p2)
    br2 = torch.einsum('bi,bij->bj', p1, B).amax(dim=-1)
    return torch.relu(torch.maximum(br1 - u1, br2 - u2))


def find_nargnn_ckpt(
    T: int, H: int, K: int, seed: int, base_dir: Path = NARGNN_BASE,
) -> Optional[Path]:
    """Try both `_200000_` and `_200k_` suffix variants."""
    for suf in ('200000', '200k'):
        p = base_dir / (
            f"nargnn_T{T}_D32_H{H}_K{K}_s{seed}_"
            f"nargnn_D32_H{H}_K{K}_intermed_l1_0p5_{suf}_params.pt"
        )
        if p.exists():
            return p
    return None


def assert_nargnn_sidecar(ckpt_path: Path, expected: dict) -> dict:
    """Load _params.config.json next to checkpoint; assert config matches.
    Returns the full args dict so it can be embedded in the output JSON."""
    cfg_path = ckpt_path.with_suffix('.config.json')
    if not cfg_path.exists():
        raise FileNotFoundError(f"missing sidecar: {cfg_path}")
    d = json.loads(cfg_path.read_text())
    args = d.get('args', {})
    for k, want in expected.items():
        got = args.get(k)
        # Older sidecars may omit algo_trace_source; treat that as "none".
        if k == 'algo_trace_source' and got in (None, 'none'):
            continue
        if got != want:
            raise AssertionError(
                f"sidecar config mismatch on {k}: got {got!r}, want {want!r}\n"
                f"  ckpt: {ckpt_path.name}\n  sidecar: {cfg_path.name}"
            )
    return args


# ----- Timing wrappers -------------------------------------------------------

def _time_calls(call_fn, warmup: int, reps: int, device: torch.device):
    is_cuda = device.type == 'cuda'
    with torch.no_grad():
        for _ in range(warmup):
            _ = call_fn()
        if is_cuda:
            torch.cuda.synchronize()
        times_ms = []
        for _ in range(reps):
            if is_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = call_fn()
            if is_cuda:
                torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times_ms)
    return {
        'median_ms_per_call': float(np.median(arr)),
        'p5_ms_per_call':     float(np.percentile(arr, 5)),
        'p95_ms_per_call':    float(np.percentile(arr, 95)),
        'mean_ms_per_call':   float(np.mean(arr)),
        'std_ms_per_call':    float(np.std(arr)),
        'reps': len(arr),
        'warmup': warmup,
    }


# ----- NAR-GT bench ----------------------------------------------------------

@dataclass
class NarGntCell:
    T: int
    H: int
    K: int
    seed: int
    ckpt_path: Path


def bench_nargnn_cell(cell: NarGntCell, payoffs_full: torch.Tensor,
                      batch_size: int, n_eval: int, warmup: int, reps: int,
                      device: torch.device, eval_batch: int) -> dict:
    # Sidecar config assertion (load fails loudly on mismatch).
    expected = dict(
        dim=cell.T, heads=cell.H, num_steps=cell.K, seed=cell.seed,
        hidden=32, intermediate_loss_weight=0.5, max_updates=200000,
        algo_trace_source='none',
    )
    args = assert_nargnn_sidecar(cell.ckpt_path, expected)

    # Build model and load weights.
    model = NARGNN(
        input_node_dim=2, input_edge_dim=2,
        hidden_dim=32, heads=cell.H, dropout=0.0,
        use_gru=True, use_reinject=True,
    ).to(device)
    state = torch.load(cell.ckpt_path, map_location=device, weights_only=False)
    if isinstance(state, dict) and 'params' in state:
        state = state['params']
    model.load_state_dict(state)
    model.eval()
    params = int(sum(p.numel() for p in model.parameters()))

    # Quality on payoffs[:n_eval] (chunked at eval_batch).
    with torch.no_grad():
        gaps = []
        for s in range(0, n_eval, eval_batch):
            e = min(s + eval_batch, n_eval)
            chunk = payoffs_full[s:e].to(device)
            batch = build_pyg_batch(chunk, device)
            traj = model(batch, steps=cell.K)            # [B*2T, steps]
            logits = traj[..., -1].view(e - s, 2 * cell.T)
            p1 = F.softmax(logits[:, :cell.T], dim=-1)
            p2 = F.softmax(logits[:, cell.T:], dim=-1)
            g = nash_gap_torch(p1, p2, chunk[:, 0], chunk[:, 1])
            gaps.append(g.detach().cpu())
    quality_arr = torch.cat(gaps).numpy()
    quality = {
        'n_games':         int(quality_arr.shape[0]),
        'nash_gap_mean':   float(quality_arr.mean()),
        'nash_gap_median': float(np.median(quality_arr)),
        'nash_gap_p95':    float(np.percentile(quality_arr, 95)),
        'nash_gap_max':    float(quality_arr.max()),
    }

    # Timing: PyG batch built ONCE before timed loop. Excluded from timed region:
    # checkpoint loading (above), CPU<->GPU transfer (here), graph construction
    # (here), result decode (only forward pass is timed).
    timing_payoffs = payoffs_full[:batch_size].to(device)
    timing_batch = build_pyg_batch(timing_payoffs, device)

    def fwd():
        return model(timing_batch, steps=cell.K)

    timing = _time_calls(fwd, warmup=warmup, reps=reps, device=device)
    ms_per_game = timing['median_ms_per_call'] / batch_size

    return {
        'family':       'NAR-GT',
        'config_short': f'H{cell.H}_K{cell.K}',
        'T':            cell.T,
        'H':            cell.H,
        'K':            cell.K,
        'seed':         cell.seed,
        'params':       params,
        'ckpt_path':    str(cell.ckpt_path),
        'sidecar_args': args,
        'batch_size':   batch_size,
        'n_eval':       n_eval,
        'quality':      quality,
        'timing':       timing,
        'ms_per_game_median': ms_per_game,
        'dtype':        'float32',
    }


# ----- Solver bench ----------------------------------------------------------

@torch.no_grad()
def solver_gap_curve(payoffs_full: torch.Tensor, teacher: str,
                     K_max: int, eta: float, batch_size: int,
                     n_eval: int, device: torch.device) -> np.ndarray:
    """Mean Nash gap over payoffs[:n_eval] at each iterate k = 0..K_max.
    Chunks at batch_size for memory bound; population mean is accumulated.

    Uses a *streaming Cesaro* update so total work is O(K) per chunk, not
    the naive O(K^2) from recomputing trace[:, 1:k+1].mean(dim=1) at each k.
    """
    fn = TRACE_GENERATORS[teacher]
    cesaro = SOLVER_CESARO[teacher]
    sum_gap = np.zeros(K_max + 1, dtype=np.float64)
    n_seen = 0
    for s in range(0, n_eval, batch_size):
        e = min(s + batch_size, n_eval)
        chunk = payoffs_full[s:e].to(device)
        A_p, Bm_p = chunk[:, 0], chunk[:, 1]
        trace = fn(chunk, num_steps=K_max, eta=eta, stride=1)
        # trace[:, k, p] is the k-th iterate strategy for player p.
        # k = 0 is the uniform-init point (always last-iterate).
        p1_0, p2_0 = trace[:, 0, 0], trace[:, 0, 1]
        g0 = nash_gap_torch(p1_0, p2_0, A_p, Bm_p)
        sum_gap[0] += float(g0.sum().cpu())

        if cesaro:
            # Streaming running mean of iterates 1..k.
            run_p1 = torch.zeros_like(p1_0)
            run_p2 = torch.zeros_like(p2_0)
            for k in range(1, K_max + 1):
                # running mean update: m_k = m_{k-1} * (k-1)/k + x_k / k
                run_p1.mul_((k - 1) / k).add_(trace[:, k, 0], alpha=1.0 / k)
                run_p2.mul_((k - 1) / k).add_(trace[:, k, 1], alpha=1.0 / k)
                g = nash_gap_torch(run_p1, run_p2, A_p, Bm_p)
                sum_gap[k] += float(g.sum().cpu())
        else:
            # Last-iterate at each step k.
            for k in range(1, K_max + 1):
                p1, p2 = trace[:, k, 0], trace[:, k, 1]
                g = nash_gap_torch(p1, p2, A_p, Bm_p)
                sum_gap[k] += float(g.sum().cpu())

        n_seen += chunk.shape[0]
        del trace
    return sum_gap / max(n_seen, 1)


def bench_solver_cell(teacher: str, T: int, payoffs_full: torch.Tensor,
                      K_max: int, batch_size: int, n_eval: int,
                      warmup: int, reps: int, device: torch.device,
                      uniformity_check: bool) -> dict:
    eta = OMWU_ETA[T]
    fn = TRACE_GENERATORS[teacher]

    # Timing batch (already resident on device).
    timing_batch = payoffs_full[:batch_size].to(device)

    # Headline timing: K_max iterations with FINAL-ONLY snapshot.
    # `num_steps=1, stride=K_max` -> total_iters = K_max, trace shape
    # [B, 2, 2, T] (initial + final). This matches what a MARL practitioner
    # would actually run: do k iterations, read out the final strategy.
    # The full-trace gap-curve run (below) is for QUALITY only, not timed.
    def headline_run():
        return fn(timing_batch, num_steps=1, eta=eta, stride=K_max)

    timing = _time_calls(headline_run, warmup=warmup, reps=reps, device=device)
    ms_per_iter_per_game = (
        timing['median_ms_per_call'] / (K_max * batch_size)
    )

    uniformity = None
    if uniformity_check:
        per_K = {}
        for K_probe in (10, 100, K_max):
            def call_K(K=K_probe):
                return fn(timing_batch, num_steps=1, eta=eta, stride=K)
            t = _time_calls(call_K, warmup=2, reps=5, device=device)
            per_K[K_probe] = {
                'median_ms_per_call': t['median_ms_per_call'],
                'ms_per_iter_per_game':
                    t['median_ms_per_call'] / (K_probe * batch_size),
            }
        ref = per_K[K_max]['ms_per_iter_per_game']
        max_dev = max(abs(v['ms_per_iter_per_game'] - ref) / ref
                      for v in per_K.values())
        uniformity = {'per_K': per_K, 'max_relative_deviation': max_dev,
                      'linear_within_5pct': bool(max_dev < 0.05)}

    def full_trace_run():
        return fn(timing_batch, num_steps=K_max, eta=eta, stride=1)
    full_trace_timing = _time_calls(
        full_trace_run, warmup=max(1, warmup // 3), reps=max(3, reps // 5),
        device=device,
    )

    # Gap curve over n_eval games (separate; not timed).
    gap_per_iter = solver_gap_curve(
        payoffs_full, teacher, K_max, eta,
        batch_size=batch_size, n_eval=n_eval, device=device,
    )

    return {
        'family':         'classical',
        'teacher':        teacher,
        'config_short':   SOLVER_LABEL[teacher],
        'T':              T,
        'K_max':          K_max,
        'eta':            eta,
        'cesaro':         SOLVER_CESARO[teacher],
        'batch_size':     batch_size,
        'n_eval':         n_eval,
        'timing':         timing,             # final-only, headline
        'timing_full_trace': full_trace_timing,  # secondary, with trace storage
        'timing_mode':    'final_only',
        'ms_per_iter_per_game': ms_per_iter_per_game,
        'gap_per_iter':   gap_per_iter.tolist(),
        'uniformity_check': uniformity,
        'dtype':          'float32',
    }


# ----- Main ------------------------------------------------------------------

def main(args):
    if args.require_gpu and not torch.cuda.is_available():
        raise SystemExit(
            "FATAL: --require-gpu set but no CUDA device is available. "
            "Run on the ACS L4 box, or pass --no-require-gpu to allow CPU "
            "(NOT recommended; CPU timings are not the benchmark target)."
        )
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Hardware-notes: {args.hardware_notes}")
    print()

    out_dir = Path(args.out_dir)
    (out_dir / 'nargnn').mkdir(parents=True, exist_ok=True)
    (out_dir / 'solvers').mkdir(parents=True, exist_ok=True)

    hw = (torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu')

    eis_cache = {}
    test_set_dir = Path(args.test_set_dir)
    nargnn_base = Path(args.nargnn_base)

    # NAR-GT cells.
    if not args.skip_nargnn:
        for T in args.T_values:
            if T not in eis_cache:
                p = test_set_dir / f"eis_T{T}_n10000_s0.npz"
                arr = np.load(p)['payoffs']
                eis_cache[T] = torch.from_numpy(arr).to(dtype=torch.float32)
                print(f"loaded {p}: {eis_cache[T].shape}", flush=True)
            payoffs = eis_cache[T]

            H_values = args.H_values if args.H_values else (4, 8, 12)
            K_values = args.K_values if args.K_values else (8, 30)
            for H in H_values:
                for K in K_values:
                    ckpt = find_nargnn_ckpt(T, H, K, args.seed, nargnn_base)
                    if ckpt is None:
                        print(f"  SKIP NAR-GT T{T} H{H} K{K}: no checkpoint",
                              flush=True)
                        continue
                    cell = NarGntCell(T=T, H=H, K=K, seed=args.seed,
                                       ckpt_path=ckpt)
                    print(f"==== NAR-GT T{T} H{H} K{K} ====", flush=True)
                    try:
                        result = bench_nargnn_cell(
                            cell, payoffs, batch_size=args.batch_size,
                            n_eval=args.n_eval, warmup=args.warmup,
                            reps=args.repeats, device=device,
                            eval_batch=args.eval_batch,
                        )
                    except AssertionError as e:
                        print(f"  FAIL sidecar assertion: {e}", flush=True)
                        continue
                    except Exception as e:
                        print(f"  FAIL: {e}", flush=True)
                        continue
                    result['hardware'] = hw
                    result['hardware_notes'] = args.hardware_notes
                    result['table_alignment'] = 'tab:selfsup_results_2p'

                    out = out_dir / 'nargnn' / (
                        f"nargnn_T{T}_H{H}_K{K}_s{args.seed}.json"
                    )
                    out.write_text(json.dumps(result, indent=2))
                    q = result['quality']
                    t = result['timing']
                    print(f"  params={result['params']:,}  "
                          f"gap_mean={q['nash_gap_mean']:.5f}  "
                          f"ms/game={result['ms_per_game_median']:.4f}  "
                          f"(median_batch={t['median_ms_per_call']:.2f}ms B={args.batch_size})",
                          flush=True)
                    print(f"  saved: {out}\n", flush=True)
                    if device.type == 'cuda':
                        torch.cuda.empty_cache()

    # Classical solvers.
    if not args.skip_solvers:
        for T in args.T_values:
            if T not in eis_cache:
                p = test_set_dir / f"eis_T{T}_n10000_s0.npz"
                arr = np.load(p)['payoffs']
                eis_cache[T] = torch.from_numpy(arr).to(dtype=torch.float32)
                print(f"loaded {p}: {eis_cache[T].shape}", flush=True)
            payoffs = eis_cache[T]

            for teacher in args.solvers:
                eta = OMWU_ETA[T] if teacher == 'omwu' else 0.0
                print(f"==== solver {teacher} T{T} eta={eta} ====", flush=True)
                try:
                    result = bench_solver_cell(
                        teacher, T, payoffs,
                        K_max=args.solver_k_max,
                        batch_size=args.batch_size,
                        n_eval=args.n_eval,
                        warmup=max(2, args.warmup // 3),  # solver runs are longer
                        reps=max(5, args.repeats // 5),
                        device=device,
                        uniformity_check=args.uniformity_check,
                    )
                except Exception as e:
                    print(f"  FAIL: {e}", flush=True)
                    continue
                result['hardware'] = hw
                result['hardware_notes'] = args.hardware_notes

                eta_tag = (
                    f"_eta{str(eta).replace('.', 'p')}"
                    if teacher == 'omwu' else ''
                )
                out = out_dir / 'solvers' / (
                    f"solver_{teacher}_T{T}_K{args.solver_k_max}{eta_tag}.json"
                )
                out.write_text(json.dumps(result, indent=2))
                gpi = result['gap_per_iter']
                print(f"  ms/iter/game={result['ms_per_iter_per_game']:.6f}  "
                      f"gap[0]={gpi[0]:.4f}  gap[K/4]={gpi[args.solver_k_max // 4]:.4f}  "
                      f"gap[K]={gpi[-1]:.4f}", flush=True)
                if result['uniformity_check'] is not None:
                    uc = result['uniformity_check']
                    print(f"  uniformity: max_rel_dev={uc['max_relative_deviation']:.3f}  "
                          f"linear_within_5pct={uc['linear_within_5pct']}",
                          flush=True)
                print(f"  saved: {out}\n", flush=True)
                if device.type == 'cuda':
                    torch.cuda.empty_cache()

    print("Done.")


def build_argparser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--T-values', nargs='+', type=int, default=[5, 16, 64])
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--batch-size', type=int, default=512,
                   help='Timing batch (per-game amortised at this size).')
    p.add_argument('--n-eval', type=int, default=10000,
                   help='Number of EIS games for quality + solver gap curve.')
    p.add_argument('--eval-batch', type=int, default=512,
                   help='Chunk size for the (separate) quality measurement pass.')
    p.add_argument('--warmup', type=int, default=10)
    p.add_argument('--repeats', type=int, default=50)
    p.add_argument('--solver-k-max', type=int, default=1000)
    p.add_argument('--solvers', nargs='+', default=['fp', 'omwu', 'rmplus'],
                   choices=['fp', 'omwu', 'rmplus'])
    p.add_argument('--uniformity-check', action='store_true',
                   help='Time solvers at K in {10, 100, K_max} and verify '
                        'per-iter cost is linear within 5%%.')
    p.add_argument('--H-values', nargs='+', type=int, default=None,
                   help='Override NARGNN H sweep (default: 4 8 12). Useful '
                        'for running heavy cells in fresh processes.')
    p.add_argument('--K-values', nargs='+', type=int, default=None,
                   help='Override NARGNN K sweep (default: 8 30).')
    p.add_argument('--skip-nargnn', action='store_true')
    p.add_argument('--skip-solvers', action='store_true')
    p.add_argument('--test-set-dir', type=str, default='data/eis',
                   help='Directory containing eis_T{T}_n10000_s0.npz files.')
    p.add_argument('--nargnn-base', type=str,
                   default=str(NARGNN_BASE),
                   help='Directory containing report-named NAR-GT checkpoints.')
    p.add_argument('--require-gpu', action=argparse.BooleanOptionalAction,
                   default=True,
                   help='Abort if CUDA is unavailable (default: on, since the '
                        'benchmark is locked to ACS L4). Pass --no-require-gpu '
                        'to allow CPU runs for debugging only.')
    p.add_argument('--out-dir', type=str, default='results/compute_quality')
    p.add_argument('--hardware-notes', type=str,
                   default='ACS L4 24GB, PyTorch eager, fp32',
                   help='Free-text annotation written into each JSON.')
    return p


if __name__ == '__main__':
    main(build_argparser().parse_args())
