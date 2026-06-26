"""Size-OOD eval for trained NARGNN checkpoints.

Loads one or more NARGNN checkpoints (each trained at some T_train) and
evaluates each at multiple T_test values (size of the test game). Tests the
size-generalization OOD claim: does a network trained at T_train extrapolate
to T_test > T_train, in the convention of Ibarz 2022 / DEAR 2024 / PDNAR 2025?

The model architecture is T-independent for NARGNN (shared recurrent
processor over a bipartite graph; the same weights apply to any T). At
inference time the model is unrolled for its training-time K_train steps
on the larger graph.

Output: per-checkpoint JSON with NE-gap metrics at each T_test, plus a
combined summary JSON suitable for plotting the size-OOD grid.

Usage:
    python scripts/eval/eval_size_ood.py \\
        --results-dir results/exp_nargnn_eis_scaled \\
        --test-set-dir data/eis \\
        --test-T-values 5 16 64 128 256 \\
        --pattern 'nargnn_T*_D32_H12_K30_*params.pt' \\
        --output-dir results/exp_nargnn_eis_scaled/eval_size_ood \\
        [--device cpu|cuda] [--batch-size 256]

The test-set files are expected at {test_set_dir}/eis_T{T}_n10000_s0.npz.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Batch, Data
from torch_geometric.utils import to_dense_batch

from src.models.gnn import NARGNN


def build_pyg_batch(payoffs: torch.Tensor, device: torch.device) -> Batch:
    """Mirror of train_nargnn_eis.build_pyg_batch. Infers T from payoffs shape.

    Critical for size-OOD: nothing here is hardcoded to a specific T, so the
    same builder works for any test-T. Edges scale as O(T^2).
    """
    B, _, T, _ = payoffs.shape
    p1_nodes = torch.tensor([[1., 0.]], device=device).repeat(T, 1)
    p2_nodes = torch.tensor([[0., 1.]], device=device).repeat(T, 1)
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
    """Max-of-regrets (exploitability), matches train_nargnn_eis.py:111."""
    u1 = torch.einsum('bi,bij,bj->b', p1, A, p2)
    br1 = torch.einsum('bij,bj->bi', A, p2).amax(dim=-1)
    u2 = torch.einsum('bi,bij,bj->b', p1, B, p2)
    br2 = torch.einsum('bi,bij->bj', p1, B).amax(dim=-1)
    return torch.relu(torch.maximum(br1 - u1, br2 - u2))


def per_player_softmax(logits: torch.Tensor, T: int):
    return F.softmax(logits[:, :T], dim=-1), F.softmax(logits[:, T:], dim=-1)


def load_checkpoint_and_config(params_path: Path):
    state = torch.load(params_path, map_location='cpu', weights_only=False)
    cfg_path = params_path.with_suffix('.config.json')
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config sidecar missing at {cfg_path}.")
    with open(cfg_path) as f:
        cfg = json.load(f)
    return state, cfg


@torch.no_grad()
def eval_at_T(model: torch.nn.Module, test_payoffs: torch.Tensor, T: int,
              k_steps: int, batch_size: int, device: torch.device) -> dict:
    """Run model at steps=k_steps on the test set; return NE-gap stats.

    For size-OOD, k_steps = the model's training K (not varied across cells).
    """
    model.eval()
    n = test_payoffs.shape[0]
    gaps = []
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        chunk = test_payoffs[s:e].to(device)
        batch = build_pyg_batch(chunk, device=device)
        logits_traj = model(batch, steps=k_steps)
        logits_dense, _ = to_dense_batch(logits_traj, batch.batch)
        logits_final = logits_dense[:, :, -1]
        p1, p2 = per_player_softmax(logits_final, T)
        gap = nash_gap_torch(p1, p2, chunk[:, 0], chunk[:, 1])
        gaps.extend(gap.cpu().tolist())
    arr = np.asarray(gaps, dtype=np.float64)
    return {
        "test_T": T,
        "n": int(arr.shape[0]),
        "nash_gap_mean": float(arr.mean()),
        "nash_gap_median": float(np.median(arr)),
        "nash_gap_p95": float(np.quantile(arr, 0.95)),
        "nash_gap_worst": float(arr.max()),
    }


def load_test_set(test_set_dir: Path, T: int, max_games: int | None = None) -> torch.Tensor:
    path = test_set_dir / f"eis_T{T}_n10000_s0.npz"
    if not path.exists():
        raise FileNotFoundError(f"Test set missing: {path}")
    blob = np.load(path)
    payoffs = torch.from_numpy(np.asarray(blob['payoffs'], dtype=np.float32))
    actual_T = int(blob['T'])
    if actual_T != T:
        raise ValueError(f"Test set T={actual_T} != requested T={T}")
    if max_games is not None and max_games < payoffs.shape[0]:
        payoffs = payoffs[:max_games]
    return payoffs


def main(args) -> None:
    device = torch.device(args.device)
    print(f"Device: {device}")

    test_set_dir = Path(args.test_set_dir)
    test_payoffs_per_T = {}
    for T in args.test_T_values:
        test_payoffs_per_T[T] = load_test_set(test_set_dir, T, args.max_test_games)
        print(f"Loaded test set T={T}: {test_payoffs_per_T[T].shape}")

    results_dir = Path(args.results_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = sorted(results_dir.glob(args.pattern))
    if not paths:
        raise SystemExit(f"No checkpoints matched {results_dir}/{args.pattern}")
    print(f"\nFound {len(paths)} checkpoints matching '{args.pattern}':")
    for p in paths:
        print(f"  {p.name}")

    all_results = []
    for params_path in paths:
        print(f"\n--- {params_path.name} ---")
        try:
            state, cfg = load_checkpoint_and_config(params_path)
        except FileNotFoundError as exc:
            print(f"  SKIP: {exc}")
            continue

        # Both top-level and args-nested config layouts are seen on disk.
        def _get(key, default=None):
            return cfg.get(key, cfg.get('args', {}).get(key, default))

        hidden = int(_get('hidden'))
        heads = int(_get('heads'))
        k_train = int(_get('num_steps'))
        train_T = int(_get('dim'))
        teacher = _get('algo_trace_source') or 'none'
        print(f"  config: H={heads}, D={hidden}, K_train={k_train}, "
              f"train_T={train_T}, teacher={teacher}")

        model = NARGNN(input_node_dim=2, input_edge_dim=2,
                       hidden_dim=hidden, heads=heads,
                       dropout=0.0, use_gru=True, use_reinject=True).to(device)
        model.load_state_dict(state['params'])

        per_T = []
        for T in args.test_T_values:
            t0 = time.time()
            stats = eval_at_T(model, test_payoffs_per_T[T], T,
                              k_train, args.batch_size, device)
            dt = time.time() - t0
            stats['elapsed_sec'] = dt
            stats['regime'] = ("in_distribution" if T == train_T
                               else "ood_upward" if T > train_T
                               else "ood_downward")
            per_T.append(stats)
            tag = "ID" if T == train_T else ("OOD↑" if T > train_T else "OOD↓")
            print(f"  T_test={T:4d} [{tag:>5}]: mean {stats['nash_gap_mean']:.6e} "
                  f"| p95 {stats['nash_gap_p95']:.6e} "
                  f"| worst {stats['nash_gap_worst']:.6e} | {dt:.1f}s")

        record = {
            "checkpoint": params_path.name,
            "config": {
                "hidden": hidden, "heads": heads,
                "k_train": k_train, "train_T": train_T,
                "teacher": teacher,
            },
            "per_T": per_T,
        }
        per_path = out_dir / f"{params_path.stem}.size_ood.json"
        with open(per_path, 'w') as f:
            json.dump(record, f, indent=2)
        all_results.append(record)

    summary_path = out_dir / "_summary.json"
    with open(summary_path, 'w') as f:
        json.dump({
            "test_T_values": args.test_T_values,
            "test_set_dir": str(test_set_dir),
            "device": str(device),
            "results": all_results,
        }, f, indent=2)
    print(f"\nSaved per-checkpoint JSONs + summary: {summary_path}")


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results-dir', type=str,
                   default='results/exp_nargnn_eis_scaled',
                   help='Directory containing *_params.pt checkpoints')
    p.add_argument('--pattern', type=str,
                   default='*_params.pt',
                   help='Glob pattern for checkpoint files (relative to --results-dir)')
    p.add_argument('--test-set-dir', type=str, default='data/eis',
                   help='Directory containing eis_T{T}_n10000_s0.npz files')
    p.add_argument('--test-T-values', type=int, nargs='+',
                   default=[5, 16, 64, 128, 256],
                   help='Which test-T values to evaluate at')
    p.add_argument('--output-dir', type=str,
                   default='results/exp_nargnn_eis_scaled/eval_size_ood')
    p.add_argument('--batch-size', type=int, default=256,
                   help='Smaller default than multi_k eval since T=128/256 graphs are big')
    p.add_argument('--device', type=str, default='cpu', choices=['cpu', 'cuda', 'mps'])
    p.add_argument('--max-test-games', type=int, default=None,
                   help='Subsample first N games from each test set. Default: use all 10,000. '
                        'Use --max-test-games 1000 for a ~10x faster sweep at the cost of '
                        'noisier p95/worst-case statistics.')
    return p


if __name__ == '__main__':
    args = build_argparser().parse_args()
    main(args)
