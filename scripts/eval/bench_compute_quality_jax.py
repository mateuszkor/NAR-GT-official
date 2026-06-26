"""Compute-vs-quality benchmark: JAX side (Liu NfgTransformer, plain baseline).

Runs in the `venv-nfgt` environment (haiku/jax). Same JSON schema as the
PyTorch sibling `bench_compute_quality_torch.py` so the plotter is
framework-agnostic.

Per (NfgT, T) cell:
  - Loads the JAX `.pkl` checkpoint from `results/exp_baseline_retrains/`
    (D=72, K=8, A=1, H=8, plain baseline, s42).
  - Warms up the jit'd forward at the timing batch shape (excluded from
    timed region per design lock).
  - Times forward calls with `block_until_ready()` (JAX equivalent of
    `cuda.synchronize`) -> median / p5 / p95 ms per call.
  - Evaluates Nash gap on the first --n-eval games of
    `data/eis/eis_T{T}_n10000_s0.npz`.

Design locks (see task #20):
  - Aligned with Table 5.4 (`tab:selfsup_results_2p`).
  - Same n-eval slice used by quality across all bench scripts.
  - Excluded from timed region: checkpoint loading, test-set loading, JAX
    compilation (handled in warmup), payoffs host->device transfer (resident
    before timing loop via `jax.device_put`), result `.block_until_ready()`
    is part of the timed region (it's how JAX wall-clock is measured).
  - Hardware: ACS L4 24GB.

Usage
-----
  source venv-nfgt/bin/activate
  python -u scripts/eval/bench_compute_quality_jax.py \
      --T-values 5 16 64 --batch-size 512 --n-eval 10000 \
      --warmup 10 --repeats 50 --out-dir results/compute_quality

  # Smoke test:
  python -u scripts/eval/bench_compute_quality_jax.py \
      --T-values 5 --batch-size 64 --n-eval 200 \
      --warmup 3 --repeats 5 --out-dir /tmp/cq_smoke
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

NFGT_BASE = Path('results/exp_baseline_retrains')


# ----- Helpers ---------------------------------------------------------------

def find_nfgt_ckpt(T: int, seed: int = 42,
                   base_dir: Path = NFGT_BASE) -> Path:
    p = base_dir / (
        f"nfgt_marris_eis_{T}x{T}_D72_K8_A1_s{seed}_"
        f"nfgt_baseline_retrain_200k_params.pkl"
    )
    if not p.exists():
        raise FileNotFoundError(f"NfgT checkpoint not found: {p}")
    return p


def load_sidecar(ckpt_path: Path) -> dict:
    cfg_path = ckpt_path.with_suffix('.config.json')
    if not cfg_path.exists():
        raise FileNotFoundError(f"sidecar missing: {cfg_path}")
    return json.loads(cfg_path.read_text())


def assert_nfgt_sidecar(sidecar: dict, T: int, seed: int,
                         ckpt_path: Path) -> dict:
    """Assert the sidecar matches the plain baseline lineage."""
    args = sidecar.get('args', {})
    expected = dict(
        dim=T, seed=seed,
        intermediate_loss_weight=0.0,
        omwu_hint_weight=0.0,
        monotone_reg_weight=0.0,
        num_action_channels=72, num_heads=8, num_blocks=8,
        num_self_attend_per_block=1,
        max_updates=200000,
    )
    for k, want in expected.items():
        got = args.get(k)
        if got != want:
            raise AssertionError(
                f"NfgT sidecar mismatch on {k}: got {got!r}, want {want!r}\n"
                f"  ckpt: {ckpt_path.name}"
            )
    return args


def nash_gap_np_vec(p1: np.ndarray, p2: np.ndarray,
                    A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Vectorised NE gap; semantics match scripts/eval/eval_size_ood_nfgt.py
    and scripts/eval/eval_nargnn_on_eis.py. Shapes: [B, T] strategies, [B, T, T] payoffs."""
    u1 = np.einsum('bi,bij,bj->b', p1, A, p2)
    br1 = np.einsum('bij,bj->bi', A, p2).max(axis=-1)
    u2 = np.einsum('bi,bij,bj->b', p1, B, p2)
    br2 = np.einsum('bi,bij->bj', p1, B).max(axis=-1)
    return np.maximum(0.0, np.maximum(br1 - u1, br2 - u2))


# ----- JAX-side build + timing -----------------------------------------------

def build_apply(sidecar_args: SimpleNamespace):
    """Mirrors `scripts/eval/eval_size_ood_nfgt.py:build_nfgt_apply`, but
    pinned to the plain baseline variant used in the report. Asserts the
    sidecar conforms to that lineage upstream.

    Returns a jit'd apply function so the first warmup call triggers
    compilation and subsequent calls run at JAX's accelerated speed.
    Without `jax.jit`, JAX dispatches op-by-op through Python, which adds
    significant overhead and does not represent normal NfgT inference cost.
    """
    import haiku as hk
    import jax
    from nfg_transformer import network

    def _forward(payoffs, masks):
        actions = network.NfgTransformer(
            num_heads=sidecar_args.num_heads,
            num_action_channels=sidecar_args.num_action_channels,
            num_qkv_channels=sidecar_args.num_action_channels,
            num_blocks=sidecar_args.num_blocks,
            num_self_attend_per_block=sidecar_args.num_self_attend_per_block,
        )(payoffs, masks)
        return network.NfgPerAction(name="NE")(actions)

    apply = hk.transform(jax.vmap(_forward)).apply
    # JIT the whole vmap'd forward so warmup triggers AOT compilation.
    return jax.jit(apply)


def time_forward(apply_fn, params, payoffs_dev, masks_dev, rng_key,
                 warmup: int, reps: int) -> dict:
    """Wall-clock timing with JAX block_until_ready (equivalent of cuda.sync).
    Excluded from timed region: payoffs/masks already on device, params
    already loaded. Included: forward pass + block_until_ready (the latter
    forces JAX's lazy execution to complete; without it timings are nonsense)."""
    import jax

    # Warmup: triggers jit compile + cache. Excluded from timed region.
    for _ in range(warmup):
        out = apply_fn(params, rng_key, payoffs_dev, masks_dev)
        jax.tree_util.tree_map(lambda x: x.block_until_ready(), out)

    times_ms = []
    for _ in range(reps):
        t0 = time.perf_counter()
        out = apply_fn(params, rng_key, payoffs_dev, masks_dev)
        jax.tree_util.tree_map(lambda x: x.block_until_ready(), out)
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


def measure_quality(apply_fn, params, payoffs_full: np.ndarray,
                     T: int, eval_batch: int, rng_key) -> dict:
    import jax
    import jax.numpy as jnp

    n = payoffs_full.shape[0]
    gaps_list = []
    for s in range(0, n, eval_batch):
        e = min(s + eval_batch, n)
        chunk = payoffs_full[s:e]
        Bc = chunk.shape[0]
        masks = np.ones((Bc, T, T), dtype=np.float32)
        l1, l2 = apply_fn(params, rng_key,
                           jnp.asarray(chunk), jnp.asarray(masks))
        sigma_1 = np.asarray(jax.nn.softmax(l1, axis=-1))
        sigma_2 = np.asarray(jax.nn.softmax(l2, axis=-1))
        gaps_list.append(
            nash_gap_np_vec(sigma_1, sigma_2, chunk[:, 0], chunk[:, 1])
        )
    arr = np.concatenate(gaps_list).astype(np.float64)
    return {
        'n_games':         int(arr.shape[0]),
        'nash_gap_mean':   float(arr.mean()),
        'nash_gap_median': float(np.median(arr)),
        'nash_gap_p95':    float(np.percentile(arr, 95)),
        'nash_gap_max':    float(arr.max()),
    }


def count_params(params) -> int:
    import jax
    leaves = jax.tree_util.tree_leaves(params)
    return int(sum(np.prod(x.shape) for x in leaves))


# ----- Main ------------------------------------------------------------------

def main(args):
    import jax
    import jax.numpy as jnp

    devs = jax.devices()
    print(f"JAX devices: {devs}")
    if not devs:
        raise SystemExit("FATAL: No JAX devices found.")
    active_dev = devs[0]
    if args.require_gpu:
        try:
            gpu_devs = jax.devices('gpu')
        except RuntimeError:
            gpu_devs = []
        if not gpu_devs:
            raise SystemExit(
                "FATAL: --require-gpu set but no GPU backend available to JAX. "
                "Run on the ACS L4 box with a CUDA-enabled venv-nfgt, or "
                "pass --no-require-gpu to allow CPU runs for debugging only.\n"
                f"  default devices: {devs}"
            )
        active_dev = gpu_devs[0]
    hardware = getattr(active_dev, 'device_kind', str(active_dev))
    print(f"Active JAX device: {active_dev}  (device_kind={hardware!r})")
    print(f"Hardware-notes: {args.hardware_notes}")
    if args.warmup < 2:
        print(f"  WARNING: warmup={args.warmup} is too low for JAX jit; first "
              f"timed call may include compile cost. Use --warmup >= 2.",
              flush=True)
    print()

    out_dir = Path(args.out_dir) / 'nfgt'
    out_dir.mkdir(parents=True, exist_ok=True)
    test_set_dir = Path(args.test_set_dir)
    nfgt_base = Path(args.nfgt_base)

    rng_key = jax.random.PRNGKey(0)

    for T in args.T_values:
        eis_path = test_set_dir / f"eis_T{T}_n10000_s0.npz"
        payoffs_full = np.load(eis_path)['payoffs'].astype(np.float32)
        if args.n_eval < payoffs_full.shape[0]:
            payoffs_full = payoffs_full[:args.n_eval]
        print(f"==== NfgT D72_H8_K8 T{T} ====", flush=True)
        print(f"  loaded {eis_path}: {payoffs_full.shape}", flush=True)

        ckpt_path = find_nfgt_ckpt(T, seed=args.seed, base_dir=nfgt_base)
        with open(ckpt_path, 'rb') as f:
            blob = pickle.load(f)
        params_host = blob['params'] if 'params' in blob else blob
        params = jax.device_put(params_host)
        n_params = count_params(params)

        sidecar = load_sidecar(ckpt_path)
        try:
            assert_nfgt_sidecar(sidecar, T=T, seed=args.seed,
                                ckpt_path=ckpt_path)
        except AssertionError as e:
            print(f"  FAIL sidecar assertion: {e}", flush=True)
            continue
        sidecar_args = SimpleNamespace(**sidecar['args'])
        print(f"  params: {n_params:,}  ckpt: {ckpt_path.name}", flush=True)

        apply_fn = build_apply(sidecar_args)

        B = min(args.batch_size, payoffs_full.shape[0])
        timing_payoffs = jnp.asarray(payoffs_full[:B])
        timing_masks = jnp.ones((B, T, T), dtype=jnp.float32)
        timing_payoffs = jax.device_put(timing_payoffs)
        timing_masks = jax.device_put(timing_masks)

        try:
            quality = measure_quality(
                apply_fn, params, payoffs_full, T,
                eval_batch=args.eval_batch, rng_key=rng_key,
            )
        except Exception as e:
            print(f"  FAIL quality: {e}", flush=True)
            continue
        print(f"  quality (n={quality['n_games']}): "
              f"mean {quality['nash_gap_mean']:.5f}  "
              f"median {quality['nash_gap_median']:.5f}  "
              f"p95 {quality['nash_gap_p95']:.5f}", flush=True)

        # Timing.
        try:
            timing = time_forward(
                apply_fn, params, timing_payoffs, timing_masks, rng_key,
                warmup=args.warmup, reps=args.repeats,
            )
        except Exception as e:
            print(f"  FAIL timing: {e}", flush=True)
            continue
        ms_per_game = timing['median_ms_per_call'] / B
        print(f"  timing (B={B}): median {timing['median_ms_per_call']:.3f} ms/call  "
              f"= {ms_per_game:.4f} ms/game  "
              f"(p5 {timing['p5_ms_per_call']:.3f}, p95 {timing['p95_ms_per_call']:.3f})",
              flush=True)

        result = {
            'family':       'NfgT',
            'config_short': 'D72_H8_K8',
            'T':            T,
            'H':            8,
            'K':            8,
            'seed':         args.seed,
            'params':       n_params,
            'ckpt_path':    str(ckpt_path),
            'sidecar_args': sidecar['args'],
            'batch_size':   B,
            'n_eval':       payoffs_full.shape[0],
            'quality':      quality,
            'timing':       timing,
            'ms_per_game_median': ms_per_game,
            'hardware':     hardware,
            'hardware_notes': args.hardware_notes,
            'dtype':        'float32',
            'table_alignment': 'tab:selfsup_results_2p',
        }
        out = out_dir / f"nfgt_T{T}_s{args.seed}.json"
        out.write_text(json.dumps(result, indent=2))
        print(f"  saved: {out}\n", flush=True)

    print("Done.")


def build_argparser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--T-values', nargs='+', type=int, default=[5, 16, 64])
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--batch-size', type=int, default=512)
    p.add_argument('--n-eval', type=int, default=10000)
    p.add_argument('--eval-batch', type=int, default=512)
    p.add_argument('--warmup', type=int, default=10)
    p.add_argument('--repeats', type=int, default=50)
    p.add_argument('--out-dir', type=str, default='results/compute_quality')
    p.add_argument('--test-set-dir', type=str, default='data/eis')
    p.add_argument('--nfgt-base', type=str, default=str(NFGT_BASE),
                   help='Directory containing report-named NfgT checkpoints.')
    p.add_argument('--require-gpu', action=argparse.BooleanOptionalAction,
                   default=True,
                   help='Abort if JAX has no GPU backend (default: on, since '
                        'the benchmark is locked to ACS L4). Pass '
                        '--no-require-gpu for CPU debugging only.')
    p.add_argument('--hardware-notes', type=str,
                   default='ACS L4 24GB, JAX jit, fp32, compile excluded via warmup',
                   help='Free-text annotation written into each JSON.')
    return p


if __name__ == '__main__':
    main(build_argparser().parse_args())
