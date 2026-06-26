"""Size-OOD eval for trained NfgT checkpoints (JAX analogue of eval_size_ood.py).

Loads one or more NfgT checkpoints (each trained at some T_train) and
evaluates each at multiple T_test values. JAX/Haiku model — the same
parameters apply at any T because the architecture is shape-flexible
(transformer over per-action embeddings). JAX JIT will recompile the
forward pass once per new T_test shape; that's expected and bounded.

Output format mirrors eval_size_ood.py (per-checkpoint JSON with a per_T
list inside), so PyTorch NARGNN OOD outputs and JAX NfgT OOD outputs can
be merged into one combined summary.

Usage:
    venv-nfgt/bin/python scripts/eval/eval_size_ood_nfgt.py \\
        --results-dir results/exp_baseline_retrains \\
        --test-set-dir data/eis \\
        --test-T-values 5 16 64 128 \\
        --pattern 'nfgt_marris_eis_*x*_D72_K8_A1_s42_nfgt_baseline_retrain_200k_params.pkl' \\
        --output-dir results/exp_baseline_retrains/eval_size_ood \\
        --max-test-games 10000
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


def nash_gap_np(p1: np.ndarray, p2: np.ndarray, A: np.ndarray, B: np.ndarray) -> float:
    """Max-of-regrets NE gap for a single game (matches NARGNN-side convention)."""
    u1 = float(p1 @ A @ p2)
    br1 = float(np.max(A @ p2))
    u2 = float(p1 @ B @ p2)
    br2 = float(np.max(p1 @ B))
    return max(0.0, max(br1 - u1, br2 - u2))


def load_sidecar(checkpoint_path: Path) -> dict:
    config_path = checkpoint_path.with_suffix(".config.json")
    if not config_path.exists():
        raise FileNotFoundError(f"Sidecar config.json not found at {config_path}.")
    with open(config_path) as f:
        return json.load(f)


def build_nfgt_apply(config: dict):
    """Build the JAX/Haiku forward function for this NfgT config.

    Returns a function `apply(params, payoffs, masks) -> (logits_p1, logits_p2)`.
    The forward is JIT-able and shape-flexible (recompiles per new T).
    """
    import haiku as hk
    import jax
    import jax.numpy as jnp
    from nfg_transformer import network

    args = SimpleNamespace(**config["args"])
    share_blocks = bool(getattr(args, "share_blocks", False))
    model_variant = getattr(args, "model_variant", "nfgt")

    if model_variant != "nfgt" or share_blocks:
        raise ValueError(
            "This code submission includes only the report's standard NfgTransformer checkpoints."
        )
    nfgt_cls = network.NfgTransformer

    def _forward(payoffs, masks):
        actions = nfgt_cls(
            num_heads=args.num_heads,
            num_action_channels=args.num_action_channels,
            num_qkv_channels=args.num_action_channels,
            num_blocks=args.num_blocks,
            num_self_attend_per_block=args.num_self_attend_per_block,
        )(payoffs, masks)
        return network.NfgPerAction(name="NE")(actions)

    apply = hk.transform(jax.vmap(_forward)).apply
    return apply


def load_test_set(test_set_dir: Path, T: int, max_games: int | None = None) -> np.ndarray:
    path = test_set_dir / f"eis_T{T}_n10000_s0.npz"
    if not path.exists():
        raise FileNotFoundError(f"Test set missing: {path}")
    blob = np.load(path)
    payoffs = np.asarray(blob["payoffs"], dtype=np.float32)
    actual_T = int(blob["T"])
    if actual_T != T:
        raise ValueError(f"Test set T={actual_T} != requested T={T}")
    if max_games is not None and max_games < payoffs.shape[0]:
        payoffs = payoffs[:max_games]
    return payoffs


def eval_at_T(apply_fn, params, test_payoffs: np.ndarray, T: int,
              batch_size: int, rng_key) -> dict:
    """Run NfgT at the given T on the test set; return NE-gap stats.

    Triggers a JAX JIT compile on the first batch for this T (recompiles
    if T differs from the previous call). Per-batch overhead is small
    after compile.
    """
    import jax
    import jax.numpy as jnp

    n = test_payoffs.shape[0]
    gaps = []
    masks_template = None
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        chunk = test_payoffs[s:e]
        B = chunk.shape[0]
        # All games fully observed → masks all-ones, shape [B, T, T]
        if masks_template is None or masks_template.shape[0] != B:
            masks_template = np.ones((B, T, T), dtype=np.float32)
        logits = apply_fn(params, rng_key,
                          jnp.asarray(chunk), jnp.asarray(masks_template))
        l1, l2 = logits
        sigma_1 = np.asarray(jax.nn.softmax(l1, axis=-1))
        sigma_2 = np.asarray(jax.nn.softmax(l2, axis=-1))
        for b in range(B):
            gaps.append(nash_gap_np(sigma_1[b], sigma_2[b],
                                    chunk[b, 0], chunk[b, 1]))
    arr = np.asarray(gaps, dtype=np.float64)
    return {
        "test_T": T,
        "n": int(arr.shape[0]),
        "nash_gap_mean": float(arr.mean()),
        "nash_gap_median": float(np.median(arr)),
        "nash_gap_p95": float(np.quantile(arr, 0.95)),
        "nash_gap_worst": float(arr.max()),
    }


def main(args) -> None:
    import jax

    print(f"JAX devices: {jax.devices()}")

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
            config = load_sidecar(params_path)
        except FileNotFoundError as exc:
            print(f"  SKIP: {exc}")
            continue

        cargs = config["args"]
        # Train-T comes from the sidecar (set when the model was trained)
        train_T = int(cargs.get("dim"))
        print(f"  config: D={cargs.get('num_action_channels')}, "
              f"K={cargs.get('num_blocks')}, A={cargs.get('num_self_attend_per_block')}, "
              f"train_T={train_T}")

        # Load params from pickle
        with open(params_path, "rb") as f:
            blob = pickle.load(f)
        params = blob["params"] if isinstance(blob, dict) and "params" in blob else blob

        # Build the forward function for this config
        apply_fn = build_nfgt_apply(config)
        rng_key = jax.random.PRNGKey(0)

        per_T = []
        for T in args.test_T_values:
            t0 = time.time()
            stats = eval_at_T(apply_fn, params, test_payoffs_per_T[T], T,
                              args.batch_size, rng_key)
            dt = time.time() - t0
            stats["elapsed_sec"] = dt
            stats["regime"] = ("in_distribution" if T == train_T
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
                "D": int(cargs.get("num_action_channels")),
                "K": int(cargs.get("num_blocks")),
                "A": int(cargs.get("num_self_attend_per_block")),
                "train_T": train_T,
                "share_blocks": bool(cargs.get("share_blocks", False)),
            },
            "per_T": per_T,
        }
        per_path = out_dir / f"{params_path.stem}.size_ood.json"
        with open(per_path, "w") as f:
            json.dump(record, f, indent=2)
        all_results.append(record)

    summary_path = out_dir / "_summary_nfgt.json"
    with open(summary_path, "w") as f:
        json.dump({
            "test_T_values": args.test_T_values,
            "test_set_dir": str(test_set_dir),
            "results": all_results,
        }, f, indent=2)
    print(f"\nSaved per-checkpoint JSONs + summary: {summary_path}")


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-dir", type=str,
                   default="results/exp_baseline_retrains",
                   help="Directory containing *_params.pkl checkpoints")
    p.add_argument("--pattern", type=str,
                   default="*_params.pkl",
                   help="Glob pattern for checkpoint files")
    p.add_argument("--test-set-dir", type=str, default="data/eis")
    p.add_argument("--test-T-values", type=int, nargs="+",
                   default=[5, 16, 64, 128])
    p.add_argument("--output-dir", type=str,
                   default="results/exp_baseline_retrains/eval_size_ood")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--max-test-games", type=int, default=None,
                   help="Subsample first N games. Default: use all 10,000.")
    return p


if __name__ == "__main__":
    args = build_argparser().parse_args()
    main(args)
