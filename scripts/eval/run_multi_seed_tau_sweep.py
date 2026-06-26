"""Driver: run the chapter-5 multi-seed tau-sweep + attention diagnostics.

For each (seed, cell) combination this driver runs three evaluations:

  1. tau-sweep at T_test = 64 on the 10k OOD test set
       -> results/eval/temp_sweep/{label}_T64_s{seed}.json
  2. tau = 1.0 attention diagnostic on the T_test = 5 256-game subset
       -> results/eval/attn_diag/{label}_T5_s{seed}.json
  3. tau = 1.0 attention diagnostic on the T_test = 16 256-game subset
       -> results/eval/attn_diag/{label}_T16_s{seed}.json

The five cells are the H=4, K=30 specialists and generalists already covered by
the seed-42 sweeps in `results/eval/temp_sweep/`; running this driver at
seeds 43 and 44 closes the n=3 picture.

Usage:
    python -m scripts.eval.run_multi_seed_tau_sweep --seeds 43 44 --device cuda

A `--smoke` flag runs a single (seed, cell) at 256 games and tau in {1.0, 0.7}
to verify the wiring without committing the chapter-quality outputs.
"""
from __future__ import annotations

import argparse
import sys
import types
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from scripts.eval import attention_temperature_sweep as tau_sweep_mod
from scripts.eval import attention_entropy_diag as attn_diag_mod
from scripts.eval import attention_logit_diag as logit_diag_mod


CELLS = [
    # (label, checkpoint stem template)
    ("v62_specialist_50k",
     "nargnn_T16_D32_H4_K30_s{seed}_nargnn_D32_H4_K30_T16_v62_50000"),
    ("gen_v62_50k",
     "nargnn_T16_D32_H4_K30_s{seed}_nargnn_D32_H4_K30_generalist_5_8_12_16_v62_50000"),
    ("gen_decay_fp",
     "nargnn_T16_D32_H4_K30_s{seed}_nargnn_D32_H4_K30_generalist_5_8_12_16_fp_l1_0p5_lh_decay5k_50000"),
    ("gen_decay_rmplus",
     "nargnn_T16_D32_H4_K30_s{seed}_nargnn_D32_H4_K30_generalist_5_8_12_16_rmplus_l1_0p5_lh_decay5k_50000"),
    ("decay_omwu_specialist_T16_K30",
     "nargnn_T16_D32_H4_K30_s{seed}_nargnn_D32_H4_K30_omwu_eta0p05_l1_0p5_lh_decay5k_50000_T16"),
    ("decay_fp_specialist_T16_K30",
     "nargnn_T16_D32_H4_K30_s{seed}_nargnn_D32_H4_K30_fp_l1_0p5_lh_decay5k_50000_T16"),
    ("decay_rmplus_specialist_T16_K30",
     "nargnn_T16_D32_H4_K30_s{seed}_nargnn_D32_H4_K30_rmplus_l1_0p5_lh_decay5k_50000_T16"),
    ("gen_decay_omwu",
     "nargnn_T16_D32_H4_K30_s{seed}_nargnn_D32_H4_K30_generalist_5_8_12_16_omwu_eta0p05_l1_0p5_lh_decay5k_50000"),
]

CKPT_DIRS = [
    REPO_ROOT / "results" / "exp_nargnn_eis_scaled",
    REPO_ROOT / "results" / "exp_ch1_diagnostics",
]
EIS_DIR = REPO_ROOT / "data" / "eis"
TAU_SWEEP_DIR = REPO_ROOT / "results" / "eval" / "temp_sweep"
ATTN_DIAG_DIR = REPO_ROOT / "results" / "eval" / "attn_diag"
LOGIT_DIAG_DIR = REPO_ROOT / "results" / "eval" / "logit_diag"

CANONICAL_TAUS = [1.5, 1.0, 0.9, 0.7, 0.5, 0.3, 0.1]


def _ns(**kw) -> argparse.Namespace:
    return argparse.Namespace(**kw)


def _checkpoint(label: str, stem_tmpl: str, seed: int) -> Path:
    """Search the registered checkpoint directories in order; first match wins.
    Returns the (possibly nonexistent) path from the primary directory if no
    match is found, so the existence check downstream still fires cleanly."""
    fname = f"{stem_tmpl.format(seed=seed)}_params.pt"
    for d in CKPT_DIRS:
        candidate = d / fname
        if candidate.exists():
            return candidate
    return CKPT_DIRS[0] / fname


def _tau_out(label: str, seed: int, T: int = 64) -> Path:
    # seed 42 uses no _s42 suffix to match the existing chapter-5 convention
    suffix = "" if seed == 42 else f"_s{seed}"
    return TAU_SWEEP_DIR / f"{label}_T{T}{suffix}.json"


def _attn_out(label: str, seed: int, T: int) -> Path:
    suffix = "" if seed == 42 else f"_s{seed}"
    return ATTN_DIAG_DIR / f"{label}_T{T}{suffix}.json"


def _logit_out(label: str, seed: int) -> Path:
    """One file per (cell, seed); contains all eval-T values inside."""
    suffix = "" if seed == 42 else f"_s{seed}"
    return LOGIT_DIAG_DIR / f"{label}{suffix}.json"


def run_tau_sweep(label: str, stem_tmpl: str, seed: int, *,
                  taus: list[float], device: str, n_eval_games: int,
                  overwrite: bool, eval_T: int = 64) -> None:
    ckpt = _checkpoint(label, stem_tmpl, seed)
    out = _tau_out(label, seed, eval_T)
    if out.exists() and not overwrite:
        print(f"  [skip] tau-sweep already exists at {out.name}")
        return
    if not ckpt.exists():
        print(f"  [MISS] checkpoint not found: {ckpt}")
        return
    args = _ns(
        checkpoint=str(ckpt),
        eis_path=str(EIS_DIR / f"eis_T{eval_T}_n10000_s0.npz"),
        eval_T=eval_T,
        steps=30,
        hidden=32,
        heads=4,
        batch_size=128,
        n_diag_games=256,
        n_eval_games=n_eval_games,
        taus=taus,
        output_json=str(out),
        device=device,
    )
    print(f"  tau-sweep T={eval_T} -> {out.name}  (taus={taus}, n_eval_games={n_eval_games or 'all'})")
    tau_sweep_mod.main(args)


def run_logit_diag(label: str, stem_tmpl: str, seed: int, *,
                   eval_T: list[int], device: str, n_games: int,
                   overwrite: bool) -> None:
    """One run per (cell, seed) covering all eval_T values in a single JSON."""
    ckpt = _checkpoint(label, stem_tmpl, seed)
    out = _logit_out(label, seed)
    if out.exists() and not overwrite:
        print(f"  [skip] logit-diag already exists at {out.name}")
        return
    if not ckpt.exists():
        print(f"  [MISS] checkpoint not found: {ckpt}")
        return
    args = _ns(
        checkpoint=str(ckpt),
        eis_dir=str(EIS_DIR),
        eval_T=eval_T,
        steps=30,
        hidden=32,
        heads=4,
        n_games=n_games,
        device=device,
        output_json=str(out),
    )
    print(f"  logit-diag -> {out.name}  (T={eval_T}, n_games={n_games})")
    logit_diag_mod.main(args)


def run_attn_diag(label: str, stem_tmpl: str, seed: int, T: int, *,
                  device: str, n_games: int, overwrite: bool) -> None:
    ckpt = _checkpoint(label, stem_tmpl, seed)
    out = _attn_out(label, seed, T)
    if out.exists() and not overwrite:
        print(f"  [skip] attn-diag already exists at {out.name}")
        return
    if not ckpt.exists():
        print(f"  [MISS] checkpoint not found: {ckpt}")
        return
    args = _ns(
        checkpoint=str(ckpt),
        eis_dir=str(EIS_DIR),
        eval_T=[T],
        steps=30,
        hidden=32,
        heads=4,
        n_games=n_games,
        device=device,
        output_json=str(out),
        no_rank=False,
    )
    print(f"  attn-diag T={T} -> {out.name}  (n_games={n_games})")
    attn_diag_mod.main(args)


def main(args) -> None:
    TAU_SWEEP_DIR.mkdir(parents=True, exist_ok=True)
    ATTN_DIAG_DIR.mkdir(parents=True, exist_ok=True)
    LOGIT_DIAG_DIR.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        seeds = args.seeds[:1] or [43]
        cells = CELLS[:1]
        tau_values = [1.0, 0.7]
        n_eval_games = 256
        attn_T = [16]
        attn_n_games = 64
        print("== SMOKE TEST: 1 cell, 1 seed, reduced data ==")
    else:
        seeds = args.seeds
        cells = CELLS
        tau_values = list(CANONICAL_TAUS)
        n_eval_games = 0  # full 10k
        attn_T = args.attn_T
        attn_n_games = 256

    sweep_T_list = args.sweep_T if not args.smoke else [16]
    for seed in seeds:
        for label, stem_tmpl in cells:
            print(f"\n[seed={seed}] cell={label}")
            if args.logit_diag:
                # Logit-diag mode: just the pre/post-softmax diagnostic. Skip
                # tau-sweep + attn-diag.
                run_logit_diag(label, stem_tmpl, seed,
                               eval_T=args.logit_T, device=args.device,
                               n_games=attn_n_games,
                               overwrite=args.overwrite)
                continue
            for sweep_T in sweep_T_list:
                run_tau_sweep(label, stem_tmpl, seed,
                              taus=tau_values, device=args.device,
                              n_eval_games=n_eval_games,
                              overwrite=args.overwrite,
                              eval_T=sweep_T)
            for T in attn_T:
                run_attn_diag(label, stem_tmpl, seed, T,
                              device=args.device,
                              n_games=attn_n_games,
                              overwrite=args.overwrite)


def build_argparser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", default=[43, 44])
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--sweep-T", type=int, nargs="+", default=[64],
                   help="T values for tau-sweep. Default [64]; add 32 for second OOD point.")
    p.add_argument("--attn-T", type=int, nargs="+", default=[5, 16])
    p.add_argument("--overwrite", action="store_true",
                   help="Re-run and overwrite existing output JSONs.")
    p.add_argument("--smoke", action="store_true",
                   help="Smoke test: 1 cell, 1 seed, 256 games, tau in {1.0, 0.7}.")
    p.add_argument("--logit-diag", action="store_true",
                   help="Run the pre+post-softmax logit diagnostic instead of "
                        "the tau-sweep + attn-diag. One JSON per (cell, seed) "
                        "in results/eval/logit_diag/.")
    p.add_argument("--logit-T", type=int, nargs="+", default=[5, 16, 32, 64],
                   help="Eval-T list for the logit diagnostic.")
    return p


if __name__ == "__main__":
    main(build_argparser().parse_args())
