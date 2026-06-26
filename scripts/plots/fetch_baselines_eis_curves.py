"""Fetch per-step NE-gap learning curves for the 5 EIS baselines from wandb.

Pulls the `test/nash_gap_mean` history for each baseline EIS run
(b=32, 200k updates) of MLP21, MLP23, EquivariantMLP, NES, NfgT across
3 seeds (42, 43, 44) and 3 T values (5, 16, 64). Saves to a single CSV
with columns (method, T, seed, step, nash_gap_mean). The companion plot
script reads from the CSV so re-plotting doesn't re-query wandb.

Wandb project: NAR-GT-eis-matched (the unified-protocol home).

Usage:
    python scripts/plots/fetch_baselines_eis_curves.py \\
        --out results/figures/learning_curves/baselines_eis_curves.csv
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


# Method -> run-name regex matching the 3-seed baseline runs at b=32.
# Each pattern must include capture groups for T (action-set size) and seed.
METHOD_PATTERNS = {
    "MLP21": re.compile(r"^mlp21_eis_T(\d+)_h720L5_s(\d+)$"),
    "MLP23": re.compile(r"^mlp23_eis_T(\d+)_h720L5_s(\d+)$"),
    "EquivMLP": re.compile(r"^equivariant_eis_T(\d+)_h720L5_s(\d+)$"),
    "NES": re.compile(r"^nes_eis_T(\d+)_p128_d256_s(\d+)$"),
    "NfgT": re.compile(r"^nfgt_eis_T(\d+)_D72_K8_A1_s(\d+)$"),
}

EXPECTED_T_VALUES = {5, 16, 64}
EXPECTED_SEEDS = {42, 43, 44}


def main(args) -> None:
    import wandb
    wandb_project = args.wandb_project or os.environ.get("WANDB_PROJECT")
    if not wandb_project:
        raise SystemExit("Set --wandb-project or the WANDB_PROJECT environment variable.")
    api = wandb.Api()
    runs = list(api.runs(wandb_project, per_page=500))
    print(f"Project '{wandb_project}': {len(runs)} runs total")

    rows = []
    coverage = {m: {T: set() for T in EXPECTED_T_VALUES} for m in METHOD_PATTERNS}
    for r in runs:
        name = r.name or ""
        # state filter: only finished-to-200k runs
        if r.state != "finished":
            continue
        if r.summary.get("_step") != 200000:
            continue
        # Match to one of the 5 methods
        method = None
        T = None
        seed = None
        for m, pat in METHOD_PATTERNS.items():
            mat = pat.match(name)
            if mat:
                method = m
                T = int(mat.group(1))
                seed = int(mat.group(2))
                break
        if method is None:
            continue
        if T not in EXPECTED_T_VALUES or seed not in EXPECTED_SEEDS:
            continue

        # Pull per-step history. samples=2000 covers 200k steps logged every 1k.
        history = r.history(
            keys=["_step", "test/nash_gap_mean", "test/nash_gap_worst"],
            samples=2000,
        )
        if history.empty or "test/nash_gap_mean" not in history.columns:
            print(f"  WARN: no history for {name}")
            continue
        # Drop rows where mean is NaN (some early steps may have train-only logs)
        history = history.dropna(subset=["test/nash_gap_mean"])
        worst_col = "test/nash_gap_worst" if "test/nash_gap_worst" in history.columns else None
        for _, row in history.iterrows():
            rows.append({
                "method": method,
                "T": T,
                "seed": seed,
                "step": int(row["_step"]),
                "nash_gap_mean": float(row["test/nash_gap_mean"]),
                "nash_gap_worst": float(row[worst_col]) if worst_col is not None and pd.notna(row[worst_col]) else float("nan"),
            })
        coverage[method][T].add(seed)
        print(f"  pulled {len(history):4d} points from {name}")

    # Coverage summary
    print()
    print("Coverage by (method, T):")
    for m in METHOD_PATTERNS:
        for T in sorted(EXPECTED_T_VALUES):
            seeds = sorted(coverage[m][T])
            missing = EXPECTED_SEEDS - coverage[m][T]
            tag = "✓" if not missing else f"missing seeds {sorted(missing)}"
            print(f"  {m:>10}  T={T:<3}  seeds={seeds}  {tag}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    print(f"\nWrote {len(df):,} rows to {out_path}")


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wandb-project", type=str,
                   default=None,
                   help="W&B project path, for example entity/NAR-GT-eis-matched.")
    p.add_argument("--out", type=str,
                   default="results/figures/learning_curves/baselines_eis_curves.csv")
    return p


if __name__ == "__main__":
    args = build_argparser().parse_args()
    main(args)
