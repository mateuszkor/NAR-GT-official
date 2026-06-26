"""Plot baseline mean NE-gap learning curves on EIS as a 1x3-panel figure.

Reads the CSV produced by fetch_baselines_eis_curves.py and renders three
panels arranged as 1 row x 3 columns (T=5, T=16, T=64). Each panel shows
one curve per method, mean across 3 seeds, with a +/- 1 std shaded band.

Layout follows Liu 2024 Figure 6 (NE Gap vs gradient steps, shaded bands,
one panel per game size).

Usage:
    python scripts/plots/plot_baselines_eis_figure.py \\
        --csv results/figures/learning_curves/baselines_eis_curves.csv \\
        --out results/figures/learning_curves/baselines_learning_curves_eis
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd


METHOD_ORDER = ["MLP21", "MLP23", "EquivMLP", "NES", "NfgT"]

METHOD_COLORS = {
    "MLP21": "#d95f02",
    "MLP23": "#d62728",
    "EquivMLP": "#1b9e77",
    "NES": "#1f77b4",
    "NfgT": "#7570b3",
}


def aggregate_seeds(df: pd.DataFrame, metric_col: str) -> pd.DataFrame:
    """Per (method, T, step), compute mean and std of `metric_col` across seeds.

    Deduplicates within (method, T, seed, step) first so wandb run duplicates
    (same name, multiple wandb entries) don't inflate the std.
    """
    deduped = df.groupby(["method", "T", "seed", "step"], as_index=False)[metric_col].mean()
    grp = deduped.groupby(["method", "T", "step"])[metric_col]
    agg = grp.agg(["mean", "std", "count"]).reset_index()
    agg = agg.rename(columns={"mean": f"{metric_col}_mean",
                              "std": f"{metric_col}_std",
                              "count": "n_seeds"})
    return agg


def step_formatter(x, pos):
    """Format gradient steps as '0k', '50k', '100k', '150k', '200k' etc."""
    if x == 0:
        return "0"
    return f"{int(x/1000)}k"


def plot_panel(ax, agg: pd.DataFrame, T: int, methods: list,
               metric_col: str, ylabel: str, show_xlabel: bool,
               ema_alpha: float | None = None) -> None:
    """Render one panel.

    If ema_alpha is set, apply exponential moving average to the per-step
    mean and std before plotting. Smooths jagged worst-case curves while
    preserving the underlying trend. alpha is the standard EMA weight on
    the new sample (smaller alpha = more smoothing).
    """
    mean_col = f"{metric_col}_mean"
    std_col = f"{metric_col}_std"
    for method in methods:
        sub = agg[(agg["method"] == method) & (agg["T"] == T)].sort_values("step").copy()
        if sub.empty:
            continue
        if ema_alpha is not None:
            sub[mean_col] = sub[mean_col].ewm(alpha=ema_alpha, adjust=False).mean()
            sub[std_col] = sub[std_col].ewm(alpha=ema_alpha, adjust=False).mean()
        color = METHOD_COLORS[method]
        ax.plot(sub["step"], sub[mean_col], label=method, color=color, linewidth=1.4)
        upper = sub[mean_col] + sub[std_col].fillna(0)
        lower = (sub[mean_col] - sub[std_col].fillna(0)).clip(lower=0)
        ax.fill_between(sub["step"], lower, upper, color=color, alpha=0.15)
    if show_xlabel:
        ax.set_xlabel("Gradient steps", fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_xlim(0, 200_000)
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_formatter(FuncFormatter(step_formatter))
    ax.set_xticks([0, 50_000, 100_000, 150_000, 200_000])
    ax.grid(True, alpha=0.3)
    ax.tick_params(labelsize=9)


def main(args) -> None:
    df = pd.read_csv(args.csv)
    print(f"Loaded {len(df):,} rows from {args.csv}")
    print(f"  Methods: {sorted(df['method'].unique())}")
    print(f"  Ts:      {sorted(df['T'].unique())}")
    print(f"  Seeds:   {sorted(df['seed'].unique())}")

    agg_mean = aggregate_seeds(df, "nash_gap_mean")
    print(f"  Mean aggregated to {len(agg_mean):,} (method, T, step) cells")

    Ts = [5, 16, 64]
    fig, axes = plt.subplots(1, len(Ts), figsize=(13, 3.8),
                             sharex="col", squeeze=False)

    for i, T in enumerate(Ts):
        plot_panel(axes[0, i], agg_mean, T, METHOD_ORDER,
                   metric_col="nash_gap_mean",
                   ylabel="Mean NE Gap",
                   show_xlabel=True)
        axes[0, i].set_title(rf"$T = {T}$", fontsize=12)

    # Shared legend at the top
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center",
               bbox_to_anchor=(0.5, 1.0),
               ncol=len(METHOD_ORDER), fontsize=10, frameon=False)

    fig.tight_layout(rect=[0, 0, 1, 0.96])

    out_stem = Path(args.out)
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        out_path = out_stem.with_suffix(f".{ext}")
        fig.savefig(out_path, bbox_inches="tight", dpi=150)
        print(f"  saved {out_path}")
    plt.close(fig)


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=str,
                   default="results/figures/learning_curves/baselines_eis_curves.csv")
    p.add_argument("--out", type=str,
                   default="results/figures/learning_curves/baselines_learning_curves_eis")
    return p


if __name__ == "__main__":
    args = build_argparser().parse_args()
    main(args)
