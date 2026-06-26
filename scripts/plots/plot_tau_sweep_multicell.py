"""τ-sweep across recipes at T=32 and T=64.

2x2 grid:
  Top row    — mean OOD NE gap vs τ at T=32 (left) and T=64 (right)
  Bottom row — normalised attention entropy (ent / log T) vs τ at the same Ts

The figure supports the §5.5.3 message:
- the U-curve confirms attention dilution as the OOD failure mechanism,
- the sweet-spot τ shifts with OOD severity and with how much in-trained
  sharpness the recipe already has,
- the bottom row visualises the mechanism directly: as τ decreases,
  attention sharpens; the cell-specific τ at which entropy crosses the
  in-distribution reference (T=16, ent/lnT ≈ 0.70) lines up with the
  NE-gap minimum in the same column.

Reads multi-seed τ-sweep JSONs from results/eval/temp_sweep/. Each JSON row
carries both `mean` (NE gap) and `ent_lnT` (normalised attention entropy)
per τ. Cells with fewer seeds present get narrower bands and are silently
included.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
TAU_DIR = REPO_ROOT / "results" / "eval" / "temp_sweep"

CELLS = [
    # (label_in_json, display_name, group, color)
    # Specialists in cool blues (legend row 1); generalists in warm reds (row 2).
    ("v62_specialist_50k",            "NAR-GT specialist",         "spec", "#1f4e79"),  # cobalt
    ("decay_fp_specialist_T16_K30",     "NAR-FP-decay specialist",   "spec", "#4a90d4"),  # sky
    ("decay_omwu_specialist_T16_K30",   "NAR-OMWU-decay specialist", "spec", "#2ca0a3"),  # teal
    ("decay_rmplus_specialist_T16_K30", "NAR-RM+-decay specialist",  "spec", "#1e3a8a"),  # indigo
    ("gen_v62_50k",                   "NAR-GT generalist",         "gen",  "#b91c1c"),  # red
    ("gen_decay_fp",                  "NAR-FP-decay generalist",   "gen",  "#ea580c"),  # orange-red
    ("gen_decay_omwu",                "NAR-OMWU-decay generalist", "gen",  "#dc2626"),  # vivid red
    ("gen_decay_rmplus",              "NAR-RM+-decay generalist",  "gen",  "#7c2d12"),  # dark brown-red
]

CANONICAL_TAUS = [0.1, 0.3, 0.5, 0.7, 0.9, 1.0, 1.5]

# In-distribution references (self-supervised specialist evaluated at T=16)
INDIST_NE_GAP = 0.034
INDIST_ENT_LNT = 0.70


def _load_seed(label: str, T: int, seed: int, tau_dir: Path):
    suffix = "" if seed == 42 else f"_s{seed}"
    p = tau_dir / f"{label}_T{T}{suffix}.json"
    if not p.exists():
        return None
    with open(p) as f:
        return json.load(f)


def _gather(label: str, T: int, field: str, tau_dir: Path):
    """Return {tau: [vals across present seeds]} for `field` (`mean` or `ent_lnT`)."""
    by_tau: dict[float, list[float]] = {}
    for seed in (42, 43, 44):
        d = _load_seed(label, T, seed, tau_dir)
        if d is None:
            continue
        for row in d["rows"]:
            tau = float(row["tau"])
            if field in row and row[field] is not None:
                by_tau.setdefault(tau, []).append(float(row[field]))
    return by_tau


SWEET_SPOT_TAU = {32: 0.9, 64: 0.7}


def _panel(ax, T: int, field: str, indist: float | None,
           indist_label: str, *, ylabel: str, ymin_clip: float = 1e-3,
           log_y: bool = False, tau_dir: Path = TAU_DIR) -> None:
    for label, display, _group, color in CELLS:
        by_tau = _gather(label, T, field, tau_dir)
        if not by_tau:
            continue
        taus = sorted(by_tau)
        means, stds = [], []
        for t in taus:
            vals = by_tau[t]
            means.append(statistics.mean(vals))
            stds.append(statistics.stdev(vals) if len(vals) > 1 else 0.0)
        taus = np.array(taus)
        means = np.array(means)
        stds = np.array(stds)
        ax.fill_between(taus, np.maximum(means - stds, ymin_clip), means + stds,
                        color=color, alpha=0.15, linewidth=0)
        ax.plot(taus, means, color=color, lw=1.8, alpha=0.95,
                marker="o", markersize=4, label=display)

    # Panel-specific sweet-spot vertical guide
    tau_star = SWEET_SPOT_TAU.get(T)
    if tau_star is not None:
        ax.axvline(tau_star, color="#1f2937", linestyle=":", lw=1.8, alpha=0.9)

    # Horizontal in-distribution reference
    if indist is not None:
        ax.axhline(indist, color="#374151", linestyle="--", lw=1.0, alpha=0.6)
        ax.annotate(indist_label, xy=(0.15, indist),
                    xytext=(0, 4), textcoords="offset points",
                    fontsize=8.0, color="#374151", alpha=0.85)

    ax.set_xlabel(r"$\tau$", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=10.5)
    if log_y:
        ax.set_yscale("log")
    ax.set_xlim(0.05, 1.6)
    ax.grid(True, which="both", alpha=0.25, linewidth=0.6)


def main(args) -> None:
    tau_dir = Path(args.input_dir)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True)

    # Top row: NE gap
    _panel(axes[0, 0], 32, "mean", INDIST_NE_GAP,
           f"in-distribution at $T=16$ ({INDIST_NE_GAP:.3f})",
           ylabel="Mean OOD NE gap", log_y=args.log_y, tau_dir=tau_dir)
    _panel(axes[0, 1], 64, "mean", INDIST_NE_GAP,
           f"in-distribution at $T=16$ ({INDIST_NE_GAP:.3f})",
           ylabel="Mean OOD NE gap", log_y=args.log_y, tau_dir=tau_dir)

    # Bottom row: ent / log T
    _panel(axes[1, 0], 32, "ent_lnT", INDIST_ENT_LNT,
           f"in-distribution at $T=16$ ({INDIST_ENT_LNT:.2f})",
           ylabel=r"Attention entropy / $\log T$",
           ymin_clip=0.0, tau_dir=tau_dir)
    _panel(axes[1, 1], 64, "ent_lnT", INDIST_ENT_LNT,
           f"in-distribution at $T=16$ ({INDIST_ENT_LNT:.2f})",
           ylabel=r"Attention entropy / $\log T$",
           ymin_clip=0.0, tau_dir=tau_dir)

    # Column titles only on top row
    axes[0, 0].set_title(r"$T_{\mathrm{test}} = 32$", fontsize=12, pad=10)
    axes[0, 1].set_title(r"$T_{\mathrm{test}} = 64$", fontsize=12, pad=10)

    # Suppress x-labels on top row (they share x)
    for ax in (axes[0, 0], axes[0, 1]):
        ax.set_xlabel("")

    # Shared legend below the figure
    handles_by_label = {}
    for ax in axes.ravel():
        handles, labels = ax.get_legend_handles_labels()
        handles_by_label.update(dict(zip(labels, handles)))
    if handles_by_label:
        blank = plt.Line2D([], [], linestyle='', label='')
        new_handles = [blank, blank]
        new_labels = ['SPECIALISTS:', 'GENERALISTS:']
        for spec, gen in zip(CELLS[:4], CELLS[4:]):
            if spec[1] in handles_by_label or gen[1] in handles_by_label:
                new_handles += [
                    handles_by_label.get(spec[1], blank),
                    handles_by_label.get(gen[1], blank),
                ]
                new_labels += [
                    spec[1] if spec[1] in handles_by_label else "",
                    gen[1] if gen[1] in handles_by_label else "",
                ]
        fig.legend(new_handles, new_labels, loc="lower center", ncol=5,
                   fontsize=9, frameon=False, bbox_to_anchor=(0.5, -0.015))
    else:
        fig.text(0.5, 0.01, f"No tau-sweep JSONs found in {tau_dir}",
                 ha="center", va="bottom", fontsize=9, color="#374151")

    # Label each panel's sweet-spot τ on the bottom row
    for (col_T, col_ax) in ((32, axes[1, 0]), (64, axes[1, 1])):
        tau_star = SWEET_SPOT_TAU[col_T]
        ymax = col_ax.get_ylim()[1]
        col_ax.annotate(rf"$\tau^\ast = {tau_star}$",
                        xy=(tau_star, ymax * 0.92), xytext=(8, 0),
                        textcoords="offset points",
                        fontsize=8.5, color="#374151",
                        rotation=90, va="top", ha="center")

    fig.tight_layout(rect=[0, 0.025, 1, 1])

    out = Path(args.output_path) if args.output_path else \
        REPO_ROOT / "results" / "figures" / "ood" / "tau_sweep_multicell.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=160, bbox_inches="tight")
    print(f"Saved: {out}")
    print(f"Saved: {out.with_suffix('.png')}")


def build_argparser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", type=str, default=str(TAU_DIR),
                   help="Directory containing tau-sweep JSONs.")
    p.add_argument("--output-path", type=str, default=None)
    p.add_argument("--log-y", action="store_true",
                   help="Log-scale the NE-gap (top row) y-axis. The attention "
                        "row stays linear since it's already bounded in [0, 1].")
    return p


if __name__ == "__main__":
    main(build_argparser().parse_args())
