"""Fig 5.5.X: Attention dispersion diagnostic across game sizes.

1x2 panels visualising the hypothesis test of section 5.5.3:
  Left  - normalised entropy H/log(T+1) vs T (Velickovic 2024 prediction)
  Right - pre-softmax logit std vs T (bounded-logit precondition)

Reads multi-seed logit-diag JSONs from --input-dir. Each JSON contains one
row per T in {5, 16, 32, 64} with `pre_logit_std`,
`post_max_weight`, `ent_over_lnT`. Cells with fewer seeds present get
narrower bands and are silently included; cells with no data are skipped.

Colour = supervision recipe (no-trace, FP-decay, OMWU-decay, RM+-decay).
Line style = specialist (solid) vs generalist (dashed).

Style matches plot_tau_sweep_multicell.py.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DIAG_DIR = REPO_ROOT / "results" / "eval" / "logit_diag"

# (label_in_json, display_name, group, color)
# Specialists in cool blues (legend row 1); generalists in warm reds (row 2).
CELLS = [
    ("v62_specialist_50k",              "NAR-GT specialist",         "spec", "#1f4e79"),  # cobalt
    ("decay_fp_specialist_T16_K30",     "NAR-FP-decay specialist",   "spec", "#4a90d4"),  # sky
    ("decay_omwu_specialist_T16_K30",   "NAR-OMWU-decay specialist", "spec", "#2ca0a3"),  # teal
    ("decay_rmplus_specialist_T16_K30", "NAR-RM+-decay specialist",  "spec", "#1e3a8a"),  # indigo
    ("gen_v62_50k",                   "NAR-GT generalist",         "gen",  "#b91c1c"),  # red
    ("gen_decay_fp",                  "NAR-FP-decay generalist",   "gen",  "#ea580c"),  # orange-red
    ("gen_decay_omwu",                "NAR-OMWU-decay generalist", "gen",  "#dc2626"),  # vivid red
    ("gen_decay_rmplus",              "NAR-RM+-decay generalist",  "gen",  "#7c2d12"),  # dark brown-red
]

CANONICAL_TS = [5, 16, 32, 64]
T_TRAIN = 16
UNIFORM_BOUND = 1.0


def _load_seed(input_dir: Path, label: str, seed: int):
    suffix = "" if seed == 42 else f"_s{seed}"
    p = input_dir / f"{label}{suffix}.json"
    if not p.exists():
        return None
    return json.load(open(p))


def _gather(input_dir: Path, label: str, field: str):
    """Return {T: [vals across present seeds]} for `field`."""
    by_T: dict[int, list[float]] = {}
    for seed in (42, 43, 44):
        d = _load_seed(input_dir, label, seed)
        if d is None:
            continue
        for row in d["results"]:
            T = int(row["T"])
            if field in row and row[field] is not None:
                by_T.setdefault(T, []).append(float(row[field]))
    return by_T


def _panel(ax, input_dir: Path, field: str, ylabel: str, *, indist_ref: float | None = None,
           indist_label: str = "") -> None:
    for label, display, group, color in CELLS:
        linestyle = "-" if group == "spec" else "--"
        by_T = _gather(input_dir, label, field)
        if not by_T:
            continue
        Ts = sorted(by_T)
        means, stds = [], []
        for t in Ts:
            vals = by_T[t]
            means.append(statistics.mean(vals))
            stds.append(statistics.stdev(vals) if len(vals) > 1 else 0.0)
        Ts = np.array(Ts)
        means = np.array(means)
        stds = np.array(stds)
        ax.fill_between(Ts, means - stds, means + stds,
                        color=color, alpha=0.15, linewidth=0)
        ax.plot(Ts, means, color=color, lw=1.8, alpha=0.95,
                marker="o", markersize=5, linestyle=linestyle, label=display)

    if indist_ref is not None:
        ax.axhline(indist_ref, color="#374151", linestyle="--", lw=1.0, alpha=0.6)
        ax.annotate(indist_label,
                    xy=(64, indist_ref), xytext=(0, -12), textcoords="offset points",
                    fontsize=8.5, color="#374151", alpha=0.85, ha="right")

    ax.axvline(T_TRAIN, color="#374151", linestyle=":", lw=1.0, alpha=0.5)

    ax.set_xlabel(r"$T_{\mathrm{test}}$", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=10.5)
    ax.set_xticks(CANONICAL_TS)
    ax.set_xticklabels([str(t) for t in CANONICAL_TS])
    ax.grid(True, which="both", alpha=0.25, linewidth=0.6)


def main(args) -> None:
    input_dir = Path(args.input_dir)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))

    _panel(axes[0], input_dir, "pre_logit_std",
           ylabel="Pre-softmax logit standard deviation")
    axes[0].set_ylim(0.2, 2.0)

    _panel(axes[1], input_dir, "post_max_weight",
           ylabel="Maximum attention weight")
    axes[1].set_ylim(0.0, 0.6)

    _panel(axes[2], input_dir, "ent_over_lnT",
           ylabel=r"Attention entropy $H / \log(T+1)$",
           indist_ref=UNIFORM_BOUND,
           indist_label="uniform attention bound")
    axes[2].set_ylim(0.6, 1.0)

    axes[0].set_title("(a) Pre-softmax logit scale", fontsize=11, pad=8)
    axes[1].set_title("(b) Maximum attention weight", fontsize=11, pad=8)
    axes[2].set_title("(c) Post-softmax entropy", fontsize=11, pad=8)

    for ax in axes:
        ymax = ax.get_ylim()[1]
        ax.annotate(r"$T_{\mathrm{train}}$", xy=(T_TRAIN, ymax),
                    xytext=(3, -12), textcoords="offset points",
                    fontsize=8.5, color="#374151", alpha=0.85)

    handles, labels = axes[0].get_legend_handles_labels()
    # Interleave for matplotlib's column-first fill: each column carries one
    # recipe with specialist on row 1, generalist on row 2.
    blank = plt.Line2D([], [], linestyle='', label='')
    spec_h, gen_h = handles[:4], handles[4:]
    spec_l, gen_l = labels[:4],  labels[4:]
    new_handles = [blank, blank]
    new_labels  = ['SPECIALISTS:', 'GENERALISTS:']
    for i in range(4):
        new_handles += [spec_h[i], gen_h[i]]
        new_labels  += [spec_l[i], gen_l[i]]
    fig.legend(new_handles, new_labels, loc="lower center", ncol=5,
               fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, -0.04))

    fig.tight_layout(rect=[0, 0.06, 1, 1])

    out = Path(args.output_path) if args.output_path else \
        REPO_ROOT / "results" / "figures" / "ood" / "attention_dispersion_diagnostic.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=160, bbox_inches="tight")
    print(f"Saved: {out}")
    print(f"Saved: {out.with_suffix('.png')}")


def build_argparser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", type=str, default=str(DIAG_DIR),
                   help="Directory containing attention_logit_diag JSON files.")
    p.add_argument("--output-path", type=str, default=None)
    return p


if __name__ == "__main__":
    main(build_argparser().parse_args())
