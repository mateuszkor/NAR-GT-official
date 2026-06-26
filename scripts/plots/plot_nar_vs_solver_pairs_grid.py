"""Grid of NAR-vs-solver-pair per-step NE-gap panels.

Two grid variants, switched via --variant:
  - baseline : 2x3 grid (K = 8, 30, 100), no self-supervised overlay.
               Reads trace_K{K}_T{T}_{teacher}.json (NARs trained with
               constant lh=0.2 across all 50k steps).
  - decay    : 2x2 grid (K = 8, 30), with the 50k self-supervised overlay.
               Reads trace_decay_K{K}_T{T}_{teacher}.json (NARs trained
               with lh decayed over the first 5k steps, then 0).

Each panel auto-skips teachers whose trace JSON is missing (same logic as
plot_nar_vs_solver_pairs.py) and falls back to a "pending training" stub
when no teacher data exists yet for that (T, K) cell. Shared y-axis so
divergence vs convergence is directly comparable across panels; ymax
defaults to 0.75 (baseline; fits the T=16 K=30 NAR-OMWU divergence ~0.7)
or 0.5 (decay; must clear the T=16 OMWU solver plateau ~0.34).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


PAIR_COLOR = {'fp': '#1f77b4', 'omwu': '#2ca02c', 'rmplus': '#d62728'}
NAR_PRETTY = {'fp': 'NAR-FP', 'omwu': 'NAR-OMWU', 'rmplus': 'NAR-RM+'}
# At K_train=30 the three NAR trace-decay variants cluster within ~0.001 of
# each other. Stagger their z-orders so FP (the canonical reference) sits on
# top, then OMWU, then RM+; otherwise the last-plotted curve fully occludes
# the others where they overlap.
NAR_ZORDER = {'fp': 6.3, 'omwu': 6.2, 'rmplus': 6.1}
SOLVER_PRETTY = {'fp': 'FP (Cesàro)',
                 'omwu': 'OMWU (last-iter)',
                 'rmplus': 'RM+ (Cesàro)'}
OMWU_ETA = {5: 0.1, 16: 0.05, 64: 0.05}
TEACHERS = ['fp', 'omwu', 'rmplus']


def load(p: Path) -> dict:
    with open(p) as f:
        return json.load(f)


def v62_50k_path(base: Path, T: int, K: int, seed: int = 42) -> Path:
    """Self-supervised 50k per-step JSON. T=16 K=8 has three teacher-reference variants
    (same network curve); the 'fp' file is canonical. Seeds other than 42
    use a single canonical file per (T, K) with `_s{seed}` suffix."""
    if seed != 42:
        return base / 'v62_per_step' / f'v62_K{K}_T{T}_50k_s{seed}.json'
    if T == 16 and K == 8:
        return base / 'v62_per_step' / f'v62_K{K}_T{T}_50k_fp.json'
    return base / 'v62_per_step' / f'v62_K{K}_T{T}_50k.json'


def resolve_sources(base: Path, T: int, K: int,
                    variant: str = 'baseline',
                    seed: int = 42) -> tuple[dict, dict]:
    prefix = 'trace_decay_' if variant == 'decay' else 'trace_'
    seed_tag = '' if seed == 42 else f'_s{seed}'
    nar_files = {t: base / 'trace_per_step' /
                    f'{prefix}K{K}_T{T}_{t}{seed_tag}.json'
                 for t in TEACHERS}
    sdir = base / 'solvers'
    solver_files = {
        'fp':     sdir / f'solver_fp_T{T}_K130.json',
        'rmplus': sdir / f'solver_rmplus_T{T}_K130.json',
        'omwu':   sdir / f'solver_omwu_T{T}_K130_eta'
                  f'{str(OMWU_ETA[T]).replace(".", "p")}.json',
    }
    return nar_files, solver_files


def _collect_seed_curves(base: Path, T: int, K: int, variant: str,
                         seeds: list[int], N: int,
                         ) -> tuple[dict, np.ndarray | None]:
    """Return (per-teacher stacked seed arrays, v62 stacked seed array).

    Per-teacher dict keys are 'fp'/'omwu'/'rmplus' with values of shape
    [n_present_seeds, T_steps]. Missing seed files are silently skipped.
    v62 stacked array has shape [n_present_seeds, T_steps] or None if no
    v62 files exist (caller decides whether to ask for v62)."""
    nar_stacks: dict[str, list] = {t: [] for t in TEACHERS}
    for s in seeds:
        nar_files, _ = resolve_sources(base, T, K, variant=variant, seed=s)
        for t, p in nar_files.items():
            if p.exists():
                nar_stacks[t].append(np.array(load(p)['network_gaps_per_step'])[:N])
    nar_arrays = {t: np.stack(curves) for t, curves in nar_stacks.items() if curves}
    v62_curves = []
    for s in seeds:
        v62_p = v62_50k_path(base, T, K, seed=s)
        if v62_p.exists():
            v62_curves.append(np.array(load(v62_p)['network_gaps_per_step'])[:N])
    v62_arr = np.stack(v62_curves) if v62_curves else None
    return nar_arrays, v62_arr


def draw_panel(ax, base: Path, T: int, K: int, N: int,
               variant: str = 'baseline',
               show_v62: bool = False,
               seeds: list[int] | None = None,
               style: str = 'overlay',
               omit: set[tuple[int, int, str]] | None = None,
               ) -> tuple[list[str], bool]:
    """Plot NAR/solver pairs; return (teachers, self_supervised_drawn).

    style='overlay' draws each seed as its own line at reduced opacity.
    style='mean' draws the across-seed mean without a shaded band.
    style='mean-std' draws the across-seed mean with a +/- 1 std shaded band."""
    seeds = seeds or [42]
    omit = omit or set()
    nar_arrays, v62_arr = _collect_seed_curves(base, T, K, variant, seeds, N)
    nar_arrays = {t: curves for t, curves in nar_arrays.items()
                  if (T, K, t) not in omit}
    _, solver_files = resolve_sources(base, T, K, variant=variant, seed=seeds[0])

    if show_v62 and v62_arr is None:
        v62_arr = None
    elif not show_v62:
        v62_arr = None

    if not nar_arrays and v62_arr is None:
        return [], False

    solvers = {}
    for t in nar_arrays:
        raw = load(solver_files[t])
        key = ('solver_gaps_per_iter' if 'solver_gaps_per_iter' in raw
               else 'teacher_gaps_per_iter')
        solvers[t] = np.array(raw[key])[1:N + 1]

    steps = np.arange(1, N + 1)
    plotted = [t for t in TEACHERS if t in nar_arrays]
    nar_tag = ' (decay)' if variant == 'decay' else ''

    if style in ('mean', 'mean-std'):
        v62_drawn = False
        if v62_arr is not None:
            mean = v62_arr.mean(axis=0)
            std = v62_arr.std(axis=0, ddof=0) if v62_arr.shape[0] > 1 else np.zeros_like(mean)
            if style == 'mean-std':
                ax.fill_between(steps[:len(mean)], np.maximum(mean - std, 0), mean + std,
                                color='#000000', alpha=0.15, zorder=7,
                                linewidth=0)
            ax.plot(steps[:len(mean)], mean, color='#000000', lw=2.4,
                    alpha=0.95, linestyle=(0, (6, 3)),
                    dash_capstyle='round',
                    label='NAR-GT (50k)', zorder=8)
            v62_drawn = True

        for t in plotted:
            col = PAIR_COLOR[t]
            solver_lbl = (SOLVER_PRETTY[t] if t != 'omwu'
                          else f'OMWU (last-iter, η={OMWU_ETA[T]:g})')
            ax.plot(steps[:len(solvers[t])], solvers[t], color=col, lw=1.6,
                    linestyle='--', alpha=0.85, label=solver_lbl, zorder=4)
            curves = nar_arrays[t]
            mean = curves.mean(axis=0)
            std = curves.std(axis=0, ddof=0) if curves.shape[0] > 1 else np.zeros_like(mean)
            if style == 'mean-std':
                ax.fill_between(steps[:len(mean)], np.maximum(mean - std, 0), mean + std,
                                color=col, alpha=0.18, zorder=NAR_ZORDER[t] - 1,
                                linewidth=0)
            ax.plot(steps[:len(mean)], mean, color=col, lw=1.8, alpha=0.95,
                    solid_capstyle='round',
                    label=f'{NAR_PRETTY[t]}{nar_tag}', zorder=NAR_ZORDER[t])
        return plotted, v62_drawn

    multi_seed = len(seeds) > 1
    seed_alpha = 0.6 if multi_seed else 0.80
    seed_lw = 1.3 if multi_seed else 1.5

    v62_drawn = False
    if v62_arr is not None:
        for i, curve in enumerate(v62_arr):
            ax.plot(steps[:len(curve)], curve, color='#000000',
                    lw=2.4 if not multi_seed else 2.0,
                    alpha=0.85, linestyle=(0, (6, 3)),
                    dash_capstyle='round',
                    label='NAR-GT (50k)' if i == 0 else '_nolegend_', zorder=8)
        v62_drawn = True

    for t in plotted:
        col = PAIR_COLOR[t]
        solver_lbl = (SOLVER_PRETTY[t] if t != 'omwu'
                      else f'OMWU (last-iter, η={OMWU_ETA[T]:g})')
        ax.plot(steps[:len(solvers[t])], solvers[t], color=col, lw=1.6,
                linestyle='--', alpha=0.85, label=solver_lbl, zorder=4)
        for i, curve in enumerate(nar_arrays[t]):
            ax.plot(steps[:len(curve)], curve, color=col, lw=seed_lw,
                    alpha=seed_alpha, solid_capstyle='round',
                    label=f'{NAR_PRETTY[t]}{nar_tag}' if i == 0 else '_nolegend_',
                    zorder=NAR_ZORDER[t])
    return plotted, v62_drawn


def draw_pending(ax, T: int, K: int, variant: str = 'baseline') -> None:
    label_suffix = ' (decay)' if variant == 'decay' else ''
    ax.text(0.5, 0.5, f'T={T}, K={K}\npending training{label_suffix}',
            transform=ax.transAxes, ha='center', va='center',
            fontsize=12, color='#888888', style='italic')


def add_k_guide(ax, K: int, ymax_for_text: float) -> None:
    ax.axvline(K, color='#222222', ls=(0, (5, 3)), lw=1.5, alpha=0.85,
               zorder=2)
    ax.annotate(f'K = {K}', xy=(K, ymax_for_text),
                xytext=(4, -4), textcoords='offset points',
                ha='left', va='top', fontsize=9, color='#222222',
                fontweight='bold')


def add_panel_legend(ax, plotted: list[str], v62_drawn: bool = False,
                     T: int | None = None, K: int | None = None) -> None:
    handles, labels = ax.get_legend_handles_labels()
    if not handles:
        return
    off = 1 if v62_drawn else 0
    n = len(plotted)
    nar_idx = [off + 2 * i + 1 for i in range(n)]   # NAR handles
    sol_idx = [off + 2 * i for i in range(n)]        # solver handles
    # Column-major layout: learned curves in col 1, solvers in col 2.
    if v62_drawn:
        idx = [0] + nar_idx + sol_idx
    else:
        idx = nar_idx + sol_idx
    ncol = 2 if n >= 1 else 1
    legend_kwargs = {
        'loc': 'upper right',
        'fontsize': 8.6,
        'framealpha': 0.96,
        'facecolor': 'white',
        'edgecolor': '#cccccc',
        'ncol': ncol,
        'handlelength': 1.7,
        'columnspacing': 0.95,
        'borderpad': 0.35,
        'labelspacing': 0.25,
    }
    if T == 16 and K == 8:
        legend_kwargs.update({'loc': 'upper right', 'bbox_to_anchor': (1.0, 0.86)})
    leg = ax.legend([handles[i] for i in idx], [labels[i] for i in idx],
                    **legend_kwargs)
    leg.set_zorder(20)


def main(args) -> None:
    N = args.max_step
    base = Path(args.input_dir)

    variant = args.variant
    # Decay grid drops K=100 and overlays the compute-matched self-supervised baseline.
    show_v62 = (variant == 'decay')
    K_cols = [8, 30] if variant == 'decay' else [8, 30, 100]
    T_rows = [5, 16]
    n_cols = len(K_cols)
    fig_w = 13 if n_cols == 2 else 18
    fig, axes = plt.subplots(2, n_cols, figsize=(fig_w, 9),
                             sharex=True, sharey=True)
    configs = [(axes[i, j], T_rows[i], K_cols[j])
               for i in range(2) for j in range(n_cols)]

    panel_plotted: dict = {}
    for ax, T, K in configs:
        panel_plotted[(T, K)] = draw_panel(ax, base, T=T, K=K, N=N,
                                           variant=variant,
                                           show_v62=show_v62,
                                           seeds=args.seeds,
                                           style=args.style,
                                           omit=set(tuple(item)
                                                    for item in args.omit_curve))

    # Shared limits (sharey propagates from axes[0,0]). Defaults differ by
    # variant: baseline 0.75 (fits NAR-OMWU divergence to ~0.7); decay 0.5
    # (the OMWU solver plateaus at ~0.34 at T=16, so ymax must clear that
    # even though decayed NARs themselves stay much lower).
    ymax = (args.ymax if args.ymax is not None
            else (0.5 if variant == 'decay' else 0.75))
    axes[0, 0].set_ylim(0.0, ymax)
    axes[0, 0].set_xlim(0.5, N + N * 0.02)

    for ax, T, K in configs:
        plotted, v62_drawn = panel_plotted[(T, K)]
        if plotted or v62_drawn:
            add_k_guide(ax, K, ymax)
            add_panel_legend(ax, plotted, v62_drawn=v62_drawn, T=T, K=K)
            ax.grid(True, alpha=0.25)
        else:
            draw_pending(ax, T, K, variant=variant)
            ax.grid(True, alpha=0.25)

    # Column titles (top row), row labels (left column), x-labels (bottom row).
    for j, K in enumerate(K_cols):
        axes[0, j].set_title(rf"$K_{{\mathrm{{train}}}} = {K}$",
                             fontsize=12, pad=10)
    for i, T in enumerate(T_rows):
        axes[i, 0].set_ylabel(f'T = {T} EIS\nNE gap', fontsize=11)
    for j in range(n_cols):
        axes[1, j].set_xlabel('Processor step / solver iteration', fontsize=11)

    fig.tight_layout()

    if args.output_path:
        out = Path(args.output_path)
    else:
        tag = '_decay' if variant == 'decay' else ''
        # Add a seed tag only when we're not in the canonical single-seed=42 case.
        seed_tag = ''
        if args.seeds != [42]:
            seed_tag = '_seeds' + '_'.join(str(s) for s in args.seeds)
        out = Path(f'results/figures/v62_per_step/'
                   f'nar_vs_solver_pairs_grid{tag}{seed_tag}.pdf')
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches='tight')
    fig.savefig(out.with_suffix('.png'), dpi=160, bbox_inches='tight')
    print(f"Saved: {out}")
    print(f"Saved: {out.with_suffix('.png')}")


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dir', type=str, default='results/figures')
    p.add_argument('--variant', type=str, default='baseline',
                   choices=['baseline', 'decay'],
                   help='Which lh schedule to plot: baseline (constant 0.2) '
                        'or decay (decayed over first 5k steps).')
    p.add_argument('--max-step', type=int, default=130)
    p.add_argument('--ymax', type=float, default=None,
                   help='Shared y-axis upper limit. Default depends on variant: '
                        '0.75 baseline (fits NAR-OMWU divergence), 0.5 decay '
                        '(must clear the T=16 OMWU solver plateau ~0.34).')
    p.add_argument('--output-path', type=str, default=None)
    p.add_argument('--seeds', type=int, nargs='+', default=[42],
                   help='List of seeds to plot. Default [42] reproduces the '
                        'single-seed figure. With multiple seeds the style '
                        'controls how they are rendered (see --style).')
    p.add_argument('--style', type=str, default='overlay',
                   choices=['overlay', 'mean', 'mean-std'],
                   help='Multi-seed rendering style. overlay: each seed drawn '
                        'as its own line at reduced opacity (default). '
                        'mean: draw the across-seed mean without shaded bands. '
                        'mean-std: draw the across-seed mean with a +/- 1 std '
                        'shaded band. Missing seed files per (T,K,teacher) '
                        'are silently skipped, so cells with fewer seeds have '
                        'narrower or zero-width bands.')
    p.add_argument('--omit-curve', type=str, nargs='*', default=[],
                   metavar='T:K:TEACHER',
                   help='Optionally omit a learned teacher curve and matching '
                        'solver from a panel, e.g. 5:8:fp. TEACHER is one of '
                        'fp, omwu, rmplus.')
    return p


if __name__ == '__main__':
    args = build_argparser().parse_args()
    parsed_omit = []
    for spec in args.omit_curve:
        try:
            T_s, K_s, teacher = spec.split(':')
            if teacher not in TEACHERS:
                raise ValueError
            parsed_omit.append((int(T_s), int(K_s), teacher))
        except ValueError as exc:
            raise SystemExit(f'Invalid --omit-curve spec: {spec}') from exc
    args.omit_curve = parsed_omit
    main(args)
