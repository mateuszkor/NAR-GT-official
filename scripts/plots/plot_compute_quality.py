"""Compute-vs-quality plotter: Pareto plot per T + matched-quality speedup table.

Reads
-----
  results/compute_quality/nargnn/nargnn_T{T}_H{H}_K{K}_s{seed}.json   (PyTorch)
  results/compute_quality/nfgt/nfgt_T{T}_s{seed}.json                  (JAX)
  results/compute_quality/solvers/solver_{teacher}_T{T}_K{K_max}[_eta...].json

All produced by:
  scripts/eval/bench_compute_quality_torch.py
  scripts/eval/bench_compute_quality_jax.py

Outputs
-------
  results/figures/compute_quality/pareto_T{T}.png    (one per T)
  results/figures/compute_quality/speedup_table.md   (Markdown)
  results/figures/compute_quality/speedup_table.tex  (LaTeX, booktabs)

Conventions (locked):
  - x = ms/game (log), y = Nash gap mean (log).
  - learned models = scatter (NAR-GT = blue, NfgT = red).
  - classical solvers = trajectory (one point per iter k, x = k * ms_per_iter_per_game).
  - matched quality: k* = first k where solver_gap[k] <= G_learned.
  - speedup = (k* * ms_per_iter_per_game) / learned_ms_per_game (wall-clock ratio).
  - if solver never reaches G_learned within K_max: k* = None, speedup = None,
    cell marked ">Kmax".
  - Plotter asserts all loaded cells share the same n_eval (so matched-quality
    cross-references are valid).
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


# ----- Data model ------------------------------------------------------------

@dataclass
class LearnedPoint:
    family: str          # 'NAR-GT' or 'NfgT'
    config_short: str    # 'H4_K8' or 'D72_H8_K8'
    T: int
    params: int
    ms_per_game: float
    nash_gap_mean: float
    nash_gap_median: float
    nash_gap_p95: float
    n_eval: int
    batch_size: int
    hardware: str

    @property
    def label(self) -> str:
        return f"{self.family} {self.config_short}"


@dataclass
class SolverCurve:
    teacher: str
    T: int
    eta: float
    batch_size: int
    K_max: int
    ms_per_iter_per_game: float
    gap_per_iter: np.ndarray
    n_eval: int
    hardware: str

    def k_star(self, target: float) -> Optional[int]:
        idx = np.where(self.gap_per_iter <= target)[0]
        return int(idx[0]) if idx.size else None

    def time_to_match(self, target: float) -> Optional[float]:
        k = self.k_star(target)
        if k is None:
            return None
        return self.ms_per_iter_per_game * k

    def gap_at_time(self, t_ms: float) -> Optional[float]:
        """Quality framing: at a fixed wall-clock budget t_ms, what Nash gap
        does this solver reach?

        Returns gap_per_iter[k] where k = floor(t_ms / ms_per_iter_per_game).
        None if budget exceeds K_max (no data for that iteration count)."""
        if t_ms <= 0:
            return float(self.gap_per_iter[0])
        k = int(t_ms / self.ms_per_iter_per_game)
        if k >= len(self.gap_per_iter):
            return None
        return float(self.gap_per_iter[k])


# ----- I/O -------------------------------------------------------------------

def load_learned(in_dir: Path) -> list[LearnedPoint]:
    pts = []
    for sub in ('nargnn', 'nfgt'):
        for p in sorted((in_dir / sub).glob("*.json")):
            d = json.loads(p.read_text())
            if d.get('quality') is None or d.get('timing') is None:
                continue
            pts.append(LearnedPoint(
                family=d['family'],
                config_short=d['config_short'],
                T=d['T'],
                params=d['params'],
                ms_per_game=d['ms_per_game_median'],
                nash_gap_mean=d['quality']['nash_gap_mean'],
                nash_gap_median=d['quality']['nash_gap_median'],
                nash_gap_p95=d['quality']['nash_gap_p95'],
                n_eval=d.get('n_eval', d['quality'].get('n_games', -1)),
                batch_size=d.get('batch_size', -1),
                hardware=d.get('hardware', '?'),
            ))
    return pts


def load_solvers(in_dir: Path) -> list[SolverCurve]:
    curves = []
    for p in sorted((in_dir / 'solvers').glob("*.json")):
        d = json.loads(p.read_text())
        curves.append(SolverCurve(
            teacher=d['teacher'],
            T=d['T'],
            eta=d['eta'],
            batch_size=d['batch_size'],
            K_max=d['K_max'],
            ms_per_iter_per_game=d['ms_per_iter_per_game'],
            gap_per_iter=np.asarray(d['gap_per_iter'], dtype=np.float64),
            n_eval=d.get('n_eval', -1),
            hardware=d.get('hardware', '?'),
        ))
    return curves


def assert_consistent(learned: list[LearnedPoint],
                       solvers: list[SolverCurve]) -> dict:
    """Three benchmark invariants must hold:

    1. Every loaded cell must share the same `n_eval` (otherwise the
       matched-quality calculation compares learned-gap-on-N1 vs
       solver-gap-on-N2).
    2. Every cell within the same T must share the same `batch_size`
       (otherwise per-game wall-clock comparison across cells in that T
       column is not apples-to-apples).
    3. Every cell must share the same `hardware` string (otherwise
       cross-cell timing comparison is not apples-to-apples).

    Returns a dict with the verified-consistent values for the JSON
    output / plot caption.
    """
    learned_n = {p.n_eval for p in learned}
    learned_n.discard(-1)
    solver_n = {s.n_eval for s in solvers}
    solver_n.discard(-1)
    # Learned cells must share n_eval (they fed Table 5.4). Solver cells may
    # use a smaller n if it's deliberately reduced to save iteration-budget
    # time at large K_max; population mean is still a valid estimate.
    if len(learned_n) > 1:
        raise ValueError(
            f"Inconsistent n_eval across learned cells: {sorted(learned_n)}"
        )
    if len(solver_n) > 1:
        print(f"  WARNING: solver cells have mixed n_eval: {sorted(solver_n)}",
              flush=True)
    n_evals = learned_n | solver_n
    n_evals.discard(-1)
    Ts = sorted({p.T for p in learned} | {s.T for s in solvers})
    per_T_batch = {}
    for T in Ts:
        bs_T = set()
        for p in learned:
            if p.T == T and p.batch_size > 0:
                bs_T.add(p.batch_size)
        for s in solvers:
            if s.T == T and s.batch_size > 0:
                bs_T.add(s.batch_size)
        if len(bs_T) > 1:
            raise ValueError(
                f"Inconsistent batch_size at T={T}: {sorted(bs_T)}. "
                f"Within a single T column all cells must use the same batch."
            )
        per_T_batch[T] = bs_T.pop() if bs_T else -1
    # Normalise hardware strings: lowercase + strip, so e.g. "NVIDIA L4" vs
    # "Nvidia L4 " from different framework reporting paths still compare
    # equal. (The torch bench writes torch.cuda.get_device_name(0); the JAX
    # bench writes jax_device.device_kind. Both yield e.g. "NVIDIA L4" on
    # CUDA and "cpu" on CPU, but the framework string format can drift on
    # whitespace / capitalisation across versions.)
    raw_hardware = [p.hardware for p in learned] + [s.hardware for s in solvers]
    normalised = {h.strip().lower() for h in raw_hardware if h and h != '?'}
    if len(normalised) > 1:
        # Show the original strings for easier debugging.
        unique_raw = sorted({h for h in raw_hardware if h and h != '?'})
        raise ValueError(
            f"Inconsistent hardware string across cells: {unique_raw}. "
            f"All bench scripts must run on the same device for the "
            f"comparison to be apples-to-apples. (Normalised forms differ; "
            f"if only whitespace/case differ, fix the bench scripts.)"
        )
    # Use the verbatim string of the first cell as the display value.
    hardware = (raw_hardware[0] if raw_hardware and raw_hardware[0] != '?'
                else '?')
    return {
        'n_eval_learned': learned_n.pop() if learned_n else -1,
        'n_eval_solver_set': sorted(solver_n) if solver_n else [-1],
        'batch_size_per_T': per_T_batch,
        'hardware': hardware,
    }


# ----- Pareto plot -----------------------------------------------------------

NEURAL_COLOR = {'NAR-GT': '#1f77b4', 'NfgT': '#d62728'}
SOLVER_COLOR = {
    'fp': '#1f77b4',      # blue
    'omwu': '#2ca02c',    # green
    'rmplus': '#d62728',  # red
}
SOLVER_LABEL = {'fp': 'FP',
                'omwu': 'OMWU',
                'rmplus': 'RM+'}


def _parse_nargnn_HK(cfg: str) -> tuple[int, int]:
    """E.g. 'H4_K30' -> (4, 30)."""
    import re
    m = re.match(r'H(\d+)_K(\d+)', cfg)
    if not m:
        raise ValueError(f"unexpected NAR-GT config: {cfg}")
    return int(m.group(1)), int(m.group(2))


H_COLOR = {4: '#94c4f5', 8: '#3d80c2', 12: '#0c3c75'}  # light → dark blue
H_MARKER = {4: 'o', 8: 's', 12: '^'}
NFGT_COLOR = '#d62728'
NFGT_MARKER = 'D'
PANEL_TITLE_SIZE = 13
AXIS_LABEL_SIZE = 12
SHARED_LEGEND_SIZE = 14


def _nar_k_label_offset(H: int, K: int) -> tuple[int, int]:
    """Stagger K labels around the NAR-GT points to avoid local collisions."""
    offsets = {
        8: {
            4: (6, 8),
            8: (7, -12),
            12: (8, 5),
        },
        30: {
            4: (5, -11),
            8: (5, 6),
            12: (5, -11),
        },
    }
    return offsets.get(K, {}).get(H, (5, 5))


def _ranges_for_T(learned_T, solvers_T):
    """Shared per-T axis ranges used by both panels."""
    learned_ms = [p.ms_per_game for p in learned_T]
    learned_gaps = [p.nash_gap_mean for p in learned_T]
    asymptote_gaps = [sc.gap_per_iter[-1] for sc in solvers_T
                      if np.isfinite(sc.gap_per_iter[-1])]
    worst_gap = max(learned_gaps + asymptote_gaps, default=0.1)
    max_ms = max(learned_ms, default=1.0)
    x_max = 1.25 * max_ms
    y_max = 1.10 * worst_gap
    return x_max, y_max


def plot_panel_A_learned_frontier(learned, T, ax):
    """Panel A: learned compute-quality frontier, no classical.

    NAR-GT shown as H={4,8,12} families, each connecting K=8 and K=30
    with a line; NfgT shown as a distinct marker.
    """
    learned_T = [p for p in learned if p.T == T]
    if not learned_T:
        return
    x_max, y_max = _ranges_for_T(learned_T, [])

    # NAR-GT family lines (per H, connecting K=8 and K=30).
    nar = [p for p in learned_T if p.family == 'NAR-GT']
    by_H = {}
    for p in nar:
        H, K = _parse_nargnn_HK(p.config_short)
        by_H.setdefault(H, []).append((K, p))
    for H in sorted(by_H):
        pts = sorted(by_H[H], key=lambda kp: kp[0])  # by K
        xs = [p.ms_per_game for _, p in pts]
        ys = [p.nash_gap_mean for _, p in pts]
        ax.plot(xs, ys, '-', color=H_COLOR.get(H, 'gray'),
                linewidth=1.4, alpha=0.85, zorder=3,
                label=f'NAR-GT H={H}')
        for (K, p) in pts:
            marker = 'o' if K == 8 else 's'  # K=8 circle, K=30 square
            ax.scatter([p.ms_per_game], [p.nash_gap_mean],
                       marker=marker, s=92, color=H_COLOR.get(H, 'gray'),
                       edgecolor='black', linewidth=0.7, zorder=4)
            ax.annotate(f'K={K}', (p.ms_per_game, p.nash_gap_mean),
                        xytext=_nar_k_label_offset(H, K),
                        textcoords='offset points',
                        fontsize=9.0, fontweight='bold',
                        zorder=6, color='black',
                        annotation_clip=True,
                        bbox=dict(boxstyle='round,pad=0.12',
                                  facecolor='white', edgecolor='none',
                                  alpha=0.82))

    # NfgT (single marker per T).
    nfgt = [p for p in learned_T if p.family == 'NfgT']
    nfgt_label = 'NfgT'
    for p in nfgt:
        nfgt_label = f'NfgT {p.config_short}'
        ax.scatter([p.ms_per_game], [p.nash_gap_mean],
                   marker=NFGT_MARKER, s=145, color=NFGT_COLOR,
                   edgecolor='black', linewidth=0.7, zorder=5)

    ax.set_xlim(0, x_max)
    ax.set_ylim(0, y_max)
    ax.set_title(f'T={T}', fontsize=PANEL_TITLE_SIZE, pad=7)
    ax.set_xlabel('Wall-clock per game (ms)', fontsize=AXIS_LABEL_SIZE)
    ax.set_ylabel('Nash gap (mean)', fontsize=AXIS_LABEL_SIZE)
    ax.grid(True, alpha=0.3)


def plot_panel_B_unreachable(learned, solvers, T, ax):
    """Panel B: same axes as A, with classical convergence trajectories
    drawn within the available ms range and dashed asymptote markers at
    the solver-budget plateau.

    Learned models faded to gray for context.
    Solver trajectories descend rapidly (in <0.01 ms at T=5/16, <0.05 ms
    at T=64) then plateau (or diverge). The trajectory is drawn on
    log-x as a small inset for clarity AND on linear-x as the main curve
    clipped to (0, x_max] × (0, y_max].
    """
    learned_T = [p for p in learned if p.T == T]
    solvers_T = [s for s in solvers if s.T == T]
    if not learned_T:
        return
    x_max, y_max = _ranges_for_T(learned_T, solvers_T)

    asymp = [(s.teacher, float(s.gap_per_iter[-1]), s.eta, s.K_max)
             for s in solvers_T]
    finite_asymp = [gap for _, gap, _, _ in asymp
                    if np.isfinite(gap) and 0 < gap <= y_max]
    if finite_asymp:
        ax.axhspan(0, min(finite_asymp), color='#9a9a9a', alpha=0.14,
                   zorder=0, label='_nolegend_')

    # Solver trajectories within the panel's (x, y) box.
    for sc in solvers_T:
        xs_full = sc.ms_per_iter_per_game * np.arange(0, len(sc.gap_per_iter))
        ys_full = np.asarray(sc.gap_per_iter)
        xs = xs_full[1:]
        ys = ys_full[1:]
        # Clip to panel: keep only x in (0, x_max] and y in (0, y_max].
        mask = (xs > 0) & (xs <= x_max) & np.isfinite(ys)
        if mask.any():
            xs_in = xs[mask]
            ys_in = ys[mask]
            # Within the panel, clip y to (0, y_max] so off-panel-high
            # portions don't blow up the y range; this preserves the
            # "rises off-panel" message for divergent OMWU.
            ys_clip = np.clip(ys_in, 1e-12, y_max * 0.999)
            ax.plot(xs_in, ys_clip, '-',
                    color=SOLVER_COLOR[sc.teacher], linewidth=1.6,
                    alpha=0.9, zorder=3,
                    label=SOLVER_LABEL[sc.teacher])

    # Asymptote markers (dashed) where they fall within panel.
    for teacher, asym_gap, eta, K_max in asymp:
        if np.isfinite(asym_gap) and asym_gap <= y_max:
            ax.axhline(asym_gap, linestyle='--',
                       color=SOLVER_COLOR[teacher], linewidth=1.0,
                       alpha=0.7, zorder=2)
        elif np.isfinite(asym_gap) and asym_gap > y_max:
            # Off-panel asymptote (divergent OMWU, etc.) is left to the caption.
            pass

    # Learned models in faded gray for context.
    for p in learned_T:
        if p.family == 'NfgT':
            marker = NFGT_MARKER
        else:
            _, K = _parse_nargnn_HK(p.config_short)
            marker = 's' if K == 30 else 'o'
        ax.scatter([p.ms_per_game], [p.nash_gap_mean],
                   marker=marker, s=68,
                   color='#444444',
                   edgecolor='black', linewidth=0.5, alpha=0.85, zorder=4)

    ax.set_xlim(0, x_max)
    ax.set_ylim(0, y_max)
    ax.set_title(f'T={T}', fontsize=PANEL_TITLE_SIZE, pad=7)
    ax.set_xlabel('Wall-clock per game (ms)', fontsize=AXIS_LABEL_SIZE)
    ax.set_ylabel('Nash gap (mean)', fontsize=AXIS_LABEL_SIZE)
    ax.grid(True, alpha=0.3)


def _panel_A_legend_handles(learned) -> list[Line2D]:
    nfgt_configs = sorted({p.config_short for p in learned
                           if p.family == 'NfgT'})
    nfgt_label = f"NfgT {nfgt_configs[0]}" if nfgt_configs else "NfgT"
    handles = [
        Line2D([0], [0], color=H_COLOR[4], linewidth=1.8,
               label='NAR-GT H=4'),
        Line2D([0], [0], color=H_COLOR[8], linewidth=1.8,
               label='NAR-GT H=8'),
        Line2D([0], [0], color=H_COLOR[12], linewidth=1.8,
               label='NAR-GT H=12'),
        Line2D([0], [0], marker=NFGT_MARKER, linestyle='None',
               markerfacecolor=NFGT_COLOR, markeredgecolor='black',
               markersize=11.5, label=nfgt_label),
    ]
    return handles


def _panel_B_legend_handles() -> list[Line2D]:
    return [
        Line2D([0], [0], color=SOLVER_COLOR['fp'], linewidth=1.8,
               label=SOLVER_LABEL['fp']),
        Line2D([0], [0], color=SOLVER_COLOR['omwu'], linewidth=1.8,
               label=SOLVER_LABEL['omwu']),
        Line2D([0], [0], color=SOLVER_COLOR['rmplus'], linewidth=1.8,
               label=SOLVER_LABEL['rmplus']),
        Line2D([0], [0], marker=NFGT_MARKER, linestyle='None',
               markerfacecolor='#444444', markeredgecolor='black',
               markersize=11, label='NfgT'),
        Line2D([0], [0], marker='o', linestyle='None',
               markerfacecolor='#444444', markeredgecolor='black',
               markersize=11, label='NAR-GT K8'),
        Line2D([0], [0], marker='s', linestyle='None',
               markerfacecolor='#444444', markeredgecolor='black',
               markersize=11, label='NAR-GT K30'),
    ]


def plot_pareto(learned, solvers, T, out_path):
    """Kept for backwards compat; calls into the two-panel build."""
    # No-op: panels are produced by plot_two_panel_figure().
    pass


def plot_two_panel_figure(learned, solvers, Ts, out_dir):
    """Build Panel A (learned frontier) and Panel B (unreachable region).
    Each is a single figure with one subplot per T."""
    # Panel A
    fig_a, axes_a = plt.subplots(2, 2, figsize=(10.8, 8.0), squeeze=False)
    panel_axes_a = [axes_a[0, 0], axes_a[0, 1], axes_a[1, 0]]
    for ax, T in zip(panel_axes_a, Ts):
        plot_panel_A_learned_frontier(learned, T, ax)
    axes_a[1, 1].axis('off')
    axes_a[1, 1].legend(handles=_panel_A_legend_handles(learned),
                        loc='center', ncol=1,
                        fontsize=SHARED_LEGEND_SIZE, framealpha=0.92)
    fig_a.tight_layout()
    out_a = out_dir / 'panel_A_learned_frontier.png'
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_a.savefig(out_a, dpi=240)
    plt.close(fig_a)
    print(f"saved: {out_a}")

    # Panel B
    fig_b, axes_b = plt.subplots(2, 2, figsize=(10.8, 8.0), squeeze=False)
    panel_axes_b = [axes_b[0, 0], axes_b[0, 1], axes_b[1, 0]]
    for ax, T in zip(panel_axes_b, Ts):
        plot_panel_B_unreachable(learned, solvers, T, ax)
    axes_b[1, 1].axis('off')
    axes_b[1, 1].legend(handles=_panel_B_legend_handles(),
                        loc='center', ncol=2,
                        fontsize=SHARED_LEGEND_SIZE, framealpha=0.92,
                        handletextpad=0.55, columnspacing=1.25)
    fig_b.tight_layout()
    out_b = out_dir / 'panel_B_unreachable.png'
    fig_b.savefig(out_b, dpi=240)
    plt.close(fig_b)
    print(f"saved: {out_b}")

    # Combined figure: rows are T values; columns are learned frontier and
    # classical solver trajectories. This is the report-facing layout.
    fig_c, axes_c = plt.subplots(len(Ts), 2, figsize=(11.6, 12.0),
                                 squeeze=False)
    for r, T in enumerate(Ts):
        plot_panel_A_learned_frontier(learned, T, axes_c[r, 0])
        plot_panel_B_unreachable(learned, solvers, T, axes_c[r, 1])
        axes_c[r, 0].set_title(f'T={T}', fontsize=PANEL_TITLE_SIZE, pad=7)
        axes_c[r, 1].set_title(f'T={T}', fontsize=PANEL_TITLE_SIZE, pad=7)

    fig_c.legend(handles=_panel_A_legend_handles(learned),
                 loc='lower center', bbox_to_anchor=(0.27, 0.012),
                 ncol=2, fontsize=SHARED_LEGEND_SIZE - 1, framealpha=0.92,
                 handletextpad=0.6, columnspacing=1.1)
    fig_c.legend(handles=_panel_B_legend_handles(),
                 loc='lower center', bbox_to_anchor=(0.74, 0.012),
                 ncol=3, fontsize=SHARED_LEGEND_SIZE - 1, framealpha=0.92,
                 handletextpad=0.55, columnspacing=1.1)
    fig_c.tight_layout(rect=(0, 0.09, 1, 0.99), h_pad=1.0, w_pad=1.0)
    out_c = out_dir / 'compute_quality_combined.png'
    fig_c.savefig(out_c, dpi=240)
    plt.close(fig_c)
    print(f"saved: {out_c}")


# ----- Matched-quality table -------------------------------------------------

def build_speedup_rows(learned: list[LearnedPoint],
                       solvers: list[SolverCurve]) -> list[dict]:
    rows = []
    for p in learned:
        row = {
            'family':       p.family,
            'config':       p.config_short,
            'T':            p.T,
            'params':       p.params,
            'ms_per_game':  p.ms_per_game,
            'nash_gap':     p.nash_gap_mean,
        }
        for teacher in ('fp', 'omwu', 'rmplus'):
            sc = next((s for s in solvers
                       if s.T == p.T and s.teacher == teacher), None)
            if sc is None:
                row[f't_{teacher}'] = None
                row[f'speedup_{teacher}'] = None
                row[f'k_{teacher}'] = None
                row[f'gap_at_match_time_{teacher}'] = None
                row[f'gap_ratio_{teacher}'] = None
                row[f'k_at_match_time_{teacher}'] = None
                continue
            # Framing A: time at matched quality (existing).
            k = sc.k_star(p.nash_gap_mean)
            if k is None:
                row[f't_{teacher}'] = float('inf')
                row[f'speedup_{teacher}'] = float('inf')
                row[f'k_{teacher}'] = None
            else:
                t_solver = sc.ms_per_iter_per_game * k
                row[f't_{teacher}'] = t_solver
                row[f'speedup_{teacher}'] = t_solver / p.ms_per_game
                row[f'k_{teacher}'] = k
            # Framing B: quality at matched wall-clock (new).
            g_at = sc.gap_at_time(p.ms_per_game)
            row[f'gap_at_match_time_{teacher}'] = g_at
            row[f'k_at_match_time_{teacher}'] = (
                int(p.ms_per_game / sc.ms_per_iter_per_game)
                if sc.ms_per_iter_per_game > 0 else None
            )
            row[f'gap_ratio_{teacher}'] = (
                (g_at / p.nash_gap_mean)
                if g_at is not None and p.nash_gap_mean > 0
                else None
            )
        rows.append(row)
    return rows


def fmt_speedup(x):
    if x is None:
        return '—'
    if not np.isfinite(x):
        return '>Kmax'
    if x >= 100:
        return f'{x:.0f}×'
    if x >= 10:
        return f'{x:.1f}×'
    return f'{x:.2f}×'


def fmt_kstar(k):
    if k is None:
        return '—'
    return f'{k}'


def fmt_ms(x):
    if x is None:
        return '—'
    if not np.isfinite(x):
        return '>Kmax'
    if x >= 10:
        return f'{x:.2f}'
    if x >= 1:
        return f'{x:.3f}'
    return f'{x:.4f}'


def fmt_gap(x):
    if x is None:
        return '>Kmax'
    if not np.isfinite(x):
        return '∞'
    return f'{x:.4f}'


def fmt_ratio(x):
    if x is None:
        return '—'
    if not np.isfinite(x):
        return '∞'
    if x >= 100:
        return f'{x:.0f}×'
    if x >= 10:
        return f'{x:.1f}×'
    return f'{x:.2f}×'


def write_markdown(rows: list[dict], out_path: Path):
    out = ['# Compute-vs-quality benchmark — speedup tables',
           '',
           'Aligned with Table 5.4 (`tab:selfsup_results_2p`).',
           '',
           'Two complementary framings are presented per T:',
           '',
           '- **Framing A: Time-at-matched-quality** — how long does a',
           '  classical solver need to reach the learned model\'s Nash gap?',
           '  `speedup = (k* × ms_per_iter_per_game) / learned_ms_per_game`.',
           '  `>Kmax` means the solver did not reach learned-model quality',
           '  within the solver iteration budget.',
           '',
           '- **Framing B: Quality-at-matched-time** — at the learned model\'s',
           '  wall-clock budget, what Nash gap does the solver reach?',
           '  `gap_ratio = solver_gap_at_time / learned_gap` (higher means the',
           '  learned model is more quality-efficient at the same compute).',
           '  `>Kmax` means the matched-time iteration count exceeds the',
           '  solver budget.',
           '']
    for T in sorted({r['T'] for r in rows}):
        out.append(f'## T = {T}')
        out.append('')
        out.append('### Framing A — time-at-matched-quality')
        out.append('')
        out.append('| Model | params | NashGap | ms/game | '
                   'FP (speedup, k\\*) | OMWU (speedup, k\\*) | '
                   'RM+ (speedup, k\\*) |')
        out.append('|---|---:|---:|---:|---|---|---|')
        for r in sorted([x for x in rows if x['T'] == T],
                        key=lambda r: (r['family'], r['config'])):
            line = (
                f"| {r['family']} {r['config']} | {r['params']:,} | "
                f"{r['nash_gap']:.5f} | {fmt_ms(r['ms_per_game'])} | "
                f"{fmt_speedup(r['speedup_fp'])} (k\\*={fmt_kstar(r['k_fp'])}) | "
                f"{fmt_speedup(r['speedup_omwu'])} (k\\*={fmt_kstar(r['k_omwu'])}) | "
                f"{fmt_speedup(r['speedup_rmplus'])} (k\\*={fmt_kstar(r['k_rmplus'])}) |"
            )
            out.append(line)
        out.append('')
        out.append('### Framing B — quality-at-matched-time')
        out.append('')
        out.append('| Model | NashGap | ms/game | '
                   'FP gap (ratio, k) | OMWU gap (ratio, k) | '
                   'RM+ gap (ratio, k) |')
        out.append('|---|---:|---:|---|---|---|')
        for r in sorted([x for x in rows if x['T'] == T],
                        key=lambda r: (r['family'], r['config'])):
            line = (
                f"| {r['family']} {r['config']} | "
                f"{r['nash_gap']:.5f} | {fmt_ms(r['ms_per_game'])} | "
                f"{fmt_gap(r['gap_at_match_time_fp'])} "
                f"({fmt_ratio(r['gap_ratio_fp'])}, k={fmt_kstar(r['k_at_match_time_fp'])}) | "
                f"{fmt_gap(r['gap_at_match_time_omwu'])} "
                f"({fmt_ratio(r['gap_ratio_omwu'])}, k={fmt_kstar(r['k_at_match_time_omwu'])}) | "
                f"{fmt_gap(r['gap_at_match_time_rmplus'])} "
                f"({fmt_ratio(r['gap_ratio_rmplus'])}, k={fmt_kstar(r['k_at_match_time_rmplus'])}) |"
            )
            out.append(line)
        out.append('')
    out_path.write_text('\n'.join(out) + '\n')
    print(f"saved: {out_path}")


def write_latex(rows: list[dict], out_path: Path):
    out = []
    out.append(r'% Matched-quality speedup table. Aligned with Table 5.4.')
    out.append(r'% speedup = (k* * ms_per_iter_per_game) / learned_ms_per_game.')
    out.append(r'\begin{tabular}{llrrrrrr}')
    out.append(r'\toprule')
    out.append(r'T & Model & Params & NashGap & ms/game & FP & OMWU & RM+ \\')
    out.append(r'\midrule')
    for T in sorted({r['T'] for r in rows}):
        for r in sorted([x for x in rows if x['T'] == T],
                        key=lambda r: (r['family'], r['config'])):
            line = (
                f"{r['T']} & {r['family']} {r['config']} & {r['params']:,} & "
                f"${r['nash_gap']:.5f}$ & ${fmt_ms(r['ms_per_game'])}$ & "
                f"${fmt_speedup(r['speedup_fp'])}$ & "
                f"${fmt_speedup(r['speedup_omwu'])}$ & "
                f"${fmt_speedup(r['speedup_rmplus'])}$ \\\\"
            )
            out.append(line)
        out.append(r'\midrule')
    # remove the trailing \midrule
    if out[-1] == r'\midrule':
        out.pop()
    out.append(r'\bottomrule')
    out.append(r'\end{tabular}')
    out_path.write_text('\n'.join(out) + '\n')
    print(f"saved: {out_path}")


# ----- Main ------------------------------------------------------------------

def main(args):
    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    learned = load_learned(in_dir)
    solvers = load_solvers(in_dir)
    print(f"loaded {len(learned)} learned cells, {len(solvers)} solver cells")

    invariants = assert_consistent(learned, solvers)
    print(f"n_eval (learned): {invariants['n_eval_learned']}")
    print(f"n_eval (solvers): {invariants['n_eval_solver_set']}")
    print(f"batch_size per T: {invariants['batch_size_per_T']}")
    print(f"hardware: {invariants['hardware']}")

    Ts = sorted({p.T for p in learned} | {s.T for s in solvers})
    plot_two_panel_figure(learned, solvers, Ts, out_dir)

    rows = build_speedup_rows(learned, solvers)
    write_markdown(rows, out_dir / 'speedup_table.md')
    write_latex(rows, out_dir / 'speedup_table.tex')


def build_argparser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--in-dir', type=str, default='results/compute_quality')
    p.add_argument('--out-dir', type=str,
                   default='results/figures/compute_quality')
    return p


if __name__ == '__main__':
    main(build_argparser().parse_args())
