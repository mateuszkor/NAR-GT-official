"""Illustrative plots of test-distribution game samples.

Produces:
  eis_samples.pdf                  three 5x5 distributions plus EIS sizes
  eis_samples_by_size.pdf          shifted/scaled games -> EIS representatives

Each figure shows two sample games per distribution as side-by-side $G_1$ and
$G_2$ heatmaps with a diverging colormap centred at zero.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import numpy as np

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from src.data.learning_compute import generate_learning_compute_game


def load_eis(eis_dir: Path, T: int, n_games_to_take: int = 2) -> np.ndarray:
    path = eis_dir / f"eis_T{T}_n10000_s0.npz"
    blob = np.load(path)
    return np.asarray(blob["payoffs"][:n_games_to_take])  # [n, 2, T, T]


def sample_gaussian_game(T: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(np.random.SeedSequence([seed, T]))
    return rng.normal(size=(2, T, T)).astype(np.float32)


def project_to_eis(raw: np.ndarray) -> np.ndarray:
    """Apply the 2-player EIS projection used by the training samplers."""
    T = raw.shape[-1]
    g1 = raw[0] - raw[0].mean(axis=0, keepdims=True)
    g2 = raw[1] - raw[1].mean(axis=1, keepdims=True)
    centered = np.stack([g1, g2], axis=0)
    norms = np.linalg.norm(centered.reshape(2, -1), axis=-1).clip(min=1e-12)
    return (T * centered / norms[:, None, None]).astype(np.float32)


def apply_extreme_equilibrium_invariant_transform(eis: np.ndarray, seed: int) -> np.ndarray:
    """Apply visible equilibrium-invariant shifts and positive rescalings."""
    T = eis.shape[-1]
    rng = np.random.default_rng(np.random.SeedSequence([seed, T]))
    p1_column_shift = np.linspace(-3.0, 3.0, T) + rng.normal(scale=0.35, size=T)
    p2_row_shift = np.linspace(3.0, -3.0, T) + rng.normal(scale=0.35, size=T)

    transformed = np.empty_like(eis)
    transformed[0] = 2.5 * eis[0] + p1_column_shift[None, :]
    transformed[1] = 0.55 * eis[1] + p2_row_shift[:, None]
    return transformed.astype(np.float32)


def sample_lc_games(game_type: str, dim: int, n: int, seed: int) -> np.ndarray:
    out = np.zeros((n, 2, dim, dim), dtype=np.float32)
    for i in range(n):
        rng = np.random.default_rng(np.random.SeedSequence([seed, 2, i]))
        A, B = generate_learning_compute_game(game_type=game_type, dim=dim, rng=rng)
        out[i, 0] = A
        out[i, 1] = B
    return out


def _ticks(T: int) -> list[int]:
    """Pick a small set of integer tick positions for an axis of length T."""
    if T <= 8:
        return list(range(T))
    if T <= 20:
        return list(range(0, T, 4)) + [T - 1]
    return [0, T // 4, T // 2, 3 * T // 4, T - 1]


def plot_grid(rows: list[tuple[str, np.ndarray]], out_path: Path, title: str | None) -> None:
    """rows is a list of (row_label, payoffs[n_games, 2, T, T]) tuples.

    Layout: one row per distribution, 4 columns (2 sample games x 2 players).
    """
    n_rows = len(rows)
    n_games = rows[0][1].shape[0]
    n_cols = n_games * 2

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(2.0 * n_cols, 2.4 * n_rows),
        squeeze=False,
    )

    for r, (label, payoffs) in enumerate(rows):
        T = payoffs.shape[-1]
        vmax = float(np.max(np.abs(payoffs)))
        vmin = -vmax
        tick_positions = _ticks(T)
        tick_labels = [str(t) for t in tick_positions]

        for g in range(n_games):
            for p in range(2):
                ax = axes[r, g * 2 + p]
                im = ax.imshow(
                    payoffs[g, p],
                    cmap="RdBu_r",
                    vmin=vmin,
                    vmax=vmax,
                    aspect="equal",
                )
                ax.set_xticks(tick_positions)
                ax.set_yticks(tick_positions)
                # only outermost subplots carry tick labels and axis labels,
                # to keep the grid uncluttered
                if g == 0 and p == 0:
                    ax.set_yticklabels(tick_labels, fontsize=7)
                    ax.set_ylabel("$a_1$ (P1 action)", fontsize=8)
                else:
                    ax.set_yticklabels([])
                if r == n_rows - 1:
                    ax.set_xticklabels(tick_labels, fontsize=7)
                    ax.set_xlabel("$a_2$ (P2 action)", fontsize=8)
                else:
                    ax.set_xticklabels([])
                ax.tick_params(length=2)
                if r == 0:
                    col_title = f"$G_{p + 1}$" if n_games == 1 else f"Game {g + 1}, $G_{p + 1}$"
                    ax.set_title(col_title, fontsize=9)

        # one shared colorbar per row, attached to ALL axes in the row so
        # every subplot is shrunk by the same amount and stays equal-sized
        axes[r, 0].annotate(
            label, xy=(-0.55, 0.5), xycoords="axes fraction",
            fontsize=10, ha="right", va="center",
        )
        cbar = fig.colorbar(im, ax=axes[r, :].tolist(), fraction=0.025, pad=0.02)
        cbar.ax.tick_params(labelsize=7)
        cbar.set_label("Payoff", fontsize=8)

    if title:
        fig.suptitle(title, fontsize=11)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_path}")


def plot_eis_by_size(eis_dir: Path, out_path: Path) -> None:
    """Show an extreme equilibrium-invariant transform and its EIS projection."""
    sizes = [5, 16, 64]
    rows: list[tuple[str, np.ndarray, np.ndarray]] = []
    for T in sizes:
        eis = load_eis(eis_dir, T, n_games_to_take=1)[0]
        shifted = apply_extreme_equilibrium_invariant_transform(eis, seed=42)
        rows.append((f"$T={T}$", shifted, project_to_eis(shifted)))

    n_rows = len(rows)
    fig = plt.figure(figsize=(8.4, 2.0 * n_rows))
    grid = fig.add_gridspec(
        n_rows,
        5,
        width_ratios=[1.0, 1.0, 0.32, 1.0, 1.0],
        wspace=0.16,
        hspace=0.32,
    )
    axes = np.empty((n_rows, 4), dtype=object)
    for r in range(n_rows):
        axes[r, 0] = fig.add_subplot(grid[r, 0])
        axes[r, 1] = fig.add_subplot(grid[r, 1])
        arrow_ax = fig.add_subplot(grid[r, 2])
        arrow_ax.axis("off")
        axes[r, 2] = fig.add_subplot(grid[r, 3])
        axes[r, 3] = fig.add_subplot(grid[r, 4])

    for r, (label, raw, eis) in enumerate(rows):
        T = raw.shape[-1]
        vmax = float(max(np.max(np.abs(raw)), np.max(np.abs(eis))))
        vmin = -vmax
        tick_positions = _ticks(T)
        tick_labels = [str(t) for t in tick_positions]
        panels = [raw[0], raw[1], eis[0], eis[1]]

        for c, panel in enumerate(panels):
            ax = axes[r, c]
            im = ax.imshow(
                panel,
                cmap="RdBu_r",
                vmin=vmin,
                vmax=vmax,
                aspect="equal",
            )
            ax.set_xticks(tick_positions)
            ax.set_yticks(tick_positions)
            if c == 0:
                ax.set_yticklabels(tick_labels, fontsize=7)
                ax.set_ylabel("$a_1$ (P1 action)", fontsize=8)
            else:
                ax.set_yticklabels([])
            if r == n_rows - 1:
                ax.set_xticklabels(tick_labels, fontsize=7)
                ax.set_xlabel("$a_2$ (P2 action)", fontsize=8)
            else:
                ax.set_xticklabels([])
            ax.tick_params(length=2)
            if r == 0:
                titles = ["$G_1$", "$G_2$", "EIS $G_1$", "EIS $G_2$"]
                ax.set_title(titles[c], fontsize=9)

        axes[r, 0].annotate(
            label,
            xy=(-0.45, 0.5),
            xycoords="axes fraction",
            fontsize=9,
            ha="right",
            va="center",
        )
        cbar = fig.colorbar(im, ax=axes[r, :].tolist(), fraction=0.045, pad=0.02)
        cbar.ax.tick_params(labelsize=7)
        cbar.set_label("Payoff", fontsize=8)

    fig.canvas.draw()
    for r in range(n_rows):
        left_box = axes[r, 1].get_position()
        right_box = axes[r, 2].get_position()
        y_mid = 0.5 * (left_box.y0 + left_box.y1)
        x_start = left_box.x1 + 0.012
        x_end = right_box.x0 - 0.012
        fig.add_artist(
            FancyArrowPatch(
                (x_start, y_mid),
                (x_end, y_mid),
                transform=fig.transFigure,
                arrowstyle="->",
                mutation_scale=13,
                lw=1.7,
                color="black",
            )
        )

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_path}")


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eis-dir", type=str, default="data/eis",
                   help="Directory containing eis_T{T}_n10000_s0.npz files.")
    p.add_argument("--out-dir", type=str, default="results/figures/eis_samples",
                   help="Directory where PDF files are written.")
    return p


def main(args: argparse.Namespace) -> None:
    eis_dir = Path(args.eis_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    eis_T5 = load_eis(eis_dir, 5, n_games_to_take=1)
    eis_T16 = load_eis(eis_dir, 16, n_games_to_take=1)
    eis_T64 = load_eis(eis_dir, 64, n_games_to_take=1)
    uniform_T5 = sample_lc_games("uniform", dim=5, n=1, seed=42)
    gaussian_T5 = sample_lc_games("gaussian", dim=5, n=1, seed=42)

    plot_grid(
        rows=[
            ("Uniform $5\\times 5$", uniform_T5),
            ("Gaussian $5\\times 5$", gaussian_T5),
            ("EIS $T=5$", eis_T5),
            ("EIS $T=16$", eis_T16),
            ("EIS $T=64$", eis_T64),
        ],
        out_path=out_dir / "eis_samples.pdf",
        title="Sample payoff matrices from each test distribution",
    )
    plot_eis_by_size(eis_dir, out_dir / "eis_samples_by_size.pdf")


if __name__ == "__main__":
    main(build_argparser().parse_args())
