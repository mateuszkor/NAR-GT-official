"""Reproduce Liu Figure 4 (NfgTransformer interpretability) on one EIS game.

Loads a trained checkpoint of NfgTransformer(K=8, A=0, D=16, H=1) and shows on
a single game from the frozen EIS test set:
  - Left:   payoff tensors G_1 and G_2
  - Middle: per-block action-to-play attention masks (top row)
  - Middle: per-block action embeddings, PCA-reduced to 2D (bottom row)
  - Right:  predicted Nash equilibrium strategy (per-player marginals)

Usage:
	    python scripts/plots/plot_nfgt_figure4.py \
	        --params results/exp_v50_eis_matched/nfgt_marris_eis_5x5_D16_K8_A0_s42_params.pkl \
	        --test-set data/eis/eis_T5_n10000_s0.npz \
	        --game-index 0 \
	        --out results/figures/nfgt/figure_nfgt_figure4.pdf
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import haiku as hk
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from nfg_transformer import equilibria, network
from scripts.plots.nfgt_instrumented import (
    InstrumentedNfgTransformer,
    attention_capture,
)


def make_instrumented_model(
    num_heads: int,
    num_action_channels: int,
    num_qkv_channels: int,
    num_blocks: int,
    num_self_attend_per_block: int,
):
    """Returns an `apply` function: params, key, payoffs, mask -> (strategies, per_block_embs).
    """

    def _forward(payoffs, masks):
        actions, per_block_embs = InstrumentedNfgTransformer(
            num_heads=num_heads,
            num_action_channels=num_action_channels,
            num_qkv_channels=num_qkv_channels,
            num_blocks=num_blocks,
            num_self_attend_per_block=num_self_attend_per_block,
            name="nfg_transformer",
        )(payoffs, masks)
        logits = network.NfgPerAction(name="NE")(actions)
        return logits, per_block_embs

    apply = hk.transform(_forward).apply
    return apply


def load_one_game(path: Path, game_index: int) -> tuple[np.ndarray, np.ndarray]:
    blob = np.load(path)
    payoffs = np.asarray(blob["payoffs"], dtype=np.float32)
    T = int(blob["T"])
    game = payoffs[game_index]  # [2, T, T]
    mask = np.ones((T, T), dtype=np.float32)
    return game, mask


def plot_figure4(
    payoffs: np.ndarray,
    masks: np.ndarray,
    per_block_embs,
    attention_masks,
    sigma_p1: np.ndarray,
    sigma_p2: np.ndarray,
    out_path: Path,
    title: str,
) -> None:
    T = payoffs.shape[-1]
    n_blocks = len(per_block_embs) - 1  # block 0 is initial state
    n_attn_per_block = len(attention_masks) // n_blocks if n_blocks > 0 else 0

    n_cols = 2 + n_blocks  # payoff col + n_block middle cols + sigma col
    fig = plt.figure(figsize=(1.7 * n_cols + 1.0, 5.5))
    gs = fig.add_gridspec(
        3,
        n_cols,
        width_ratios=[1.5] + [1.0] * n_blocks + [0.55],
        wspace=0.30,
        hspace=0.55,
        left=0.06,
        right=0.97,
        top=0.88,
        bottom=0.10,
    )

    # --- Left column: payoff heatmaps and a placeholder under them ---
    vmax = float(np.max(np.abs(payoffs)))
    vmin = -vmax

    ax_g1 = fig.add_subplot(gs[0, 0])
    ax_g1.imshow(payoffs[0], cmap="RdBu_r", vmin=vmin, vmax=vmax, aspect="equal")
    ax_g1.set_title("$G_1$", fontsize=9)
    ax_g1.set_xticks(range(T))
    ax_g1.set_yticks(range(T))
    ax_g1.tick_params(labelsize=7)
    ax_g1.set_xlabel("$a_2$", fontsize=8)
    ax_g1.set_ylabel("$a_1$", fontsize=8)

    ax_g2 = fig.add_subplot(gs[1, 0])
    ax_g2.imshow(payoffs[1], cmap="RdBu_r", vmin=vmin, vmax=vmax, aspect="equal")
    ax_g2.set_title("$G_2$", fontsize=9)
    ax_g2.set_xticks(range(T))
    ax_g2.set_yticks(range(T))
    ax_g2.tick_params(labelsize=7)
    ax_g2.set_xlabel("$a_2$", fontsize=8)
    ax_g2.set_ylabel("$a_1$", fontsize=8)

    # Third left-column slot becomes a label for the embeddings row
    ax_empty = fig.add_subplot(gs[2, 0])
    ax_empty.axis("off")
    ax_empty.text(0.5, 0.5, "Action embeddings\n(PCA across blocks)",
                  ha="center", va="center", fontsize=9, transform=ax_empty.transAxes)

    # --- Middle columns: attention masks (top row) + PCA embeddings (bottom row) ---
    # The upstream block uses jax.vmap internally so each "Attention" module call
    # produces multiple per-slice captures rather than one [H, q, k] matrix.
    # Per-block capture order with A=0:
    #   25 a2j SelfAttention slices  (vmap over 25 joint-actions for bimatrix T=5)
    #    5 a2p CrossAttention slices for player 1 (one per P1 action)
    #    5 a2p CrossAttention slices for player 2 (one per P2 action)
    # We reconstruct the player-1 action-to-plays attention as the (5, 5) matrix
    # of player 1's per-action attention over its 5 plays.
    captures_per_block = len(attention_masks) // max(n_blocks, 1) if n_blocks else 0
    n_a2j_per_block = T * T  # bimatrix: T*T joint actions
    a2p_p1_start = n_a2j_per_block
    a2p_p1_end = n_a2j_per_block + T
    a2p_p2_start = a2p_p1_end
    a2p_p2_end = a2p_p2_start + T

    def _stack_slices(slices):
        rows = []
        for s in slices:
            arr = np.asarray(s)
            if arr.ndim == 3:
                rows.append(arr.mean(axis=0).squeeze(0))
            elif arr.ndim == 2:
                rows.append(arr.squeeze(0))
            else:
                return None
        return np.vstack(rows)

    def build_a2p_attention(block_idx, player_idx):
        if captures_per_block == 0:
            return None
        block_caps = attention_masks[block_idx * captures_per_block:(block_idx + 1) * captures_per_block]
        if len(block_caps) < a2p_p2_end:
            return None
        if player_idx == 0:
            return _stack_slices(block_caps[a2p_p1_start:a2p_p1_end])
        return _stack_slices(block_caps[a2p_p2_start:a2p_p2_end])

    pca_arrays = []
    for k_emb in range(n_blocks + 1):
        embs_p1, embs_p2 = per_block_embs[k_emb]
        combined = np.vstack([np.asarray(embs_p1), np.asarray(embs_p2)])
        pca_arrays.append(combined)

    pca_all = np.vstack(pca_arrays)
    pca = PCA(n_components=2)
    pca.fit(pca_all if pca_all.std() > 1e-8 else pca_all + np.random.randn(*pca_all.shape) * 1e-6)
    projected = [pca.transform(arr) for arr in pca_arrays]

    pmin = np.array([p.min(axis=0) for p in projected]).min(axis=0)
    pmax = np.array([p.max(axis=0) for p in projected]).max(axis=0)
    margin = 0.1 * (pmax - pmin + 1e-6)

    for t in range(n_blocks):
        # Row 0: player-1 action-to-plays attention at block t
        ax_p1 = fig.add_subplot(gs[0, 1 + t])
        attn_p1 = build_a2p_attention(t, player_idx=0)
        if attn_p1 is not None:
            ax_p1.imshow(attn_p1, cmap="viridis", aspect="equal", vmin=0, vmax=1)
            ax_p1.set_title(f"block {t}", fontsize=9)
            ax_p1.set_xticks(range(T))
            ax_p1.set_yticks(range(T))
            ax_p1.tick_params(labelsize=6)
            if t == 0:
                ax_p1.set_ylabel("$a_1$ (P1)", fontsize=8)
        else:
            ax_p1.axis("off")

        # Row 1: player-2 action-to-plays attention at block t
        ax_p2 = fig.add_subplot(gs[1, 1 + t])
        attn_p2 = build_a2p_attention(t, player_idx=1)
        if attn_p2 is not None:
            ax_p2.imshow(attn_p2, cmap="viridis", aspect="equal", vmin=0, vmax=1)
            ax_p2.set_xticks(range(T))
            ax_p2.set_yticks(range(T))
            ax_p2.tick_params(labelsize=6)
            if t == 0:
                ax_p2.set_ylabel("$a_2$ (P2)", fontsize=8)
        else:
            ax_p2.axis("off")

        ax_pca = fig.add_subplot(gs[2, 1 + t])
        emb_block = projected[t + 1]
        p1_pts = emb_block[:T]
        p2_pts = emb_block[T:]
        action_colors = plt.cm.tab10(np.arange(T) % 10)
        ax_pca.scatter(p1_pts[:, 0], p1_pts[:, 1], c=action_colors, marker="o",
                       s=28, alpha=0.9, edgecolors="black", linewidths=0.4)
        ax_pca.scatter(p2_pts[:, 0], p2_pts[:, 1], c=action_colors, marker="^",
                       s=28, alpha=0.9, edgecolors="black", linewidths=0.4)
        ax_pca.set_xlim(pmin[0] - margin[0], pmax[0] + margin[0])
        ax_pca.set_ylim(pmin[1] - margin[1], pmax[1] + margin[1])
        ax_pca.tick_params(labelsize=6)
        ax_pca.set_xlabel("PC1", fontsize=8)
        if t == 0:
            ax_pca.set_ylabel("PC2", fontsize=8)

    # --- Right column: predicted NE strategies ---
    ax_ne1 = fig.add_subplot(gs[0, -1])
    ax_ne1.imshow(sigma_p1.reshape(-1, 1), cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax_ne1.set_title("$\\sigma_1$ (P1)", fontsize=9)
    ax_ne1.set_xticks([])
    ax_ne1.set_yticks(range(T))
    ax_ne1.tick_params(labelsize=7)
    for i, p in enumerate(sigma_p1):
        ax_ne1.text(0, i, f"{p:.2f}", ha="center", va="center", fontsize=7, color="black" if p < 0.5 else "white")

    ax_ne2 = fig.add_subplot(gs[1, -1])
    ax_ne2.imshow(sigma_p2.reshape(-1, 1), cmap="Reds", vmin=0, vmax=1, aspect="auto")
    ax_ne2.set_title("$\\sigma_2$ (P2)", fontsize=9)
    ax_ne2.set_xticks([])
    ax_ne2.set_yticks(range(T))
    ax_ne2.tick_params(labelsize=7)
    for i, p in enumerate(sigma_p2):
        ax_ne2.text(0, i, f"{p:.2f}", ha="center", va="center", fontsize=7, color="black" if p < 0.5 else "white")

    ax_blank = fig.add_subplot(gs[2, -1])
    ax_blank.axis("off")

    # Single horizontal legend below the PCA row, split into two sections
    # (action colours, player shapes) matching Liu 2024 Figure 4 style.
    from matplotlib.lines import Line2D
    action_colors = plt.cm.tab10(np.arange(T) % 10)
    action_handles = [
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor=action_colors[i], markeredgecolor="black",
               markersize=7, label=f"{i}")
        for i in range(T)
    ]
    player_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="lightgrey",
               markeredgecolor="black", markersize=7, label="P1"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="lightgrey",
               markeredgecolor="black", markersize=7, label="P2"),
    ]
    # Two legends centred together below the PCA grid. Action legend on the
    # left, player legend immediately to its right, both anchored around the
    # horizontal centre of the figure.
    fig.legend(handles=action_handles, title="action",
               loc="upper center", bbox_to_anchor=(0.42, 0.04),
               ncol=T, fontsize=7, title_fontsize=8,
               frameon=False, handletextpad=0.3, columnspacing=0.8)
    fig.legend(handles=player_handles, title="player",
               loc="upper center", bbox_to_anchor=(0.66, 0.04),
               ncol=2, fontsize=7, title_fontsize=8,
               frameon=False, handletextpad=0.3, columnspacing=0.8)

    fig.suptitle(title, fontsize=11)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_path}")


def nash_gap_np(p1, p2, A, B) -> float:
    u1 = float(p1 @ A @ p2)
    br1 = float(np.max(A @ p2))
    u2 = float(p1 @ B @ p2)
    br2 = float(np.max(p1 @ B))
    return max(0.0, max(br1 - u1, br2 - u2))


def main(args) -> None:
    params_path = Path(args.params)
    test_set_path = Path(args.test_set)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading params from {params_path}")
    with open(params_path, "rb") as f:
        blob = pickle.load(f)
    # train_nfg_transformer._save_params wraps as {"params": ..., "step": ...}.
    # Older checkpoints saved just the params dict.
    params = blob["params"] if isinstance(blob, dict) and "params" in blob else blob
    n_params = sum(int(np.prod(v.shape)) for v in jax.tree_util.tree_leaves(params))
    print(f"  {n_params:,} parameters")

    game, mask = load_one_game(test_set_path, args.game_index)
    print(f"Game shape: {game.shape}  payoff range [{game.min():.3f}, {game.max():.3f}]")

    apply = make_instrumented_model(
        num_heads=args.num_heads,
        num_action_channels=args.num_action_channels,
        num_qkv_channels=args.num_action_channels,
        num_blocks=args.num_blocks,
        num_self_attend_per_block=args.num_self_attend_per_block,
    )

    key = jax.random.PRNGKey(args.seed)
    with attention_capture() as captured_attentions:
        (logits, per_block_embs) = apply(params, key, jnp.asarray(game), jnp.asarray(mask))

    print(f"Captured {len(captured_attentions)} attention layers across {args.num_blocks} blocks.")
    print(f"Captured {len(per_block_embs)} per-block embedding snapshots (incl. initial).")

    sigma_p1 = np.asarray(jax.nn.softmax(logits[0]))
    sigma_p2 = np.asarray(jax.nn.softmax(logits[1]))
    A_p, B_p = game[0], game[1]
    gap = nash_gap_np(sigma_p1, sigma_p2, A_p, B_p)
    print(f"NE Gap on this game: {gap:.4e}")
    print(f"sigma_1: {sigma_p1.round(3)}")
    print(f"sigma_2: {sigma_p2.round(3)}")

    title = (
        f"NfgTransformer($K={args.num_blocks}, A={args.num_self_attend_per_block}, "
        f"D={args.num_action_channels}, H={args.num_heads}$) on EIS T={game.shape[-1]} "
        f"game {args.game_index}  |  NE Gap = {gap:.2e}"
    )

    plot_figure4(
        payoffs=game,
        masks=mask,
        per_block_embs=per_block_embs,
        attention_masks=captured_attentions,
        sigma_p1=sigma_p1,
        sigma_p2=sigma_p2,
        out_path=out_path,
        title=title,
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--params", type=str, required=True, help="Path to pickled Haiku params from train_nfg_transformer.py")
    p.add_argument("--test-set", type=str, required=True, help="Frozen EIS test set npz")
    p.add_argument("--game-index", type=int, default=0)
    p.add_argument("--out", type=str, default="results/figures/nfgt/figure_nfgt_figure4.pdf")
    p.add_argument("--num-heads", type=int, default=1)
    p.add_argument("--num-blocks", type=int, default=8)
    p.add_argument("--num-action-channels", type=int, default=16)
    p.add_argument("--num-self-attend-per-block", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
