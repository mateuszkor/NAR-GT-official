"""NARGNN internals on a single mixed-equilibrium EIS test game.

The game is selected to have a mixed Nash equilibrium, with both players
having support size >= 2.

Figure design:
  - Non-uniform step sampling biased to early steps (where attention changes
    fastest) instead of uniform {1, 5, 10, ..., 30}.
  - Single PCA panel with trajectory arrows across the K=30 recurrent steps,
    rather than 8 separate scatter panels.
  - Strategy trajectory sigma^(k) shown across ALL K=30 steps (per-action
    line plot). This is a NAR-specific advantage NfgT cannot show: the
    figure reveals WHEN the model commits to its prediction.
  - Merged player payoff column (A heatmap) without extra solution markers
    instead of two diverging payoff matrices stacked vertically.

Outputs:
  results/figures/nargnn_internals/nargnn_internals_candC_mixed.pdf
  results/figures/nargnn_internals/nargnn_internals_candC_mixed.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.models.gnn import NARGNN
from scripts.eval.eval_nargnn_on_eis import build_pyg_batch, nash_gap_torch

CHECKPOINT = REPO / "results/exp_ch1_diagnostics/nargnn_T5_D32_H4_K30_s42_nargnn_D32_H4_K30_T5_v62_50000_params.pt"
EIS = REPO / "data/eis/eis_T5_n10000_s0.npz"
OUT_PDF = REPO / "results/figures/nargnn_internals/nargnn_internals_candC_mixed.pdf"
OUT_PNG = REPO / "results/figures/nargnn_internals/nargnn_internals_candC_mixed.png"
NOTES = REPO / "results/figures/nargnn_internals/nargnn_internals_candC_mixed_notes.md"

T = 5
K = 30
HIDDEN = 32
HEADS = 4
DEVICE = torch.device("cpu")

# Non-uniform step sampling — biased to early steps where attention changes fastest.
# Includes k=1 (initial), early steps (2,3,5), mid steps (8,15), late steps (22,30).
SAMPLED_STEPS = [1, 2, 3, 5, 8, 15, 22, 30]


def load_model():
    model = NARGNN(input_node_dim=2, input_edge_dim=2,
                   hidden_dim=HIDDEN, heads=HEADS, dropout=0.0,
                   use_gru=True, use_reinject=True).to(DEVICE)
    state = torch.load(CHECKPOINT, map_location=DEVICE, weights_only=False)
    if isinstance(state, dict) and "params" in state:
        state = state["params"]
    model.load_state_dict(state)
    model.eval()
    return model


def forward_capture(model, payoffs_single):
    """Forward pass on a single game (shape [1, 2, T, T]), capturing per-step
    attention, hidden state, and decoder logits.

    Returns:
      attn_full: [K, 2T, T+1] — per-step attention each P1 receiver places on
                 its T P2-source neighbours plus 1 self-loop, head-averaged.
                 Layout: rows 0..T-1 are P1 actions (receivers); rows T..2T-1
                 are P2 actions.
      h_traj:    [K, 2T, D] — GRU hidden state per step per action node.
      logits_traj: [K, 2T] — per-step decoder logits.
      sigma_traj: [K, 2, T] — per-step softmaxed strategy for each player.
    """
    batch = build_pyg_batch(payoffs_single, DEVICE)
    x, ei, ea = batch.x, batch.edge_index, batch.edge_attr
    n_nodes = x.size(0)  # 2T for B=1

    h_0 = F.elu(model.encoder(x))
    h = h_0

    attn_per_step = []
    h_per_step = []
    logits_per_step = []

    for _ in range(K):
        h_msg, (ei2, alpha) = model.conv(h, ei, edge_attr=ea,
                                          return_attention_weights=True)
        # alpha: [E_aug, H] — softmax over each receiver's incoming edges.
        # GATv2Conv adds self-loops, so each node receives T+1 messages
        # (T from opposite player plus 1 self).
        tgt = ei2[1]
        # Sort by target to get a tidy per-receiver layout.
        sort_idx = tgt.argsort(stable=True)
        alpha_sorted = alpha[sort_idx]  # [E_aug, H]
        tgt_sorted = tgt[sort_idx]
        src_sorted = ei2[0][sort_idx]
        # Average across heads for visualization.
        alpha_mean = alpha_sorted.mean(dim=1)  # [E_aug]
        # Reshape into [n_nodes, T+1] assuming regular in-degree.
        # The src for each receiver block is in some order; we want the order
        # to be "opposing players' actions indexed by source idx", with the
        # self-loop somewhere. For visualization we'll separate cross-player
        # weight (T entries) from the self-loop (1 entry) based on src.
        attn_mat = torch.zeros(n_nodes, T + 1)  # [N, T+1], last col = self
        for n_recv in range(n_nodes):
            mask = tgt_sorted == n_recv
            srcs = src_sorted[mask]
            wts = alpha_mean[mask]
            # For a P1 receiver (idx < T): sources are P2 (T..2T-1) plus self (n_recv).
            # For a P2 receiver (idx >= T): sources are P1 (0..T-1) plus self.
            for s, w in zip(srcs.tolist(), wts.tolist()):
                if s == n_recv:
                    attn_mat[n_recv, T] = w  # self-loop column at the end
                else:
                    if n_recv < T:
                        # P1 receiver, P2 src in [T, 2T)
                        col = s - T
                    else:
                        # P2 receiver, P1 src in [0, T)
                        col = s
                    attn_mat[n_recv, col] = w

        attn_per_step.append(attn_mat.cpu().numpy())
        h_per_step.append(h.detach().cpu().numpy().copy())

        h_msg = F.elu(h_msg)
        gin = torch.cat([h_msg, h_0], dim=-1)
        h = model.gru(gin, h)

        step_logits = model.decoder(h).squeeze(-1).detach().cpu().numpy()
        logits_per_step.append(step_logits)

    attn_full = np.stack(attn_per_step, axis=0)        # [K, 2T, T+1]
    h_traj = np.stack(h_per_step, axis=0)              # [K, 2T, D]
    logits_traj = np.stack(logits_per_step, axis=0)    # [K, 2T]

    # Per-step strategies via player-wise softmax.
    sigma_traj = np.zeros((K, 2, T))
    for k in range(K):
        l = logits_traj[k]
        s1 = np.exp(l[:T] - l[:T].max())
        s1 = s1 / s1.sum()
        s2 = np.exp(l[T:] - l[T:].max())
        s2 = s2 / s2.sum()
        sigma_traj[k, 0] = s1
        sigma_traj[k, 1] = s2

    return attn_full, h_traj, logits_traj, sigma_traj


def select_game(model, all_payoffs):
    """Score all games; pick a mixed-NE example with low NE gap.

    Strategy:
      1. Batched forward pass over all games, compute predicted sigma + NE gap.
      2. Filter to games with NE gap < 0.02.
      3. Compute support size as count of actions with sigma_p[a] > 0.05.
      4. Keep only games where BOTH players have support size >= 2.
      5. Among those, pick the game with the LOWEST NE gap.
    """
    n_games = all_payoffs.shape[0]
    sigmas_p1 = np.zeros((n_games, T))
    sigmas_p2 = np.zeros((n_games, T))
    gaps = np.zeros(n_games)
    batch_size = 256
    with torch.no_grad():
        for start in range(0, n_games, batch_size):
            end = min(start + batch_size, n_games)
            chunk = all_payoffs[start:end]
            batch = build_pyg_batch(chunk, DEVICE)
            traj = model(batch, steps=K)
            logits = traj[..., -1].view(end - start, 2 * T)
            p1 = F.softmax(logits[:, :T], dim=-1)
            p2 = F.softmax(logits[:, T:], dim=-1)
            g = nash_gap_torch(p1, p2, chunk[:, 0], chunk[:, 1])
            sigmas_p1[start:end] = p1.cpu().numpy()
            sigmas_p2[start:end] = p2.cpu().numpy()
            gaps[start:end] = g.cpu().numpy()

    print(f"Median NE gap: {np.median(gaps):.5f}")
    print(f"Mean NE gap:   {np.mean(gaps):.5f}")

    # Support size = count of actions with prob > 0.05.
    support_threshold = 0.05
    support1 = (sigmas_p1 > support_threshold).sum(axis=1)
    support2 = (sigmas_p2 > support_threshold).sum(axis=1)

    gap_mask = gaps < 0.02
    mixed_mask = (support1 >= 2) & (support2 >= 2)
    candidates = np.where(gap_mask & mixed_mask)[0]
    print(f"Games with gap<0.02: {gap_mask.sum()}")
    print(f"Games with mixed NE (both supports >= 2): {mixed_mask.sum()}")
    print(f"Games meeting both criteria: {len(candidates)}")

    if len(candidates) == 0:
        # Relax NE-gap threshold but keep mixed-NE requirement.
        relaxed_gap_mask = gaps < np.median(gaps)
        candidates = np.where(relaxed_gap_mask & mixed_mask)[0]
        print(f"  Relaxed gap to median: {len(candidates)} candidates")

    # Pick the game with the LOWEST NE gap among the mixed-NE candidates.
    best = candidates[np.argmin(gaps[candidates])]
    print(f"Selected game idx: {best}")
    print(f"  gap = {gaps[best]:.6f}")
    print(f"  support_1 size = {support1[best]} (actions: "
          f"{np.where(sigmas_p1[best] > support_threshold)[0].tolist()})")
    print(f"  support_2 size = {support2[best]} (actions: "
          f"{np.where(sigmas_p2[best] > support_threshold)[0].tolist()})")
    print(f"  sigma_1 = {sigmas_p1[best]}")
    print(f"  sigma_2 = {sigmas_p2[best]}")
    return best, gaps[best], sigmas_p1[best], sigmas_p2[best]


def main():
    print("Loading model and data...")
    model = load_model()
    payoffs_np = np.load(EIS)["payoffs"]
    print(f"Loaded {payoffs_np.shape[0]} EIS games at T={T}")
    all_payoffs = torch.from_numpy(payoffs_np).to(device=DEVICE, dtype=torch.float32)

    print("Selecting game...")
    idx, gap, sigma1_final, sigma2_final = select_game(model, all_payoffs)

    single = all_payoffs[idx:idx + 1]   # [1, 2, T, T]
    A = single[0, 0].cpu().numpy()
    B = single[0, 1].cpu().numpy()
    print(f"A range: [{A.min():.3f}, {A.max():.3f}], B range: [{B.min():.3f}, {B.max():.3f}]")
    print(f"||A + B|| (should be ~0 for zero-sum): {np.abs(A + B).max():.4f}")

    print("Capturing forward pass internals...")
    attn_full, h_traj, logits_traj, sigma_traj = forward_capture(model, single)
    print(f"attn_full shape: {attn_full.shape}")
    print(f"h_traj shape:    {h_traj.shape}")
    print(f"sigma_traj shape: {sigma_traj.shape}")

    # PCA fit across all K*2T hidden states for consistent projection.
    h_flat = h_traj.reshape(K * 2 * T, -1)
    pca = PCA(n_components=2)
    h_2d = pca.fit_transform(h_flat).reshape(K, 2 * T, 2)
    print(f"PCA explained variance: {pca.explained_variance_ratio_}")

    build_figure(A, B, attn_full, h_2d, sigma_traj, sigma1_final, sigma2_final,
                 idx, gap)


def build_figure(A, B, attn_full, h_2d, sigma_traj, sigma1_final, sigma2_final,
                 game_idx, gap):
    """Build the NARGNN internals figure.

    Layout (single page, ~textwidth):

      Row block 1 (attention strip): 1 + 8 columns
        col 0 (spanning row 1+2): payoff heatmaps
        cols 1..8 row 1: P1 attention at sampled steps (T x T+1 heatmap)
        cols 1..8 row 2: P2 attention at sampled steps (T x T+1 heatmap)
        col 9 (spanning row 1+2): final predicted sigma bars

      Row block 2 (dynamics strip): 3 columns
        col 0: strategy trajectory sigma^(k) per action (line plot, K=30)
        col 1: PCA trajectory plot (single panel, K=30 with arrows)
        col 2: legend / summary
    """
    K_total = sigma_traj.shape[0]
    n_steps = len(SAMPLED_STEPS)

    # Cross-player attention only (drop self-loop column for clean rectangular layout).
    attn_p1 = attn_full[:, :T, :T]   # [K, T, T] each P1 action's weight over T P2 srcs
    attn_p2 = attn_full[:, T:, :T]   # [K, T, T] each P2 action's weight over T P1 srcs

    # Global attention scale (cross-player only).
    attn_vmax = max(attn_p1.max(), attn_p2.max())

    plt.rcParams.update({
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 7,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "legend.fontsize": 7,
    })

    fig = plt.figure(figsize=(14.5, 7.3))
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.0, 0.55], hspace=0.40, figure=fig)

    # ===========================================================================
    # TOP BLOCK: payoff + attention strip + final sigma
    # ===========================================================================
    # n_steps + 4 columns: payoff, spacer, n_steps attention, spacer, sigma.
    # Spacers add breathing room at the two boundaries (payoff<->attention and
    # attention<->sigma) WITHOUT widening the gaps between adjacent attention
    # blocks, which a uniform wspace would do.
    top = gridspec.GridSpecFromSubplotSpec(
        2, n_steps + 4,
        width_ratios=[1.0, 0.30] + [1.0] * n_steps + [0.35, 0.75],
        height_ratios=[1.0, 1.0],
        wspace=0.10, hspace=0.30,
        subplot_spec=outer[0])

    # Left: payoff A and B heatmaps (one per row).
    abs_max = max(abs(A.min()), abs(A.max()), abs(B.min()), abs(B.max()))

    ax_payA = fig.add_subplot(top[0, 0])
    im_payA = ax_payA.imshow(A, cmap="RdBu_r", vmin=-abs_max, vmax=abs_max,
                              aspect="equal")
    ax_payA.set_title("$G_1$ (P1 payoff)", pad=2)
    ax_payA.set_ylabel("P1 action $i$")
    ax_payA.set_xticks(range(T))
    ax_payA.set_yticks(range(T))
    ax_payA.tick_params(axis="x", labelbottom=False, bottom=False)

    ax_payB = fig.add_subplot(top[1, 0])
    im_payB = ax_payB.imshow(B, cmap="RdBu_r", vmin=-abs_max, vmax=abs_max,
                              aspect="equal")
    ax_payB.set_title("$G_2$ (P2 payoff)", pad=2)
    ax_payB.set_xlabel("P2 action $j$")
    ax_payB.set_ylabel("P1 action $i$")
    ax_payB.set_xticks(range(T))
    ax_payB.set_yticks(range(T))

    # Middle: attention heatmaps per sampled step (P1 top row, P2 bottom row).
    p1_axes = []
    p2_axes = []
    for col_i, k in enumerate(SAMPLED_STEPS):
        k_idx = k - 1  # 0-indexed
        # P1 row.
        ax = fig.add_subplot(top[0, col_i + 2])
        ax.imshow(attn_p1[k_idx], cmap="viridis", vmin=0, vmax=attn_vmax, aspect="equal")
        ax.set_xticks(range(T))
        ax.set_yticks(range(T))
        if col_i == 0:
            ax.set_ylabel("P1 action $i$", fontsize=6.5)
        else:
            ax.set_yticklabels([])
        ax.set_title(f"$k={k}$", pad=2)
        ax.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
        p1_axes.append(ax)

        # P2 row.
        ax = fig.add_subplot(top[1, col_i + 2])
        im_attn = ax.imshow(attn_p2[k_idx], cmap="viridis", vmin=0, vmax=attn_vmax,
                            aspect="equal")
        ax.set_xticks(range(T))
        ax.set_yticks(range(T))
        if col_i == 0:
            ax.set_ylabel("P2 action $j$", fontsize=6.5)
        else:
            ax.set_yticklabels([])
        ax.set_xlabel("action", fontsize=6.5)
        p2_axes.append(ax)

    ax_s1 = fig.add_subplot(top[0, n_steps + 3])
    ax_s2 = fig.add_subplot(top[1, n_steps + 3])
    bar_x = np.arange(T)
    ax_s1.bar(bar_x, sigma1_final, color="#1f3a93", edgecolor="black", linewidth=0.5)
    ax_s1.set_ylim(0, 1.0)
    ax_s1.set_title("$\\sigma_1^{(30)}$")
    ax_s1.set_xticks(bar_x)
    ax_s1.set_ylabel("prob.")
    ax_s1.spines["top"].set_visible(False)
    ax_s1.spines["right"].set_visible(False)
    ax_s2.bar(bar_x, sigma2_final, color="#c0392b", edgecolor="black", linewidth=0.5)
    ax_s2.set_ylim(0, 1.0)
    ax_s2.set_title("$\\sigma_2^{(30)}$")
    ax_s2.set_xticks(bar_x)
    ax_s2.set_ylabel("prob.")
    ax_s2.spines["top"].set_visible(False)
    ax_s2.spines["right"].set_visible(False)

    # Add a small horizontal colorbar above the P1 attention strip.
    # Use the first P1 axis position to anchor.
    p1_pos = p1_axes[0].get_position()
    last_p1_pos = p1_axes[-1].get_position()
    cax_top = fig.add_axes([p1_pos.x0, p1_pos.y1 + 0.030,
                            last_p1_pos.x1 - p1_pos.x0, 0.011])
    sm = plt.cm.ScalarMappable(cmap="viridis",
                               norm=plt.Normalize(vmin=0, vmax=attn_vmax))
    cb_attn = fig.colorbar(sm, cax=cax_top, orientation="horizontal")
    cb_attn.ax.tick_params(labelsize=5.5)
    cb_attn.set_label("", fontsize=6, labelpad=2)
    cb_attn.ax.xaxis.set_label_position("top")
    cb_attn.ax.xaxis.tick_top()

    # Strip-level title.
    mid_pos_x = 0.5 * (p1_pos.x0 + last_p1_pos.x1)
    fig.text(mid_pos_x, p1_pos.y1 + 0.075,
             "Per-step attention",
             ha="center", fontsize=9, fontweight="bold")

    # Payoff colorbar (compact, beneath payoff matrices, with breathing room
    # below the "P2 action j" x-axis label).
    payA_pos = ax_payA.get_position()
    payB_pos = ax_payB.get_position()
    cax_pay = fig.add_axes([payB_pos.x0, payB_pos.y0 - 0.055,
                            payB_pos.width, 0.008])
    sm_pay = plt.cm.ScalarMappable(cmap="RdBu_r",
                                    norm=plt.Normalize(vmin=-abs_max, vmax=abs_max))
    cb_pay = fig.colorbar(sm_pay, cax=cax_pay, orientation="horizontal")
    cb_pay.ax.tick_params(labelsize=5.5)

    # ===========================================================================
    # BOTTOM BLOCK: dynamics strip
    # ===========================================================================
    bot = gridspec.GridSpecFromSubplotSpec(
        1, 2, width_ratios=[1.0, 1.0],
        wspace=0.22, subplot_spec=outer[1])

    # --- Strategy trajectory sigma^(k) for all K=30 steps ---
    ax_traj = fig.add_subplot(bot[0, 0])
    cmap_p1 = plt.cm.Blues
    cmap_p2 = plt.cm.Reds
    ks = np.arange(1, K_total + 1)
    for i in range(T):
        ax_traj.plot(ks, sigma_traj[:, 0, i],
                     color=cmap_p1(0.4 + 0.55 * i / max(T - 1, 1)),
                     linewidth=1.8, label=f"P1 a={i}")
    for j in range(T):
        ax_traj.plot(ks, sigma_traj[:, 1, j],
                     color=cmap_p2(0.4 + 0.55 * j / max(T - 1, 1)),
                     linewidth=1.8, linestyle="--", label=f"P2 a={j}")
    # Vertical lines at sampled steps.
    for k in SAMPLED_STEPS:
        ax_traj.axvline(k, color="grey", alpha=0.18, linewidth=0.7, zorder=0)
    ax_traj.set_xlabel("recurrent step $k$")
    ax_traj.set_ylabel("predicted action prob.")
    ax_traj.set_title("Per-step strategy trajectory $\\sigma^{(k)}$")
    ax_traj.set_xlim(1, K_total)
    ax_traj.set_ylim(-0.02, 1.02)
    ax_traj.grid(alpha=0.25)
    ax_traj.spines["top"].set_visible(False)
    ax_traj.spines["right"].set_visible(False)
    # Legend for this plot only: solid P1 line, dashed P2 line.
    traj_handles = [
        plt.Line2D([0], [0], color=cmap_p1(0.7), linewidth=2, label="P1 actions"),
        plt.Line2D([0], [0], color=cmap_p2(0.7), linewidth=2, linestyle="--",
                   label="P2 actions"),
    ]
    ax_traj.legend(handles=traj_handles, loc="upper center",
                   bbox_to_anchor=(0.5, -0.16), ncol=2,
                   frameon=False, fontsize=7)

    # --- PCA trajectory (single panel with arrows) ---
    ax_pca = fig.add_subplot(bot[0, 1])
    in_supp1_list = np.where(sigma1_final > 0.05)[0].tolist()
    in_supp2_list = np.where(sigma2_final > 0.05)[0].tolist()
    in_supp1 = set(in_supp1_list)
    in_supp2 = set(in_supp2_list)
    # Stagger label vertical offsets within each player so labels for
    # in-support actions whose PCA endpoints land near each other do not
    # overlap. First in-support gets +y, second -y, etc.
    label_dy = {}
    for rank, a in enumerate(in_supp1_list):
        label_dy[("P1", a)] = 7 if rank % 2 == 0 else -11
    for rank, a in enumerate(in_supp2_list):
        label_dy[("P2", a)] = 7 if rank % 2 == 0 else -11
    # Plot trajectory per node (action).
    for n in range(2 * T):
        traj = h_2d[:, n, :]  # [K, 2]
        is_p1 = n < T
        action_idx = n if is_p1 else n - T
        cmap = cmap_p1 if is_p1 else cmap_p2
        color = cmap(0.45 + 0.5 * action_idx / max(T - 1, 1))
        marker = "o" if is_p1 else "^"
        # Polyline.
        ax_pca.plot(traj[:, 0], traj[:, 1], color=color, alpha=0.55, linewidth=1.2,
                    zorder=2)
        # Initial point (small).
        ax_pca.scatter(traj[0, 0], traj[0, 1], color=color, marker=marker,
                       s=30, edgecolor="black", linewidth=0.5, alpha=0.7, zorder=3)
        # Final point (large).
        ax_pca.scatter(traj[-1, 0], traj[-1, 1], color=color, marker=marker,
                       s=120, edgecolor="black", linewidth=0.8, zorder=4)
        # Arrow showing direction near step 25 -> 30.
        arrow = FancyArrowPatch(
            (traj[K_total - 6, 0], traj[K_total - 6, 1]),
            (traj[K_total - 2, 0], traj[K_total - 2, 1]),
            arrowstyle="->", mutation_scale=10, color=color, alpha=0.85, zorder=5)
        ax_pca.add_patch(arrow)
        # Label only in-support (equilibrium-active) nodes to keep the cluster
        # of ignored actions visually clean.
        in_support = action_idx in (in_supp1 if is_p1 else in_supp2)
        if in_support:
            label = f"P{1 if is_p1 else 2}-{action_idx}"
            dy = label_dy[("P1" if is_p1 else "P2", action_idx)]
            ax_pca.annotate(label, (traj[-1, 0], traj[-1, 1]),
                            xytext=(7, dy), textcoords="offset points",
                            fontsize=7, color=color, fontweight="bold")
    var_total = pca_total = None
    ax_pca.set_xlabel("PC1")
    ax_pca.set_ylabel("PC2")
    ax_pca.set_title("GRU hidden-state trajectory in PCA space")
    ax_pca.grid(alpha=0.25)
    ax_pca.spines["top"].set_visible(False)
    ax_pca.spines["right"].set_visible(False)
    pca_handles = [
        plt.Line2D([0], [0], color=cmap_p1(0.7), marker="o", linewidth=0,
                   markersize=7, markeredgecolor="black", markeredgewidth=0.5,
                   label="P1 node"),
        plt.Line2D([0], [0], color=cmap_p2(0.7), marker="^", linewidth=0,
                   markersize=7, markeredgecolor="black", markeredgewidth=0.5,
                   label="P2 node"),
    ]
    ax_pca.legend(handles=pca_handles, loc="upper center",
                  bbox_to_anchor=(0.5, -0.12), ncol=2,
                  frameon=False, fontsize=7)

    print(f"\nFor caption: game index = {game_idx}, NE gap = {gap:.4f}")

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_PNG, bbox_inches="tight", dpi=180)
    print(f"Saved: {OUT_PDF}")
    print(f"Saved: {OUT_PNG}")


if __name__ == "__main__":
    main()
