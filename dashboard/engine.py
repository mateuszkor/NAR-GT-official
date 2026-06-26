"""Inference engine for the NAR-GT live dashboard.

Lifts the per-step internals capture from
``scripts/plots/nargnn_internals_candC.py`` into a reusable function so the Dash
app can stream the recurrent computation of a self-supervised NAR-GT (H4, K30)
on an arbitrary game. A single forward pass is milliseconds on CPU, so the app
re-runs this on every input change rather than caching trajectories.

The model is the self-supervised H4 K30 checkpoint used for Figures 5.3/5.4 of
the dissertation.
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from src.models.gnn import NARGNN  # noqa: E402
from scripts.eval.eval_nargnn_on_eis import build_pyg_batch, nash_gap_torch  # noqa: E402

# The H4 K30 self-supervised checkpoint ships with the app under dashboard/model.
CHECKPOINT = Path(__file__).resolve().parent / "model" / "nargnn_h4_k30_s42.pt"
# Bundled small EIS pools (ship with the app); fall back to a full repo cache if
# one happens to be present alongside.
DATA_DIRS = [Path(__file__).resolve().parent / "data", REPO / "data/eis"]
PRESET_FILE = Path(__file__).resolve().parent / "data" / "preset_games.npz"
HIDDEN = 32
HEADS = 4
K = 30
DEVICE = torch.device("cpu")


@lru_cache(maxsize=1)
def load_model() -> NARGNN:
    """Load and cache the frozen H4 K30 self-supervised NAR-GT."""
    model = NARGNN(input_node_dim=2, input_edge_dim=2,
                   hidden_dim=HIDDEN, heads=HEADS, dropout=0.0,
                   use_gru=True, use_reinject=True).to(DEVICE)
    state = torch.load(CHECKPOINT, map_location=DEVICE, weights_only=False)
    if isinstance(state, dict) and "params" in state:
        state = state["params"]
    model.load_state_dict(state)
    model.eval()
    return model


def _find_eis(T: int) -> Path | None:
    """First seed-0 EIS pool for size T, any game count, across the data dirs."""
    for d in DATA_DIRS:
        if not d.exists():
            continue
        matches = sorted(d.glob(f"eis_T{T}_n*_s0.npz"))
        if matches:
            return matches[0]
    return None


@lru_cache(maxsize=8)
def load_eis(T: int) -> np.ndarray:
    """Load (and cache) the seed-0 EIS pool at size T. Shape [n, 2, T, T]."""
    path = _find_eis(T)
    if path is None:
        raise FileNotFoundError(
            f"No EIS pool for T={T} in {[str(d) for d in DATA_DIRS]}. Generate one "
            f"with scripts/data/generate_eis_testsets.py (via venv-nfgt)."
        )
    return np.load(path)["payoffs"]


@lru_cache(maxsize=1)
def preset_games() -> dict:
    """Inlined preset payoff tensors (the three report games), each [2, T, T]."""
    return {k: v for k, v in np.load(PRESET_FILE).items()}


def available_eis_sizes() -> list[int]:
    """Sizes T for which an EIS pool exists in any data dir."""
    sizes = set()
    for d in DATA_DIRS:
        if not d.exists():
            continue
        for p in d.glob("eis_T*_n*_s0.npz"):
            try:
                sizes.add(int(p.stem.split("_")[1][1:]))  # strip leading 'T'
            except (IndexError, ValueError):
                continue
    return sorted(s for s in sizes if s > 0)


@torch.no_grad()
def solve(payoffs: np.ndarray) -> dict:
    """Run the K=30 recurrent computation on one game and capture all internals.

    Args:
        payoffs: [2, T, T] array. payoffs[0] = G1 (P1 payoff), payoffs[1] = G2.

    Returns a dict with:
        T            : int, action-set size
        A, B         : [T, T] payoff matrices
        attn         : [K, 2T, T+1] head-averaged GATv2 attention. Rows 0..T-1
                       are P1 receivers, rows T..2T-1 are P2 receivers. Columns
                       0..T-1 are the opponent's actions, column T is the
                       self-loop.
        sigma        : [K, 2, T] per-step strategy (player-wise softmax).
        gap          : [K] per-step Nash gap of sigma at each recurrent step.
        pca          : [K, 2T, 2] GRU hidden states projected to 2D (PCA fit on
                       the full trajectory for a stable projection).
        pca_var      : [2] explained-variance ratio of the two components.
        sigma_final  : [2, T] strategy at the final step (convenience alias).
        gap_final    : float, Nash gap at the final step.
    """
    payoffs = np.asarray(payoffs, dtype=np.float32)
    assert payoffs.ndim == 3 and payoffs.shape[0] == 2, "expected [2, T, T]"
    T = payoffs.shape[1]

    model = load_model()
    single = torch.from_numpy(payoffs).unsqueeze(0).to(DEVICE)  # [1, 2, T, T]
    batch = build_pyg_batch(single, DEVICE)
    x, ei, ea = batch.x, batch.edge_index, batch.edge_attr
    n_nodes = x.size(0)  # 2T

    h_0 = F.elu(model.encoder(x))
    h = h_0

    attn_per_step, h_per_step, logits_per_step = [], [], []
    for _ in range(K):
        h_msg, (ei2, alpha) = model.conv(
            h, ei, edge_attr=ea, return_attention_weights=True)
        tgt = ei2[1]
        sort_idx = tgt.argsort(stable=True)
        alpha_mean = alpha[sort_idx].mean(dim=1)
        tgt_sorted = tgt[sort_idx]
        src_sorted = ei2[0][sort_idx]
        attn_mat = torch.zeros(n_nodes, T + 1)
        for n_recv in range(n_nodes):
            mask = tgt_sorted == n_recv
            for s, w in zip(src_sorted[mask].tolist(), alpha_mean[mask].tolist()):
                if s == n_recv:
                    attn_mat[n_recv, T] = w  # self-loop -> last column
                else:
                    col = (s - T) if n_recv < T else s
                    attn_mat[n_recv, col] = w
        attn_per_step.append(attn_mat.cpu().numpy())
        h_per_step.append(h.detach().cpu().numpy().copy())

        h_msg = F.elu(h_msg)
        h = model.gru(torch.cat([h_msg, h_0], dim=-1), h)
        logits_per_step.append(model.decoder(h).squeeze(-1).detach().cpu().numpy())

    attn = np.stack(attn_per_step, axis=0)              # [K, 2T, T+1]
    h_traj = np.stack(h_per_step, axis=0)               # [K, 2T, D]
    logits_traj = np.stack(logits_per_step, axis=0)     # [K, 2T]

    # Per-step strategies via player-wise softmax.
    sigma = np.zeros((K, 2, T), dtype=np.float32)
    for k in range(K):
        l = logits_traj[k]
        s1 = np.exp(l[:T] - l[:T].max()); s1 /= s1.sum()
        s2 = np.exp(l[T:] - l[T:].max()); s2 /= s2.sum()
        sigma[k, 0], sigma[k, 1] = s1, s2

    # Per-step Nash gap.
    A_t = single[:, 0]  # [1, T, T]
    B_t = single[:, 1]
    gap = np.zeros(K, dtype=np.float32)
    for k in range(K):
        p1 = torch.from_numpy(sigma[k, 0]).unsqueeze(0)
        p2 = torch.from_numpy(sigma[k, 1]).unsqueeze(0)
        gap[k] = nash_gap_torch(p1, p2, A_t, B_t).item()

    # PCA fit on the full trajectory for a stable projection while scrubbing.
    pca = PCA(n_components=2)
    h_2d = pca.fit_transform(h_traj.reshape(K * n_nodes, -1)).reshape(K, n_nodes, 2)

    return {
        "T": T,
        "A": payoffs[0],
        "B": payoffs[1],
        "attn": attn,
        "sigma": sigma,
        "gap": gap,
        "pca": h_2d.astype(np.float32),
        "pca_var": pca.explained_variance_ratio_.astype(np.float32),
        "sigma_final": sigma[-1],
        "gap_final": float(gap[-1]),
    }
