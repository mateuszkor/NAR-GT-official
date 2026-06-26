"""3-player NARGNN variants for the architecture comparison.

Three graph representations of the same 3P EIS problem:

  cells     : Auxiliary cell-node bipartite graph (NARGNN reused unchanged
              from src/models/gnn.py — defined in the training script).
  triadic   : No cells. Custom 3-arity hyperedge-attentional layer that
              aggregates messages directly from (h_self, h_other1,
              h_other2, payoff) tuples over the T^2 incident hyperedges
              per action node.
  hyperconv : No cells. PyG's built-in HypergraphConv with attention,
              hyperedge features being a learned projection of the
              payoff triple.

All three follow the NARGNN scaffold (encoder + recurrent processor + GRU
with input re-injection + per-node decoder) so they are directly comparable
at fixed depth / width. The cells variant lives in the training script
because it needs PyG Batch plumbing.

This file defines only the no-cell variants. Both implement the unified
interface:
    forward(payoffs: [B, 3, T, T, T], num_steps: int)
        -> action_logits_traj: [B, 3T, num_steps]

so the training loop can dispatch by variant without further branching.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data, Batch
from torch_geometric.nn import HypergraphConv
from torch_geometric.utils import softmax as scatter_softmax
from torch_geometric.utils import to_dense_batch

from src.models.gnn import NARGNN


NUM_PLAYERS = 3


# ---------------------------------------------------------------------------
# Hypergraph index helpers (shared by triadic and hyperconv variants).
# ---------------------------------------------------------------------------
def per_game_hyperedge_index(T: int, device: torch.device) -> torch.Tensor:
    """Returns [3, T^3] with each column giving the three action-node ids
    (in the per-game ordering: P1=0..T-1, P2=T..2T-1, P3=2T..3T-1)
    that participate in joint action (i, j, k) = (col // T^2, (col // T) % T, col % T)."""
    ii = torch.arange(T, device=device).view(T, 1, 1).expand(T, T, T).reshape(-1)
    jj = torch.arange(T, device=device).view(1, T, 1).expand(T, T, T).reshape(-1)
    kk = torch.arange(T, device=device).view(1, 1, T).expand(T, T, T).reshape(-1)
    return torch.stack([ii, T + jj, 2 * T + kk], dim=0)  # [3, T^3]


def batched_hyperedge_index(B: int, T: int, device: torch.device
                            ) -> torch.Tensor:
    """Returns [3, B*T^3] hyperedge index offset by 3T per game.

    Layout: games packed end-to-end. Game b's action nodes occupy
    indices [b*3T, (b+1)*3T) in the flattened node tensor; game b's
    hyperedges occupy columns [b*T^3, (b+1)*T^3) of the index tensor.
    """
    per = per_game_hyperedge_index(T, device)  # [3, T^3]
    T3 = T * T * T
    offsets = (torch.arange(B, device=device) * (3 * T)).view(B, 1, 1)
    expanded = per.unsqueeze(0).expand(B, 3, T3) + offsets  # [B, 3, T^3]
    return expanded.permute(1, 0, 2).reshape(3, B * T3)


def batched_hyperedge_attr(payoffs: torch.Tensor) -> torch.Tensor:
    """payoffs: [B, 3, T, T, T] -> [B*T^3, 3] cell payoff triples.

    Cell c = i*T^2 + j*T + k stores [A[i,j,k], B[i,j,k], C[i,j,k]].
    """
    B, N_pl, T = payoffs.size(0), payoffs.size(1), payoffs.size(2)
    assert N_pl == NUM_PLAYERS
    # Move player axis last and flatten the joint-action axes.
    # payoffs[b, p, i, j, k] -> attr[b, i*T^2 + j*T + k, p]
    attr = payoffs.permute(0, 2, 3, 4, 1).reshape(B, T * T * T, NUM_PLAYERS)
    return attr.reshape(B * T * T * T, NUM_PLAYERS)


def action_node_features(B: int, T: int, device: torch.device) -> torch.Tensor:
    """Build [B*3T, 3] one-hot player-identity action node features."""
    per = torch.zeros(3 * T, NUM_PLAYERS, device=device)
    per[0:T, 0] = 1.0
    per[T:2 * T, 1] = 1.0
    per[2 * T:3 * T, 2] = 1.0
    return per.repeat(B, 1)  # [B*3T, 3]


# ---------------------------------------------------------------------------
# Option B: custom triadic message-passing layer.
# ---------------------------------------------------------------------------
class TriadicAttention(nn.Module):
    """Hyperedge-attentional message passing over 3-arity hyperedges.

    For each action node `a`, aggregates messages over all hyperedges
    `e` incident to `a`:

        m_a = sum_e softmax_e( att(h_a, h_o1, h_o2, payoff_e) )
              * v(h_o1, h_o2, payoff_e)

    where `(o1, o2)` are the other two action nodes in `e` (in their
    canonical role order — the layer is NOT symmetric in (o1, o2), it
    treats them by role).

    Edge-attribute-conditioned attention mirrors GATv2: the attention
    score and the value both have access to the payoff. The query
    (target node) appears only in the attention score, not the value,
    which mirrors the GAT-family convention.

    For B games each with T action nodes per player:
        h               : [B*3T, in_dim]
        hyperedge_index : [3, B*T^3] (row r gives action-node ids for role r)
        hyperedge_attr  : [B*T^3, edge_dim] payoff triples
    Returns:
        h_new           : [B*3T, heads * hidden]
    """

    def __init__(self, in_dim: int, hidden: int, heads: int,
                 edge_dim: int = NUM_PLAYERS):
        super().__init__()
        self.heads = heads
        self.hidden = hidden
        self.out_dim = hidden * heads
        # Value: from (h_o1, h_o2, payoff).
        self.v_lin = nn.Linear(2 * in_dim + edge_dim, self.out_dim)
        # Attention logit: from (h_target, h_o1, h_o2, payoff).
        self.att_lin = nn.Linear(3 * in_dim + edge_dim, heads)
        self.lrelu = nn.LeakyReLU(0.2)

    def forward(self, h: torch.Tensor, hyperedge_index: torch.Tensor,
                hyperedge_attr: torch.Tensor) -> torch.Tensor:
        N = h.size(0)
        E = hyperedge_index.size(1)
        H, D = self.heads, self.hidden

        # Gather participants once per hyperedge.
        h_p1 = h[hyperedge_index[0]]  # P1's actions for each hyperedge: [E, in_dim]
        h_p2 = h[hyperedge_index[1]]  # P2's actions
        h_p3 = h[hyperedge_index[2]]  # P3's actions

        out = h.new_zeros(N, self.out_dim)
        for r in range(NUM_PLAYERS):
            # Pick target and others based on which role we are aggregating into.
            if r == 0:
                h_target, h_o1, h_o2 = h_p1, h_p2, h_p3
            elif r == 1:
                h_target, h_o1, h_o2 = h_p2, h_p1, h_p3
            else:
                h_target, h_o1, h_o2 = h_p3, h_p1, h_p2
            # Value depends on others + payoff. Independent of target (GAT-style).
            v_in = torch.cat([h_o1, h_o2, hyperedge_attr], dim=-1)  # [E, 2*in + edge]
            v = self.v_lin(v_in).view(E, H, D)
            # Attention score depends on target + others + payoff.
            att_in = torch.cat([h_target, h_o1, h_o2, hyperedge_attr], dim=-1)
            att = self.lrelu(self.att_lin(att_in))  # [E, H]
            # Softmax per target node (each action competes only with hyperedges
            # that point to it via this role).
            target_idx = hyperedge_index[r]  # [E]
            alpha = scatter_softmax(att, target_idx, num_nodes=N, dim=0)  # [E, H]
            msg = (v * alpha.unsqueeze(-1)).view(E, self.out_dim)
            out.index_add_(0, target_idx, msg)
        return out


class NARGNN3P_Triadic(nn.Module):
    """NARGNN scaffold with the triadic-MP processor and no cell nodes.

    Mirrors `NARGNN` from src/models/gnn.py: encoder -> recurrent
    processor with input re-injection -> per-node decoder, returning a
    trajectory of per-step action logits.
    """

    def __init__(self, hidden_dim: int = 32, heads: int = 4,
                 edge_dim: int = NUM_PLAYERS, dropout: float = 0.0):
        super().__init__()
        self.embedding_size = hidden_dim * heads
        self.dropout_rate = dropout

        self.encoder = nn.Linear(NUM_PLAYERS, self.embedding_size)
        self.proc = TriadicAttention(self.embedding_size, hidden_dim, heads, edge_dim)
        self.gru = nn.GRUCell(self.embedding_size * 2, self.embedding_size)
        self.decoder = nn.Linear(self.embedding_size, 1)

    def forward(self, payoffs: torch.Tensor, num_steps: int) -> torch.Tensor:
        B, _, T, _, _ = payoffs.shape
        device = payoffs.device

        x = action_node_features(B, T, device)            # [B*3T, 3]
        hyperedge_index = batched_hyperedge_index(B, T, device)  # [3, B*T^3]
        hyperedge_attr = batched_hyperedge_attr(payoffs)         # [B*T^3, 3]

        h_0 = F.elu(self.encoder(x))                      # [B*3T, E]
        h = h_0

        all_step_logits = []
        for _ in range(num_steps):
            h_msg = self.proc(h, hyperedge_index, hyperedge_attr)  # [B*3T, E]
            h_msg = F.elu(h_msg)
            h_msg = F.dropout(h_msg, p=self.dropout_rate, training=self.training)
            h = self.gru(torch.cat([h_msg, h_0], dim=-1), h)
            step_logit = self.decoder(h).squeeze(-1)       # [B*3T]
            all_step_logits.append(step_logit)
        traj = torch.stack(all_step_logits, dim=-1)        # [B*3T, num_steps]
        return traj.view(B, 3 * T, num_steps)              # [B, 3T, num_steps]


# ---------------------------------------------------------------------------
# Option C: PyG HypergraphConv wrapped in the NARGNN scaffold.
# ---------------------------------------------------------------------------
def _to_incidence_index(hyperedge_index: torch.Tensor,
                        B: int, T: int) -> torch.Tensor:
    """Convert [3, B*T^3] role-keyed hyperedge index -> [2, 3*B*T^3] PyG
    bipartite incidence index (row 0 = node id, row 1 = hyperedge id).

    PyG's HypergraphConv expects the sparse incidence matrix laid out
    as a single edge_index where each (node, hyperedge) incidence is
    one column.
    """
    T3 = T * T * T
    E = B * T3
    hyperedge_ids = torch.arange(E, device=hyperedge_index.device)
    # 3 incidences per hyperedge, one per role.
    nodes = torch.cat([hyperedge_index[0], hyperedge_index[1], hyperedge_index[2]], dim=0)
    edges = hyperedge_ids.repeat(NUM_PLAYERS)
    return torch.stack([nodes, edges], dim=0)  # [2, 3*B*T^3]


class NARGNN3P_HyperConv(nn.Module):
    """NARGNN scaffold with PyG's HypergraphConv (use_attention=True).

    Hyperedge features are a learned projection of the payoff triple
    into the in-channels dim (HypergraphConv requires hyperedge_attr to
    live in the same space as node features when use_attention=True).
    """

    def __init__(self, hidden_dim: int = 32, heads: int = 4,
                 edge_dim: int = NUM_PLAYERS, dropout: float = 0.0):
        super().__init__()
        self.embedding_size = hidden_dim * heads
        self.dropout_rate = dropout

        self.encoder = nn.Linear(NUM_PLAYERS, self.embedding_size)
        # Project raw payoff triple into in-channels space for HypergraphConv.
        self.payoff_proj = nn.Linear(edge_dim, self.embedding_size)
        self.conv = HypergraphConv(
            in_channels=self.embedding_size,
            out_channels=hidden_dim,
            use_attention=True,
            heads=heads,
            concat=True,
            dropout=dropout,
        )
        self.gru = nn.GRUCell(self.embedding_size * 2, self.embedding_size)
        self.decoder = nn.Linear(self.embedding_size, 1)

    def forward(self, payoffs: torch.Tensor, num_steps: int) -> torch.Tensor:
        B, _, T, _, _ = payoffs.shape
        device = payoffs.device

        x = action_node_features(B, T, device)                       # [B*3T, 3]
        role_hyperedge_index = batched_hyperedge_index(B, T, device)  # [3, B*T^3]
        hyperedge_attr_raw = batched_hyperedge_attr(payoffs)          # [B*T^3, 3]
        incidence_index = _to_incidence_index(role_hyperedge_index, B, T)  # [2, 3*B*T^3]

        h_0 = F.elu(self.encoder(x))
        h = h_0
        # Project payoffs once, reused across all steps (payoffs are static).
        hyperedge_attr = self.payoff_proj(hyperedge_attr_raw)  # [B*T^3, embedding]

        all_step_logits = []
        for _ in range(num_steps):
            h_msg = self.conv(h, incidence_index, hyperedge_attr=hyperedge_attr)
            h_msg = F.elu(h_msg)
            h_msg = F.dropout(h_msg, p=self.dropout_rate, training=self.training)
            h = self.gru(torch.cat([h_msg, h_0], dim=-1), h)
            step_logit = self.decoder(h).squeeze(-1)
            all_step_logits.append(step_logit)
        traj = torch.stack(all_step_logits, dim=-1)  # [B*3T, num_steps]
        return traj.view(B, 3 * T, num_steps)


# ---------------------------------------------------------------------------
# Option A wrapper: cells + standard NARGNN, behind the unified interface.
# ---------------------------------------------------------------------------
NODE_FEAT_DIM_CELLS = NUM_PLAYERS + 1  # {P1, P2, P3, cell} role tags
EDGE_FEAT_DIM_CELLS = NUM_PLAYERS      # payoff triple per edge


def _per_game_cells_template(T: int, device: torch.device):
    """Per-game node features and edge_index for the cell-bipartite graph.

    Mirrors `_per_game_template` in scripts/train/train_nargnn_3p_eis.py.
    """
    T3 = T * T * T
    x_per = torch.zeros(3 * T + T3, NODE_FEAT_DIM_CELLS, device=device)
    x_per[0:T, 0] = 1.0
    x_per[T:2 * T, 1] = 1.0
    x_per[2 * T:3 * T, 2] = 1.0
    x_per[3 * T:, 3] = 1.0  # cell role bit

    ii = torch.arange(T, device=device).view(T, 1, 1).expand(T, T, T).reshape(-1)
    jj = torch.arange(T, device=device).view(1, T, 1).expand(T, T, T).reshape(-1)
    kk = torch.arange(T, device=device).view(1, 1, T).expand(T, T, T).reshape(-1)
    cell_nodes = torch.arange(T3, device=device) + 3 * T

    src_f = torch.cat([cell_nodes, cell_nodes, cell_nodes], dim=0)
    dst_f = torch.cat([ii, T + jj, 2 * T + kk], dim=0)
    edge_index_fwd = torch.stack([src_f, dst_f], dim=0)
    edge_index_bwd = torch.stack([dst_f, src_f], dim=0)
    edge_index_per = torch.cat([edge_index_fwd, edge_index_bwd], dim=1)

    idx_table = torch.stack([ii, jj, kk], dim=1)
    return x_per, edge_index_per, idx_table


def _build_cells_batch(payoffs: torch.Tensor, device: torch.device,
                       cache: dict | None = None) -> Batch:
    B, N_pl, T = payoffs.size(0), payoffs.size(1), payoffs.size(2)
    if cache is not None and cache.get('T') == T and cache.get('device') == device:
        x_per = cache['x_per']
        edge_index_per = cache['edge_index_per']
        idx_table = cache['idx_table']
    else:
        x_per, edge_index_per, idx_table = _per_game_cells_template(T, device)
        if cache is not None:
            cache.update(T=T, device=device, x_per=x_per,
                         edge_index_per=edge_index_per, idx_table=idx_table)

    ii, jj, kk = idx_table[:, 0], idx_table[:, 1], idx_table[:, 2]
    data_list = []
    for b in range(B):
        A, Bm, Cm = payoffs[b, 0], payoffs[b, 1], payoffs[b, 2]
        cell_payoffs = torch.stack([A[ii, jj, kk], Bm[ii, jj, kk], Cm[ii, jj, kk]], dim=1)
        edge_attr_fwd = torch.cat([cell_payoffs, cell_payoffs, cell_payoffs], dim=0)
        edge_attr_bwd = edge_attr_fwd.clone()
        edge_attr = torch.cat([edge_attr_fwd, edge_attr_bwd], dim=0)
        data_list.append(Data(x=x_per, edge_index=edge_index_per, edge_attr=edge_attr))
    return Batch.from_data_list(data_list)


class NARGNN3P_Cells(nn.Module):
    """Wraps the existing NARGNN on the cell-bipartite 3P graph.

    Same unified interface as the no-cell variants:
        forward(payoffs: [B, 3, T, T, T], num_steps) -> [B, 3T, num_steps]

    Internally builds the PyG Batch with 3T action nodes + T^3 cell nodes,
    runs NARGNN's encode/process/decode loop, then slices action-node
    logits and discards cell-node outputs.
    """

    def __init__(self, hidden_dim: int = 32, heads: int = 4,
                 dropout: float = 0.0):
        super().__init__()
        self.inner = NARGNN(
            input_node_dim=NODE_FEAT_DIM_CELLS,
            input_edge_dim=EDGE_FEAT_DIM_CELLS,
            hidden_dim=hidden_dim,
            heads=heads,
            dropout=dropout,
            use_gru=True,
            use_reinject=True,
        )
        self._template_cache: dict = {}

    def forward(self, payoffs: torch.Tensor, num_steps: int) -> torch.Tensor:
        B, _, T, _, _ = payoffs.shape
        batch = _build_cells_batch(payoffs, device=payoffs.device,
                                   cache=self._template_cache)
        logits_traj = self.inner(batch, steps=num_steps)        # [B*(3T+T^3), K]
        dense, _mask = to_dense_batch(logits_traj, batch.batch)  # [B, 3T+T^3, K]
        return dense[:, :3 * T, :]                               # [B, 3T, K]


# ---------------------------------------------------------------------------
# Factory.
# ---------------------------------------------------------------------------
VARIANT_REGISTRY = {
    'cells': NARGNN3P_Cells,
    'triadic': NARGNN3P_Triadic,
    'hyperconv': NARGNN3P_HyperConv,
}


def build_model(variant: str, hidden_dim: int, heads: int,
                dropout: float = 0.0) -> nn.Module:
    if variant not in VARIANT_REGISTRY:
        raise ValueError(f"Unknown variant {variant!r}. "
                         f"Expected one of {list(VARIANT_REGISTRY)}.")
    return VARIANT_REGISTRY[variant](hidden_dim=hidden_dim, heads=heads, dropout=dropout)
