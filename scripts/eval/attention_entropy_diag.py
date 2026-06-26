"""Attention-dilution diagnostic: does GATv2 softmax flatten as game size grows?

H1 (the OOD-failure hypothesis): GATv2 softmax-averages over each node's T
opponent neighbours. A scorer trained at T=5 produces size-independent logits,
so at larger T the softmax flattens — mean attention entropy rises toward ln(T)
and the max attention weight collapses toward 1/T. This script measures both on
a frozen checkpoint at several eval sizes and prints them against the ln(T) /
1/T references.

Optionally outputs the full per-rank attention distribution (the average weight
assigned to the r-th most-attended neighbour per receiver) for the rank-curve
visualisation in Section 5.5.2.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.utils import scatter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.models.gnn import NARGNN
from scripts.eval.eval_nargnn_on_eis import build_pyg_batch


def attention_stats(model, payoffs, steps, T, device, compute_ranks: bool = True):
    """Run the NARGNN forward loop, capturing per-receiver attention entropy,
    max-weight, and (optionally) the per-rank sorted attention weights averaged
    over receivers, games, and heads.

    For a bipartite EIS graph at size T, every node receives T+1 messages
    (T from the opposing player plus one self-loop added by GATv2Conv), so the
    rank curve has length T+1.
    """
    batch = build_pyg_batch(payoffs, device)
    x, ei, ea = batch.x, batch.edge_index, batch.edge_attr
    n_nodes = x.size(0)
    edges_per_node = T + 1

    h0 = F.elu(model.encoder(x))
    h = h0
    ent_acc, max_acc, n = 0.0, 0.0, 0
    rank_curve_acc = torch.zeros(edges_per_node, device=device)
    rank_steps = 0

    for _ in range(steps):
        h_msg, (ei2, alpha) = model.conv(h, ei, edge_attr=ea, return_attention_weights=True)
        # GATv2Conv adds self-loops, so use the returned (augmented) edge index.
        tgt = ei2[1]
        # alpha: [E, heads], softmax-normalised over incoming edges per target node
        a = alpha.clamp_min(1e-12)
        # per-(target node, head) entropy = -sum a*log a over incoming edges
        ent_e = -(a * a.log())                       # [E, heads]
        ent_node = scatter(ent_e, tgt, dim=0, dim_size=n_nodes, reduce='sum')  # [N, heads]
        max_node = scatter(alpha, tgt, dim=0, dim_size=n_nodes, reduce='max')  # [N, heads]
        ent_acc += float(ent_node.mean())
        max_acc += float(max_node.mean())

        # Per-rank attention: sort each receiver's incoming weights descending,
        # average the r-th largest across receivers + heads.
        if compute_ranks:
            try:
                sort_idx = tgt.argsort(stable=True)
                alpha_sorted = alpha[sort_idx]  # [E, heads]
                # Reshape into [n_nodes, edges_per_node, heads] assuming regular structure.
                # Fails (RuntimeError) if any node has a different in-degree, which would
                # signal a graph-structure issue.
                alpha_grouped = alpha_sorted.view(n_nodes, edges_per_node, alpha.shape[1])
                alpha_ranked, _ = alpha_grouped.sort(dim=1, descending=True)
                rank_step = alpha_ranked.mean(dim=(0, 2))  # [edges_per_node]
                rank_curve_acc = rank_curve_acc + rank_step
                rank_steps += 1
            except RuntimeError as e:
                if n == 0:
                    print(f"  warning: per-rank reshape failed (T={T}): {e}", flush=True)
                # Disable per-rank for the rest of this T eval
                compute_ranks = False

        n += 1
        h_msg = F.elu(h_msg)
        if model.use_gru:
            gin = torch.cat([h_msg, h0], dim=-1) if model.use_reinject else h_msg
            h = model.gru(gin, h)
        else:
            h = h_msg

    rank_curve = (rank_curve_acc / rank_steps).cpu().tolist() if rank_steps > 0 else None
    return ent_acc / n, max_acc / n, rank_curve


def main(args):
    device = torch.device(args.device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    if isinstance(state, dict) and 'params' in state:
        state = state['params']
    model = NARGNN(input_node_dim=2, input_edge_dim=2, hidden_dim=args.hidden,
                   heads=args.heads, dropout=0.0, use_gru=True, use_reinject=True).to(device)
    model.load_state_dict(state)
    model.eval()

    print(f"{'T':>5} {'neighbours':>10} {'mean_entropy':>12} {'ln(T)':>7} "
          f"{'ent/lnT':>8} {'max_weight':>10} {'1/T':>7}")
    results = []
    with torch.no_grad():
        for T in args.eval_T:
            arr = np.load(args.eis_dir + f"/eis_T{T}_n10000_s0.npz")['payoffs'][:args.n_games]
            pay = torch.from_numpy(arr).to(device=device, dtype=torch.float32)
            ent, mx, rank_curve = attention_stats(model, pay, args.steps, T, device,
                                                   compute_ranks=not args.no_rank)
            lnT = np.log(T)
            print(f"{T:>5} {T:>10} {ent:>12.4f} {lnT:>7.4f} {ent/lnT:>8.3f} "
                  f"{mx:>10.4f} {1.0/T:>7.4f}")
            results.append({
                'T': T,
                'neighbours_per_receiver': T + 1,
                'mean_entropy': ent,
                'ln_T': lnT,
                'ent_over_lnT': ent / lnT,
                'max_weight': mx,
                'one_over_T': 1.0 / T,
                'weights_per_rank': rank_curve,
            })

    if args.output_json:
        out = {
            'checkpoint': str(args.checkpoint),
            'steps': args.steps,
            'n_games': args.n_games,
            'results': results,
        }
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_json, 'w') as f:
            json.dump(out, f, indent=2)
        print(f"\nSaved: {args.output_json}")


def build_argparser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=str, required=True)
    p.add_argument('--eis-dir', type=str, default='data/eis')
    p.add_argument('--eval-T', type=int, nargs='+', default=[5, 16, 64])
    p.add_argument('--steps', type=int, default=30)
    p.add_argument('--hidden', type=int, default=32)
    p.add_argument('--heads', type=int, default=4)
    p.add_argument('--n-games', type=int, default=256)
    p.add_argument('--device', type=str, default='cpu')
    p.add_argument('--output-json', type=str, default=None,
                   help='If set, write a JSON with summary statistics + per-rank weights.')
    p.add_argument('--no-rank', action='store_true',
                   help='Skip per-rank weight computation (faster).')
    return p


if __name__ == '__main__':
    main(build_argparser().parse_args())
