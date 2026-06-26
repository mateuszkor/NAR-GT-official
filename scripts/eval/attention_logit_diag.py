"""Pre-softmax + post-softmax attention diagnostic.

Tests the dilution hypothesis at the mechanism level. The claim is that GATv2
softmax flattens at OOD because the denominator grows with the number of
neighbours $k = T + 1$, even when the pre-softmax logits keep their scale.
That prediction is testable: measure the pre-softmax logit statistics
alongside the post-softmax weight statistics, on the same forward pass.

Three outcomes:
1. Pre-softmax logit scale ~constant across T, post-softmax weights flatten
   → dilution confirmed as the geometric softmax-denominator effect.
2. Pre-softmax scale shrinks at OOD, post-softmax weights flatten
   → dilution observed, but the model's own logits are weaker at OOD
     (mechanism is at least partly something else).
3. Pre-softmax scale ~constant, post-softmax weights don't flatten
   → hypothesis falsified.

Reports per-receiver:
- pre_logit_std        (standard deviation of pre-softmax logits across
                        the receiver's incoming neighbours, averaged over
                        receivers, games, heads, recurrent steps)
- pre_top1_minus_top2  (gap between the largest and second-largest logit,
                        in logit space, averaged the same way)
- post_entropy_mean    (Shannon entropy of post-softmax weights per receiver,
                        sum-style as in attention_entropy_diag.py)
- post_max_weight      (largest post-softmax weight per receiver)

Plus ent/log T and 1/T references.
"""
from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.utils import scatter, softmax as pyg_softmax

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.models.gnn import NARGNN
from scripts.eval.eval_nargnn_on_eis import build_pyg_batch


def patch_edge_update_to_capture(conv):
    """Monkey-patch conv.edge_update on this instance to record pre- and
    post-softmax tensors into a closure dict on every call. Mirrors
    GATv2Conv.edge_update line for line except for the capture statements."""
    captured = {'pre': None, 'post': None, 'index': None}

    def capturing_edge_update(self, x_j, x_i, edge_attr, index, ptr, dim_size):
        x = x_i + x_j
        if edge_attr is not None:
            if edge_attr.dim() == 1:
                edge_attr = edge_attr.view(-1, 1)
            assert self.lin_edge is not None
            edge_attr = self.lin_edge(edge_attr)
            edge_attr = edge_attr.view(-1, self.heads, self.out_channels)
            x = x + edge_attr
        x = F.leaky_relu(x, self.negative_slope)
        pre = (x * self.att).sum(dim=-1)  # [E, heads]
        captured['pre'] = pre.detach()
        captured['index'] = index.detach()
        post = pyg_softmax(pre, index, ptr, dim_size)
        captured['post'] = post.detach()
        post = F.dropout(post, p=self.dropout, training=self.training)
        return post

    conv.edge_update = types.MethodType(capturing_edge_update, conv)
    return captured


def _per_receiver_stats(pre, post, index, n_nodes, edges_per_node):
    """Compute pre/post-softmax per-receiver statistics from one edge_update."""
    # Pre-softmax std per receiver per head (scatter mean, then var, then sqrt)
    mean_per_recv = scatter(pre, index, dim=0, dim_size=n_nodes, reduce='mean')
    deviation = pre - mean_per_recv[index]
    var_per_recv = scatter(deviation ** 2, index, dim=0, dim_size=n_nodes, reduce='mean')
    std_per_recv = var_per_recv.sqrt()

    # Top-1 minus top-2 gap in logit space, requires the regular bipartite
    # structure to do a clean reshape (every receiver has the same in-degree).
    sort_idx = index.argsort(stable=True)
    pre_sorted = pre[sort_idx]
    pre_grouped = pre_sorted.view(n_nodes, edges_per_node, pre.shape[1])
    pre_ranked, _ = pre_grouped.sort(dim=1, descending=True)
    top1_minus_top2 = pre_ranked[:, 0, :] - pre_ranked[:, 1, :]

    # Post-softmax stats — match attention_entropy_diag.py's averaging style
    post_clamped = post.clamp_min(1e-12)
    ent_e = -(post_clamped * post_clamped.log())
    ent_per_recv = scatter(ent_e, index, dim=0, dim_size=n_nodes, reduce='sum')
    max_per_recv = scatter(post, index, dim=0, dim_size=n_nodes, reduce='max')

    return {
        'pre_logit_std': float(std_per_recv.mean()),
        'pre_top1_minus_top2': float(top1_minus_top2.mean()),
        'post_entropy_mean': float(ent_per_recv.mean()),
        'post_max_weight': float(max_per_recv.mean()),
    }


def attention_stats(model, payoffs, steps, T, device):
    """Return per-step stats and the across-step averages.

    per_step: dict mapping each metric to a list of length `steps`.
    averaged: dict mapping each metric to its mean over the 30 recurrent
              steps (backward-compatible with the earlier diagnostic).
    """
    batch = build_pyg_batch(payoffs, device)
    x, ei, ea = batch.x, batch.edge_index, batch.edge_attr
    n_nodes = x.size(0)
    edges_per_node = T + 1  # bipartite EIS: T opposing-player + 1 self-loop

    captured = patch_edge_update_to_capture(model.conv)

    h0 = F.elu(model.encoder(x))
    h = h0
    per_step = {'pre_logit_std': [], 'pre_top1_minus_top2': [],
                'post_entropy_mean': [], 'post_max_weight': []}
    for _ in range(steps):
        h_msg = model.conv(h, ei, edge_attr=ea)
        stats = _per_receiver_stats(captured['pre'], captured['post'],
                                    captured['index'], n_nodes, edges_per_node)
        for k, v in stats.items():
            per_step[k].append(v)
        h_msg = F.elu(h_msg)
        if model.use_gru:
            gin = torch.cat([h_msg, h0], dim=-1) if model.use_reinject else h_msg
            h = model.gru(gin, h)
        else:
            h = h_msg

    averaged = {k: (sum(vs) / len(vs)) if vs else 0.0 for k, vs in per_step.items()}
    return per_step, averaged


def main(args):
    device = torch.device(args.device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    if isinstance(state, dict) and 'params' in state:
        state = state['params']
    model = NARGNN(input_node_dim=2, input_edge_dim=2, hidden_dim=args.hidden,
                   heads=args.heads, dropout=0.0, use_gru=True, use_reinject=True).to(device)
    model.load_state_dict(state)
    model.eval()

    print(f"{'T':>4}  {'logit_std':>10}  {'top1-top2':>10}  "
          f"{'post_ent':>10}  {'ent/lnT':>9}  {'max_w':>9}  {'1/T':>7}")
    print('-' * 76)
    results = []
    with torch.no_grad():
        for T in args.eval_T:
            arr = np.load(f"{args.eis_dir}/eis_T{T}_n10000_s0.npz")['payoffs'][:args.n_games]
            pay = torch.from_numpy(arr).to(device=device, dtype=torch.float32)
            per_step, stats = attention_stats(model, pay, args.steps, T, device)
            lnT = float(np.log(T))
            ent_over_lnT = stats['post_entropy_mean'] / lnT
            print(f"{T:>4}  {stats['pre_logit_std']:>10.4f}  "
                  f"{stats['pre_top1_minus_top2']:>10.4f}  "
                  f"{stats['post_entropy_mean']:>10.4f}  "
                  f"{ent_over_lnT:>9.3f}  {stats['post_max_weight']:>9.4f}  "
                  f"{1.0/T:>7.4f}")
            results.append({
                'T': T,
                'neighbours_per_receiver': T + 1,
                'pre_logit_std': stats['pre_logit_std'],
                'pre_top1_minus_top2': stats['pre_top1_minus_top2'],
                'post_entropy_mean': stats['post_entropy_mean'],
                'post_max_weight': stats['post_max_weight'],
                'ent_over_lnT': ent_over_lnT,
                'ln_T': lnT,
                'one_over_T': 1.0 / T,
                'per_step': per_step,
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
    p.add_argument('--eval-T', type=int, nargs='+', default=[5, 16, 32, 64])
    p.add_argument('--steps', type=int, default=30)
    p.add_argument('--hidden', type=int, default=32)
    p.add_argument('--heads', type=int, default=4)
    p.add_argument('--n-games', type=int, default=256)
    p.add_argument('--device', type=str, default='cpu')
    p.add_argument('--output-json', type=str, default=None)
    return p


if __name__ == '__main__':
    main(build_argparser().parse_args())
