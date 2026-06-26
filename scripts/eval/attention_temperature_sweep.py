"""Test-time attention-temperature sweep: does re-sharpening attention recover OOD?

Causal diagnostic for the softmax-dilution hypothesis. Loads a
trained NARGNN, monkey-patches its GATv2Conv to divide pre-softmax attention
logits by a temperature tau (tau<1 -> sharper attention; tau>1 -> flatter),
then evaluates the NE gap and reports mean/p95/max plus the achieved
attention sharpness (entropy/max-weight) for each tau.

If a tau that re-sharpens T64 attention back toward the T5 sharpness recovers
some of the OOD gap, attention dilution is a likely OOD-failure mechanism. If
not, attention dilution is a symptom rather than the cause.
"""
from __future__ import annotations

import argparse
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.utils import softmax as pyg_softmax, scatter, to_dense_batch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.models.gnn import NARGNN
from scripts.eval.eval_nargnn_on_eis import build_pyg_batch, nash_gap_torch


def patch_gatv2_temperature(conv, temperature: float) -> None:
    """Monkey-patch conv.edge_update on this instance to scale pre-softmax
    attention logits by 1/temperature. Mirrors PyG GATv2Conv.edge_update line
    for line except for the inserted `alpha = alpha / temperature` step.
    """
    def tempered_edge_update(self, x_j, x_i, edge_attr, index, ptr, dim_size):
        x = x_i + x_j
        if edge_attr is not None:
            if edge_attr.dim() == 1:
                edge_attr = edge_attr.view(-1, 1)
            assert self.lin_edge is not None
            edge_attr = self.lin_edge(edge_attr)
            edge_attr = edge_attr.view(-1, self.heads, self.out_channels)
            x = x + edge_attr
        x = F.leaky_relu(x, self.negative_slope)
        alpha = (x * self.att).sum(dim=-1)
        alpha = alpha / temperature
        alpha = pyg_softmax(alpha, index, ptr, dim_size)
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)
        return alpha
    conv.edge_update = types.MethodType(tempered_edge_update, conv)


def measure_attention(model, payoffs, steps, device):
    """Average per-node attention entropy and max-weight (per head, per step)."""
    batch = build_pyg_batch(payoffs, device)
    x, ei, ea = batch.x, batch.edge_index, batch.edge_attr
    n_nodes = x.size(0)
    h0 = F.elu(model.encoder(x))
    h = h0
    ent_acc, max_acc, n = 0.0, 0.0, 0
    for _ in range(steps):
        h_msg, (ei2, alpha) = model.conv(h, ei, edge_attr=ea, return_attention_weights=True)
        tgt = ei2[1]
        a = alpha.clamp_min(1e-12)
        ent_e = -(a * a.log())
        ent_node = scatter(ent_e, tgt, dim=0, dim_size=n_nodes, reduce='sum')
        max_node = scatter(alpha, tgt, dim=0, dim_size=n_nodes, reduce='max')
        ent_acc += float(ent_node.mean())
        max_acc += float(max_node.mean())
        n += 1
        h_msg = F.elu(h_msg)
        if model.use_gru:
            gin = torch.cat([h_msg, h0], dim=-1) if model.use_reinject else h_msg
            h = model.gru(gin, h)
        else:
            h = h_msg
    return ent_acc / n, max_acc / n


def eval_gap(model, payoffs, T, steps, batch_size, device):
    n_games = payoffs.shape[0]
    gaps = []
    for s in range(0, n_games, batch_size):
        chunk = payoffs[s:s + batch_size]
        batch = build_pyg_batch(chunk, device)
        with torch.no_grad():
            traj = model(batch, steps=steps)
            logits = traj[..., -1].view(chunk.shape[0], 2 * T)
            p1 = F.softmax(logits[:, :T], dim=-1)
            p2 = F.softmax(logits[:, T:], dim=-1)
            g = nash_gap_torch(p1, p2, chunk[:, 0], chunk[:, 1])
        gaps.append(g.cpu())
    return torch.cat(gaps).numpy()


def main(args):
    device = torch.device(args.device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    if isinstance(state, dict) and 'params' in state:
        state = state['params']
    model = NARGNN(input_node_dim=2, input_edge_dim=2, hidden_dim=args.hidden,
                   heads=args.heads, dropout=0.0, use_gru=True, use_reinject=True).to(device)
    model.load_state_dict(state)
    model.eval()

    arr = np.load(args.eis_path)['payoffs']
    if args.n_eval_games > 0:
        arr = arr[:args.n_eval_games]
    pay_full = torch.from_numpy(arr).to(device=device, dtype=torch.float32)
    pay_small = pay_full[:args.n_diag_games]

    print(f"checkpoint: {Path(args.checkpoint).name}")
    print(f"eval set: T={args.eval_T}, {pay_full.shape[0]} games (diag: {pay_small.shape[0]})")
    print(f"steps: {args.steps}\n")
    print(f"{'tau':>5} {'ent/lnT':>8} {'max_w':>7} {'mean_gap':>9} {'p95':>7} {'max':>7}")

    rows = []
    with torch.no_grad():
        for tau in args.taus:
            patch_gatv2_temperature(model.conv, tau)
            ent, mx = measure_attention(model, pay_small, args.steps, device)
            gaps = eval_gap(model, pay_full, args.eval_T, args.steps, args.batch_size, device)
            ent_lnT = ent / float(np.log(args.eval_T))
            row = dict(tau=tau, ent_lnT=ent_lnT, max_w=mx,
                       mean=float(gaps.mean()), p95=float(np.percentile(gaps, 95)),
                       max=float(gaps.max()))
            rows.append(row)
            print(f"{tau:>5.2f} {ent_lnT:>8.3f} {mx:>7.3f} {row['mean']:>9.4f} "
                  f"{row['p95']:>7.4f} {row['max']:>7.4f}")

    out = Path(args.output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    import json
    json.dump({"checkpoint": str(args.checkpoint), "eval_T": args.eval_T,
               "steps": args.steps, "rows": rows}, open(out, 'w'), indent=2)
    print(f"\nSaved: {out}")


def build_argparser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=str, required=True)
    p.add_argument('--eis-path', type=str, required=True)
    p.add_argument('--eval-T', type=int, required=True)
    p.add_argument('--steps', type=int, default=30)
    p.add_argument('--hidden', type=int, default=32)
    p.add_argument('--heads', type=int, default=4)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--n-diag-games', type=int, default=256,
                   help='Games used for the attention-entropy measurement.')
    p.add_argument('--n-eval-games', type=int, default=0,
                   help='If >0, subset the test set to this many games (for fast sweeps).')
    p.add_argument('--taus', type=float, nargs='+',
                   default=[1.0, 0.5, 0.3, 0.2, 0.1, 2.0],
                   help='Temperature values. tau<1 sharpens, tau>1 flattens. '
                        '1.0 reproduces the original model.')
    p.add_argument('--output-json', type=str, required=True)
    p.add_argument('--device', type=str, default='cpu')
    return p


if __name__ == '__main__':
    main(build_argparser().parse_args())
