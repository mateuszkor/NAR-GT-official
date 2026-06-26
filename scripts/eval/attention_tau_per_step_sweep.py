"""Full per-step trajectory sweep across attention temperatures (test-time tau).

Combines the existing test-time tau sweep (attention_temperature_sweep.py) with
the per-step trajectory eval (eval_per_step_acceleration.py). For each tau in a
list, monkey-patches GATv2Conv to scale pre-softmax attention logits by 1/tau,
then runs the model for K_test_max recurrent steps on a held-out EIS set and
records the NE-gap trajectory at every step. Also captures per-tau attention
entropy / max-weight statistics so the trajectory shape can be correlated with
the attention sharpness it was produced under.

Use case (designed for): test the hypothesis that the in-distribution
K_train-overshoot at T=64 is caused by attention dilution making the recurrent
operator non-contractive. Prediction: tau<1 (sharpened attention) should make
the per-step trajectory flatter/contracting past K_train, instead of drifting
up.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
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
    attention logits by 1/temperature. Identical to attention_temperature_sweep.py.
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


@torch.no_grad()
def per_step_network_trajectory(model, payoffs, T, K_test_max, batch_size, device):
    """Returns [K_test_max] array of mean NE gap per step over the test set.
    Same logic as eval_per_step_acceleration.per_step_network_eval but with
    progress prints suppressed.
    """
    model.eval()
    n = payoffs.shape[0]
    sum_gap = np.zeros(K_test_max, dtype=np.float64)
    n_seen = 0
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        chunk = payoffs[s:e].to(device)
        B = chunk.shape[0]
        A_p, Bm_p = chunk[:, 0], chunk[:, 1]
        batch = build_pyg_batch(chunk, device=device)
        logits_traj = model(batch, steps=K_test_max)
        logits_dense, _ = to_dense_batch(logits_traj, batch.batch)
        for k in range(K_test_max):
            logits_k = logits_dense[:, :, k]
            p1 = F.softmax(logits_k[:, :T], dim=-1)
            p2 = F.softmax(logits_k[:, T:], dim=-1)
            gap = nash_gap_torch(p1, p2, A_p, Bm_p)
            sum_gap[k] += float(gap.sum().cpu())
        n_seen += B
    return sum_gap / max(n_seen, 1)


@torch.no_grad()
def measure_attention_stats(model, payoffs, n_steps, device):
    """Average per-node attention entropy and max-weight (per head, per step)."""
    batch = build_pyg_batch(payoffs.to(device), device)
    x, ei, ea = batch.x, batch.edge_index, batch.edge_attr
    n_nodes = x.size(0)
    h0 = F.elu(model.encoder(x))
    h = h0
    ent_acc, max_acc, n = 0.0, 0.0, 0
    for _ in range(n_steps):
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


def main(args):
    device = torch.device(args.device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    if isinstance(state, dict) and 'params' in state:
        state = state['params']
    model = NARGNN(input_node_dim=2, input_edge_dim=2, hidden_dim=args.hidden,
                   heads=args.heads, dropout=0.0, use_gru=True, use_reinject=True).to(device)
    model.load_state_dict(state)
    model.eval()

    arr = np.load(args.test_set_path)['payoffs']
    if args.n_eval_games > 0:
        arr = arr[:args.n_eval_games]
    pay_full = torch.from_numpy(arr).to(dtype=torch.float32)
    pay_diag = pay_full[:args.n_diag_games]
    T = pay_full.shape[-1]

    print(f"checkpoint: {Path(args.checkpoint).name}")
    print(f"eval set: T={T}, {pay_full.shape[0]} games (diag subset: {pay_diag.shape[0]})")
    print(f"K_test_max: {args.k_test_max} | device: {args.device}")
    print(f"taus: {args.taus}\n", flush=True)

    trajectories = {}
    for tau in args.taus:
        t0 = time.time()
        patch_gatv2_temperature(model.conv, tau)
        ent, mx = measure_attention_stats(model, pay_diag, args.k_test_max, device)
        traj = per_step_network_trajectory(model, pay_full, T, args.k_test_max,
                                           args.batch_size, device)
        elapsed = time.time() - t0
        ent_lnT = ent / float(np.log(T))
        trajectories[f"{tau:.4g}"] = {
            "tau": tau,
            "attention_entropy_per_lnT": ent_lnT,
            "attention_max_weight": mx,
            "network_gaps_per_step": traj.tolist(),
        }
        print(f"tau={tau:>5.3f}  ent/lnT={ent_lnT:.3f}  max_w={mx:.3f}  "
              f"step_1={traj[0]:.4f}  step_K={traj[min(int(args.k_train), len(traj))-1]:.4f}  "
              f"step_end={traj[-1]:.4f}  ({elapsed:.1f}s)", flush=True)

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "checkpoint": str(args.checkpoint),
        "eval_T": int(T),
        "k_test_max": int(args.k_test_max),
        "k_train": int(args.k_train),
        "n_eval_games": int(pay_full.shape[0]),
        "trajectories": trajectories,
    }
    with open(out_path, 'w') as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved: {out_path}", flush=True)


def build_argparser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=str, required=True)
    p.add_argument('--test-set-path', type=str, required=True)
    p.add_argument('--k-test-max', type=int, default=130)
    p.add_argument('--k-train', type=int, required=True,
                   help='Used only for the summary log line (mark K_train value).')
    p.add_argument('--hidden', type=int, default=32)
    p.add_argument('--heads', type=int, default=4)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--n-eval-games', type=int, default=2000,
                   help='Subset of the test set for the trajectory (full 10k if 0).')
    p.add_argument('--n-diag-games', type=int, default=256,
                   help='Smaller subset for the attention-entropy measurement.')
    p.add_argument('--taus', type=float, nargs='+', default=[1.0, 0.9, 0.7, 0.5],
                   help='Temperatures to sweep. 1.0 reproduces baseline.')
    p.add_argument('--output-json', type=str, required=True)
    p.add_argument('--device', type=str, default='cpu')
    return p


if __name__ == '__main__':
    main(build_argparser().parse_args())
