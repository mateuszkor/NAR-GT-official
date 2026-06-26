"""Per-step "acceleration" eval for a single NARGNN checkpoint.

Loads one trained NARGNN checkpoint, unrolls it for K_test_max recurrent
steps on the EIS test set, and logs the network's NE gap at EVERY
intermediate step (1 through K_test_max). Also computes the corresponding
teacher's per-iteration NE gap on the same test games, so a single plot
can put network and algorithm on the same x-axis.

This is the dense-sampled version of the multi-K extrapolation eval, adapted
to the trace-supervised NARGNN + EIS setting.

Usage:
    python scripts/eval/eval_per_step_acceleration.py \
        --checkpoint results/exp_nargnn_eis_scaled/nargnn_..._params.pt \
        --test-set-path data/eis/eis_T5_n10000_s0.npz \
        --k-test-max 1000 \
        --teacher rmplus \
        --output-json results/figures/per_step_acceleration/per_step_data.json \
        --device cpu
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

# Allow running from repo root without PYTHONPATH.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Batch, Data
from torch_geometric.utils import to_dense_batch

from src.models.gnn import NARGNN
from src.data.torch_traces import (
    fp_trace_batch_torch, omwu_trace_batch_torch, rmplus_trace_batch_torch,
)


def build_pyg_batch(payoffs: torch.Tensor, device: torch.device) -> Batch:
    B, _, T, _ = payoffs.shape
    p1_nodes = torch.tensor([[1., 0.]], device=device).repeat(T, 1)
    p2_nodes = torch.tensor([[0., 1.]], device=device).repeat(T, 1)
    x_per = torch.cat([p1_nodes, p2_nodes], dim=0)
    src_fwd = torch.arange(T, device=device).repeat_interleave(T)
    dst_fwd = torch.arange(T, device=device).repeat(T) + T
    edge_index_fwd = torch.stack([src_fwd, dst_fwd], dim=0)
    edge_index_bwd = torch.stack([dst_fwd, src_fwd], dim=0)
    edge_index_per = torch.cat([edge_index_fwd, edge_index_bwd], dim=1)
    data_list = []
    for b in range(B):
        A = payoffs[b, 0]
        Bm = payoffs[b, 1]
        edge_attr_fwd = torch.stack([A.reshape(-1), Bm.reshape(-1)], dim=1)
        edge_attr_bwd = edge_attr_fwd.clone()
        edge_attr = torch.cat([edge_attr_fwd, edge_attr_bwd], dim=0)
        data_list.append(Data(x=x_per, edge_index=edge_index_per, edge_attr=edge_attr))
    return Batch.from_data_list(data_list)


def nash_gap_torch(p1: torch.Tensor, p2: torch.Tensor,
                   A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Max-of-regrets convention; matches training-side definition."""
    u1 = torch.einsum('bi,bij,bj->b', p1, A, p2)
    br1 = torch.einsum('bij,bj->bi', A, p2).amax(dim=-1)
    u2 = torch.einsum('bi,bij,bj->b', p1, B, p2)
    br2 = torch.einsum('bi,bij->bj', p1, B).amax(dim=-1)
    return torch.relu(torch.maximum(br1 - u1, br2 - u2))


TRACE_GENERATORS = {
    'fp': fp_trace_batch_torch,
    'omwu': omwu_trace_batch_torch,
    'rmplus': rmplus_trace_batch_torch,
}


@torch.no_grad()
def per_step_network_eval(model: torch.nn.Module, test_payoffs: torch.Tensor,
                          T: int, K_test_max: int, batch_size: int,
                          device: torch.device) -> np.ndarray:
    """Returns [K_test_max] array of mean Nash gap per step (over the test set)."""
    model.eval()
    n = test_payoffs.shape[0]
    # We accumulate sums per step then divide at the end.
    sum_gap = np.zeros(K_test_max, dtype=np.float64)
    n_seen = 0
    t_start = time.time()
    n_batches = (n + batch_size - 1) // batch_size
    for idx, s in enumerate(range(0, n, batch_size)):
        e = min(s + batch_size, n)
        chunk = test_payoffs[s:e].to(device)
        B = chunk.shape[0]
        A_p, Bm_p = chunk[:, 0], chunk[:, 1]
        batch = build_pyg_batch(chunk, device=device)
        logits_traj = model(batch, steps=K_test_max)  # [B*2T, K_test_max]
        logits_dense, _ = to_dense_batch(logits_traj, batch.batch)
        # logits_dense: [B, 2T, K_test_max]
        for k in range(K_test_max):
            logits_k = logits_dense[:, :, k]  # [B, 2T]
            p1 = F.softmax(logits_k[:, :T], dim=-1)
            p2 = F.softmax(logits_k[:, T:], dim=-1)
            gap = nash_gap_torch(p1, p2, A_p, Bm_p)
            sum_gap[k] += float(gap.sum().cpu())
        n_seen += B
        elapsed = time.time() - t_start
        eta = elapsed * (n_batches - idx - 1) / max(idx + 1, 1)
        print(f"  net batch {idx + 1:>3}/{n_batches} (n_seen={n_seen}) "
              f"elapsed={elapsed:.1f}s ETA={eta:.1f}s", flush=True)
    return sum_gap / max(n_seen, 1)


@torch.no_grad()
def per_step_teacher_eval(test_payoffs: torch.Tensor, T: int, teacher: str,
                          K_max: int, batch_size: int, device: torch.device,
                          cesaro: bool = True, eta: float = 0.1) -> np.ndarray:
    """Returns [K_max+1] array: NE gap of teacher iterate (or Cesaro mean) at each step.

    Index 0 is the uniform-init starting NE gap. Indices 1..K_max are the
    NE gaps at algorithm iterations 1..K_max.

    For RM+/FP, the standard convention is Cesaro-averaged iterates (more
    stable than last-iterate for these algorithms on zero-sum games). For
    OMWU we use last-iterate (Daskalakis 2018: last-iterate convergent on
    zero-sum at fixed eta).
    """
    n = test_payoffs.shape[0]
    sum_gap = np.zeros(K_max + 1, dtype=np.float64)
    n_seen = 0
    fn = TRACE_GENERATORS[teacher]
    t_start = time.time()
    n_batches = (n + batch_size - 1) // batch_size
    for idx, s in enumerate(range(0, n, batch_size)):
        e = min(s + batch_size, n)
        chunk = test_payoffs[s:e].to(device)
        A_p, Bm_p = chunk[:, 0], chunk[:, 1]
        # trace shape: [B, K_max+1, 2, T]
        trace = fn(chunk, num_steps=K_max, eta=eta, stride=1)
        if cesaro and teacher in ('fp', 'rmplus'):
            # Cesaro average of iterates 1..k (skip uniform init at index 0).
            for k in range(K_max + 1):
                if k == 0:
                    p1, p2 = trace[:, 0, 0], trace[:, 0, 1]  # uniform
                else:
                    p1 = trace[:, 1:k + 1, 0].mean(dim=1)
                    p2 = trace[:, 1:k + 1, 1].mean(dim=1)
                gap = nash_gap_torch(p1, p2, A_p, Bm_p)
                sum_gap[k] += float(gap.sum().cpu())
        else:
            # Last-iterate at each step k.
            for k in range(K_max + 1):
                p1, p2 = trace[:, k, 0], trace[:, k, 1]
                gap = nash_gap_torch(p1, p2, A_p, Bm_p)
                sum_gap[k] += float(gap.sum().cpu())
        n_seen += chunk.shape[0]
        elapsed = time.time() - t_start
        eta_s = elapsed * (n_batches - idx - 1) / max(idx + 1, 1)
        print(f"  teacher batch {idx + 1:>3}/{n_batches} (n_seen={n_seen}) "
              f"elapsed={elapsed:.1f}s ETA={eta_s:.1f}s", flush=True)
    return sum_gap / max(n_seen, 1)


def main(args) -> None:
    device = torch.device(args.device)
    print(f"Device: {device}")

    # Load test set
    test_blob = np.load(args.test_set_path)
    test_payoffs = torch.from_numpy(np.asarray(test_blob['payoffs'], dtype=np.float32))
    T = int(test_blob['T'])
    print(f"Test set: {test_payoffs.shape[0]} games, T={T}")

    if args.subset_size > 0:
        test_payoffs = test_payoffs[:args.subset_size]
        print(f"  using subset of first {args.subset_size} games")

    # Load checkpoint + config sidecar
    params_path = Path(args.checkpoint)
    state = torch.load(params_path, map_location=device, weights_only=False)
    cfg_path = params_path.with_suffix('.config.json')
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config sidecar missing at {cfg_path}")
    with open(cfg_path) as f:
        cfg = json.load(f)
    hidden = int(cfg.get('hidden', cfg.get('args', {}).get('hidden')))
    heads = int(cfg.get('heads', cfg.get('args', {}).get('heads')))
    k_train = int(cfg.get('num_steps', cfg.get('args', {}).get('num_steps')))
    teacher_train = cfg.get('algo_trace_source',
                            cfg.get('args', {}).get('algo_trace_source')) or 'none'
    print(f"Model: H={heads}, D={hidden}, K_train={k_train}, teacher_trained_with={teacher_train}")

    # Build + load model
    model = NARGNN(input_node_dim=2, input_edge_dim=2,
                   hidden_dim=hidden, heads=heads,
                   dropout=0.0, use_gru=True, use_reinject=True).to(device)
    model.load_state_dict(state['params'])

    # Network per-step
    print(f"\nUnrolling network for K_test={args.k_test_max} steps...")
    t0 = time.time()
    net_gaps = per_step_network_eval(
        model, test_payoffs, T, args.k_test_max, args.batch_size, device,
    )
    print(f"  network eval: {time.time() - t0:.1f}s")
    print(f"  network NE gap at step 1: {net_gaps[0]:.6f}")
    print(f"  network NE gap at step {args.k_test_max}: {net_gaps[-1]:.6f}")

    # Teacher per-step on same test games
    print(f"\nRunning {args.teacher} teacher for {args.k_test_max} iterations...")
    t0 = time.time()
    teacher_gaps = per_step_teacher_eval(
        test_payoffs, T, args.teacher, args.k_test_max, args.batch_size, device,
        cesaro=True, eta=0.1,
    )
    print(f"  teacher eval: {time.time() - t0:.1f}s")
    print(f"  teacher NE gap at step 1: {teacher_gaps[1]:.6f}")
    print(f"  teacher NE gap at step {args.k_test_max}: {teacher_gaps[-1]:.6f}")

    # Save
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": {
            "checkpoint": params_path.name,
            "hidden": hidden, "heads": heads,
            "k_train": k_train,
            "teacher_trained_with": teacher_train,
            "teacher_reference": args.teacher,
            "T": T,
            "k_test_max": args.k_test_max,
            "n_test_games": int(test_payoffs.shape[0]),
        },
        # Network: gaps[k-1] = NE gap at network step k for k=1..K_test_max
        "network_gaps_per_step": net_gaps.tolist(),
        # Teacher: gaps[k] = NE gap at teacher iteration k (k=0 is uniform init)
        "teacher_gaps_per_iter": teacher_gaps.tolist(),
    }
    with open(out_path, 'w') as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved: {out_path}")


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=str, required=True,
                   help="Path to NARGNN checkpoint .pt file (config sidecar must exist).")
    p.add_argument('--test-set-path', type=str, required=True)
    p.add_argument('--k-test-max', type=int, default=1000)
    p.add_argument('--teacher', type=str, default='rmplus',
                   choices=['fp', 'omwu', 'rmplus'])
    p.add_argument('--output-json', type=str,
                   default='results/figures/per_step_acceleration/per_step_data.json')
    p.add_argument('--batch-size', type=int, default=512)
    p.add_argument('--subset-size', type=int, default=0,
                   help="If > 0, use only the first N test games (faster for MVP).")
    p.add_argument('--device', type=str, default='cpu', choices=['cpu', 'cuda'])
    return p


if __name__ == '__main__':
    args = build_argparser().parse_args()
    main(args)
