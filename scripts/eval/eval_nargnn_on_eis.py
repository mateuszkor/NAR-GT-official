"""Back-evaluate NARGNN checkpoints on EIS test sets.

Loads a frozen NARGNN checkpoint, reconstructs PyG batches from a pre-generated
EIS test file, and reports the Nash-gap distribution.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Batch, Data

current_file = Path(__file__).resolve()
project_root = current_file.parent.parent.parent
sys.path.insert(0, str(project_root))

from src.models.gnn import NARGNN


# --- Helpers ---------------------------------------------------------------

def build_pyg_batch(payoffs: torch.Tensor, device: torch.device) -> Batch:
    """payoffs: [B, 2, T, T] -> PyG Batch matching BimatrixGraphDataset format."""
    B, _, T, _ = payoffs.shape
    p1_nodes = torch.tensor([[1.0, 0.0]], device=device).repeat(T, 1)
    p2_nodes = torch.tensor([[0.0, 1.0]], device=device).repeat(T, 1)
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
    """Per-game Nash gap. p1, p2: [B, T]. A, B: [B, T, T]. Returns [B]."""
    u1 = torch.einsum('bi,bij,bj->b', p1, A, p2)
    br1 = torch.einsum('bij,bj->bi', A, p2).amax(dim=-1)
    u2 = torch.einsum('bi,bij,bj->b', p1, B, p2)
    br2 = torch.einsum('bi,bij->bj', p1, B).amax(dim=-1)
    return torch.relu(torch.maximum(br1 - u1, br2 - u2))


# --- Eval ------------------------------------------------------------------

def evaluate(checkpoint: Path, eis_path: Path, train_T: int, eval_T: int,
             steps: int, hidden: int, heads: int, batch_size: int,
             output_json: Path, device: torch.device) -> dict:
    payoffs_np = np.load(eis_path)["payoffs"]
    assert payoffs_np.shape[1:] == (2, eval_T, eval_T), (
        f"EIS payoffs shape {payoffs_np.shape} does not match eval_T={eval_T}"
    )
    n_games = payoffs_np.shape[0]
    payoffs = torch.from_numpy(payoffs_np).to(device=device, dtype=torch.float32)

    model = NARGNN(
        input_node_dim=2,
        input_edge_dim=2,
        hidden_dim=hidden,
        heads=heads,
        dropout=0.0,
        use_gru=True,
        use_reinject=True,
    ).to(device)
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    # Checkpoints may be a raw state_dict or a resume-format wrapper that
    # stores the model weights under "params" alongside optimiser/RNG state.
    if isinstance(state, dict) and "params" in state:
        state = state["params"]
    model.load_state_dict(state)
    model.eval()

    gaps = []
    t0 = time.perf_counter()
    for start in range(0, n_games, batch_size):
        end = min(start + batch_size, n_games)
        chunk = payoffs[start:end]
        batch = build_pyg_batch(chunk, device)
        with torch.no_grad():
            traj = model(batch, steps=steps)            # [B*2T, steps]
            logits = traj[..., -1].view(end - start, 2 * eval_T)
            p1 = F.softmax(logits[:, :eval_T], dim=-1)
            p2 = F.softmax(logits[:, eval_T:], dim=-1)
            g = nash_gap_torch(p1, p2, chunk[:, 0], chunk[:, 1])
        gaps.append(g.cpu())
    runtime = time.perf_counter() - t0

    gaps = torch.cat(gaps).numpy()
    result = {
        "train_T": int(train_T),
        "eval_T": int(eval_T),
        "n_games": int(n_games),
        "checkpoint": str(checkpoint),
        "nash_gap_mean": float(gaps.mean()),
        "nash_gap_median": float(np.median(gaps)),
        "nash_gap_p95": float(np.percentile(gaps, 95)),
        "nash_gap_max": float(gaps.max()),
        "runtime_s": float(runtime),
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w") as f:
        json.dump(result, f, indent=2)

    print(
        f"[train_T={train_T} eval_T={eval_T}] n={n_games} "
        f"mean={result['nash_gap_mean']:.4f} "
        f"median={result['nash_gap_median']:.4f} "
        f"p95={result['nash_gap_p95']:.4f} "
        f"max={result['nash_gap_max']:.4f} "
        f"runtime={runtime:.1f}s"
    )
    return result


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--eis-path", type=Path, required=True)
    p.add_argument("--train-T", type=int, required=True)
    p.add_argument("--eval-T", type=int, required=True)
    p.add_argument("--steps", type=int, default=30,
                   help="NARGNN unroll length at eval time (matches training default).")
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--output-json", type=Path, required=True)
    p.add_argument("--device", type=str, default="cpu")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    evaluate(
        checkpoint=args.checkpoint,
        eis_path=args.eis_path,
        train_T=args.train_T,
        eval_T=args.eval_T,
        steps=args.steps,
        hidden=args.hidden,
        heads=args.heads,
        batch_size=args.batch_size,
        output_json=args.output_json,
        device=device,
    )
