"""Train scaled NARGNN on the EIS unified setting.

Uses the same online EIS protocol as the report baselines:
    - online EIS sampling, batch 32
    - AdamW (wd 0.1) + warmup-cosine LR schedule, peak 1e-4
    - 200k updates
    - Nash-gap loss with intermediate supervision
    - eval every 1000 steps on a frozen 10k EIS test set loaded from npz
    - per-component logging via wandb
    - atomic checkpoint save + sidecar config.json
    - SIGTERM-safe (defensive save on timeout)

Loss:
    L = gap(sigma_final; G) + lambda_1 * mean_{k < K} gap(sigma_k; G)

NARGNN architecture: bipartite action graph with recurrent message passing,
scaled to roughly the same parameter count as the NfgTransformer baseline.

Usage (local smoke):
    python scripts/train/train_nargnn_eis.py \
        --dim 5 --max-updates 200 --batch-size 8 \
        --hidden 32 --heads 4 --num-steps 8 \
        --test-set-path data/eis/eis_T5_n10000_s0.npz \
        --no-wandb --eval-every 100

Usage (cluster, capacity-matched):
    sbatch slurm/exp_nargnn_eis_scaled.sh
"""
from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data, Batch
from torch_geometric.utils import to_dense_batch

current_file = Path(__file__).resolve()
project_root = current_file.parent.parent.parent
sys.path.insert(0, str(project_root))

from src.models.gnn import NARGNN


# ---------------------------------------------------------------------------
# EIS sampler (Marris/Liu l2-invariant subspace) in pure PyTorch.
# ---------------------------------------------------------------------------
def sample_eis_torch(batch_size: int, T: int, generator: torch.Generator,
                     device: torch.device) -> torch.Tensor:
    G = torch.randn(batch_size, 2, T, T, generator=generator, device=device)
    G_p1 = G[:, 0] - G[:, 0].mean(dim=1, keepdim=True)
    G_p2 = G[:, 1] - G[:, 1].mean(dim=2, keepdim=True)
    G_centered = torch.stack([G_p1, G_p2], dim=1)
    norms = torch.norm(G_centered.view(batch_size, 2, -1), dim=-1)
    norms = norms.view(batch_size, 2, 1, 1).clamp_min(1e-12)
    return T * G_centered / norms


# ---------------------------------------------------------------------------
# PyG batch construction for bipartite action graphs.
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# Nash-gap loss.
# ---------------------------------------------------------------------------
def nash_gap_torch(p1: torch.Tensor, p2: torch.Tensor,
                   A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    u1 = torch.einsum('bi,bij,bj->b', p1, A, p2)
    br1 = torch.einsum('bij,bj->bi', A, p2).amax(dim=-1)
    u2 = torch.einsum('bi,bij,bj->b', p1, B, p2)
    br2 = torch.einsum('bi,bij->bj', p1, B).amax(dim=-1)
    return torch.relu(torch.maximum(br1 - u1, br2 - u2))


def per_player_softmax(logits_2d: torch.Tensor, T: int):
    p1 = F.softmax(logits_2d[:, :T], dim=-1)
    p2 = F.softmax(logits_2d[:, T:], dim=-1)
    return p1, p2


# ---------------------------------------------------------------------------
# Checkpoint save / SIGTERM handler.
# ---------------------------------------------------------------------------
def _save_checkpoint(path: Path, model: torch.nn.Module,
                     optim: torch.optim.Optimizer,
                     scheduler,
                     sampler_gen: torch.Generator,
                     step: int,
                     args: argparse.Namespace, n_params: int) -> None:
    """Atomic save including model + optimizer + scheduler + sampler RNG +
    global torch / numpy / CUDA RNG states.

    Saving the global RNG states is defensive: with dropout=0 and the
    EIS sampler isolated to its own torch.Generator, none of the global
    RNGs are consumed during training right now. But if dropout,
    stochastic data augmentation, or any other random op gets added to
    forward later, the missing RNG state would silently change training
    behaviour on resume. Saving them keeps resumed runs reproducible.
    """
    state = {
        "params": model.state_dict(),
        "optim_state": optim.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "sampler_gen_state": sampler_gen.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "numpy_rng_state": np.random.get_state(),
        "cuda_rng_state": (torch.cuda.get_rng_state_all()
                           if torch.cuda.is_available() else None),
        "step": step,
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(state, f)
    tmp.replace(path)
    config_path = path.with_suffix(".config.json")
    config = {
        "method": "nargnn",
        "method_family": "gnn",
        "checkpoint_path": path.name,
        "step": step,
        "n_params": n_params,
        "args": vars(args),
    }
    config_tmp = config_path.with_suffix(".json.tmp")
    with open(config_tmp, "w") as f:
        json.dump(config, f, indent=2)
    config_tmp.replace(config_path)


def _try_resume(params_path: Path, curves_path: Path, model: torch.nn.Module,
                optim: torch.optim.Optimizer, scheduler,
                sampler_gen: torch.Generator,
                device: torch.device) -> tuple[int, list]:
    """Restore model + optim + scheduler + sampler + curves from checkpoint.

    Backward-compatible with old-format checkpoints that only contain
    {params, step}: in that case, missing state is reported and the
    scheduler is forward-advanced to start_step so the LR is correct.
    AdamW momentum cannot be recovered if optim_state is missing.
    """
    if not params_path.exists():
        return 1, []
    print(f"Resuming from {params_path}", flush=True)
    ckpt = torch.load(params_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["params"])
    start_step = int(ckpt["step"]) + 1
    if "optim_state" in ckpt:
        optim.load_state_dict(ckpt["optim_state"])
    else:
        print(f"WARN: checkpoint missing optim_state. "
              f"Resuming with fresh AdamW momentum (cannot recover).",
              flush=True)
    if "scheduler_state" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state"])
    else:
        print(f"WARN: checkpoint missing scheduler_state. "
              f"Forward-advancing scheduler {start_step - 1} step(s) to "
              f"recover the LR position.", flush=True)
        for _ in range(start_step - 1):
            scheduler.step()
    # RNG states are CPU ByteTensors by torch's API contract, but
    # torch.load(map_location=device) above moved them onto the GPU along
    # with every other tensor. set_state / set_rng_state reject non-CPU
    # tensors ("RNG state must be a torch.ByteTensor"), so move them back.
    # .cpu() is a no-op when the state is already on CPU.
    if "sampler_gen_state" in ckpt:
        sampler_gen.set_state(ckpt["sampler_gen_state"].cpu())
    else:
        print(f"WARN: checkpoint missing sampler_gen_state. "
              f"Sampler RNG resumes from seed + 1 (different sample sequence "
              f"than the original run from this step onwards).", flush=True)
    if "torch_rng_state" in ckpt:
        torch.set_rng_state(ckpt["torch_rng_state"].cpu())
    if "numpy_rng_state" in ckpt:
        np.random.set_state(ckpt["numpy_rng_state"])
    if ("cuda_rng_state" in ckpt and ckpt["cuda_rng_state"] is not None
            and torch.cuda.is_available()):
        torch.cuda.set_rng_state_all([s.cpu() for s in ckpt["cuda_rng_state"]])
    curves = []
    if curves_path.exists():
        try:
            with open(curves_path, "r") as f:
                curves = json.load(f).get("curves", [])
        except Exception as e:
            print(f"WARN: could not restore curves from {curves_path}: {e}",
                  flush=True)
            curves = []
    print(f"Resumed at step {start_step} with {len(curves)} prior curve rows.",
          flush=True)
    return start_step, curves


def _install_sigterm_handler() -> None:
    def _h(signum, _frame):
        raise KeyboardInterrupt(f"signal {signum} received (likely SLURM timeout)")
    signal.signal(signal.SIGTERM, _h)


# ---------------------------------------------------------------------------
# Algorithm-trace supervision helpers.
# ---------------------------------------------------------------------------
def _hint_weight_at_step(step: int, start: float, end: float, total_steps: int,
                         schedule: str = 'none',
                         decay_end_step: int = None,
                         decay_floor: float = 0.0) -> float:
    """Schedule for the algo-trace hint weight.

    Two modes:

    1. New (`schedule != 'none'` and `decay_end_step` set): decay `start` -> `decay_floor`
       over [0, decay_end_step] using `schedule` ('linear' or 'cosine'), then hold at
       `decay_floor` for [decay_end_step, total_steps]. This is the "curriculum trace"
       recipe: loud early, silent late, with the silent phase configurable.

    2. Legacy (`schedule == 'none'`): linear `start` -> `end` over [0, total_steps].
       Bit-identical to pre-`--algo-hint-decay-schedule` runs.
    """
    if schedule != 'none' and decay_end_step is not None and decay_end_step > 0:
        if step >= decay_end_step:
            return decay_floor
        if start == decay_floor:
            return start
        frac = step / decay_end_step  # in [0, 1)
        if schedule == 'cosine':
            import math
            return decay_floor + (start - decay_floor) * 0.5 * (1.0 + math.cos(math.pi * frac))
        # 'linear' schedule
        return start + frac * (decay_floor - start)
    if total_steps <= 0 or start == end:
        return start
    frac = min(max(step / total_steps, 0.0), 1.0)
    return start + frac * (end - start)


def _compute_trace_torch(payoffs_torch: torch.Tensor, source: str, num_steps: int,
                         eta: float, device: torch.device,
                         stride: int = 1) -> torch.Tensor:
    """Compute algorithm trace in pure PyTorch (no JAX dep).

    The trace generators in `src.data.torch_traces` are direct PyTorch ports
    of the JAX implementations in `src.data.{fp,omwu,rmplus}_trace.py`. They
    run under `torch.no_grad()` because the trace is a supervision target
    only (no backprop through it).

    Stride: when > 1, run the algorithm for `num_steps * stride` iterations
    and snapshot every `stride`-th iterate. Returned shape is still
    [B, num_steps+1, 2, T] where snapshot k = algo state at iteration k*stride.

    Returns: [B, num_steps+1, 2, T] torch tensor on `device`.
    """
    from src.data.torch_traces import TRACE_GENERATORS
    if source not in TRACE_GENERATORS:
        raise ValueError(f'Unknown trajectory trace source: {source!r}. '
                         f'Expected one of {list(TRACE_GENERATORS.keys())}.')
    gen = TRACE_GENERATORS[source]
    return gen(payoffs_torch, num_steps=num_steps, eta=eta, stride=stride)


def _load_ts_pool(path: str, device: torch.device) -> dict:
    """Load a precomputed TS pool: dict with keys payoffs, ts_p1, ts_p2.

    Each entry is a torch tensor on `device`.
    Expected pool format (pickle):
        {
            'payoffs': np.ndarray [N, 2, T, T] float32,
            'ts_p1':   np.ndarray [N, T] float32,
            'ts_p2':   np.ndarray [N, T] float32,
            'T':       int,
        }
    """
    import pickle
    with open(path, 'rb') as f:
        blob = pickle.load(f)
    return {
        'payoffs': torch.from_numpy(np.asarray(blob['payoffs'], dtype=np.float32)).to(device),
        'ts_p1': torch.from_numpy(np.asarray(blob['ts_p1'], dtype=np.float32)).to(device),
        'ts_p2': torch.from_numpy(np.asarray(blob['ts_p2'], dtype=np.float32)).to(device),
        'T': int(blob['T']),
    }


def _sample_from_pool(pool: dict, batch_size: int, gen: torch.Generator):
    """Sample (payoffs, ts_p1, ts_p2) from a pool with replacement.

    Returns torch tensors on the pool's device.
    """
    n = pool['payoffs'].shape[0]
    idx = torch.randint(0, n, (batch_size,), generator=gen, device=pool['payoffs'].device)
    return pool['payoffs'][idx], pool['ts_p1'][idx], pool['ts_p2'][idx]


# ---------------------------------------------------------------------------
# Main training loop.
# ---------------------------------------------------------------------------
def main(args) -> None:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    model = NARGNN(
        input_node_dim=2,
        input_edge_dim=2,
        hidden_dim=args.hidden,
        heads=args.heads,
        dropout=args.dropout,
        use_gru=True,
        use_reinject=True,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"NARGNN: D={args.hidden}, H={args.heads}, embedding={args.hidden * args.heads}, "
          f"steps={args.num_steps}, params={n_params:,}")

    optim = torch.optim.AdamW(model.parameters(), lr=args.peak_lr, weight_decay=0.1)

    # Warmup-cosine LR schedule, same as NfgT side.
    def lr_lambda(step):
        if step < args.warmup_steps:
            return step / max(1, args.warmup_steps)
        progress = (step - args.warmup_steps) / max(1, args.max_updates - args.warmup_steps)
        progress = min(progress, 1.0)
        cosine = 0.5 * (1.0 + np.cos(np.pi * progress))
        return cosine * (1.0 - 1e-2) + 1e-2

    scheduler = torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda)

    # Test set
    test_blob = np.load(args.test_set_path)
    test_payoffs_np = np.asarray(test_blob['payoffs'], dtype=np.float32)
    T = int(test_blob['T'])
    if T != args.dim:
        raise SystemExit(f"Test set T={T} but --dim={args.dim}")
    n_test = test_payoffs_np.shape[0]
    print(f"Test set: {n_test} games, T={T}")
    test_payoffs_torch = torch.from_numpy(test_payoffs_np).to(device)

    @torch.no_grad()
    def evaluate():
        model.eval()
        gaps = []
        for s in range(0, n_test, args.eval_batch):
            e = min(s + args.eval_batch, n_test)
            chunk = test_payoffs_torch[s:e]
            batch = build_pyg_batch(chunk, device=device)
            logits_traj = model(batch, steps=args.num_steps)  # [B*2T, num_steps]
            logits_dense, mask = to_dense_batch(logits_traj, batch.batch)  # [B, 2T, num_steps]
            # Eval on final-step prediction only.
            logits_final = logits_dense[:, :, -1]  # [B, 2T]
            p1, p2 = per_player_softmax(logits_final, T)
            gap = nash_gap_torch(p1, p2, chunk[:, 0], chunk[:, 1])
            gaps.extend(gap.cpu().tolist())
        arr = np.array(gaps, dtype=np.float64)
        return {
            "nash_gap_mean": float(arr.mean()),
            "nash_gap_median": float(np.median(arr)),
            "nash_gap_p95": float(np.quantile(arr, 0.95)),
            "nash_gap_max": float(arr.max()),
        }

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    tag = f"_{args.run_tag}" if args.run_tag else ""
    base = f"nargnn_T{T}_D{args.hidden}_H{args.heads}_K{args.num_steps}_s{args.seed}{tag}"
    params_path = results_dir / f"{base}_params.pt"
    curves_path = results_dir / f"{base}_curves.json"
    results_path = results_dir / f"{base}.json"

    wandb_run = None
    if args.wandb_project and not args.no_wandb:
        import wandb
        import hashlib
        wandb_id = hashlib.md5(base.encode()).hexdigest()[:32]
        wandb_run = wandb.init(
            project=args.wandb_project,
            id=wandb_id,
            resume="allow",
            name=base,
            group=args.exp_group or "nargnn",
            tags=["nargnn", f"T{T}", f"seed{args.seed}"]
                 + ([args.exp_group] if args.exp_group else []),
            reinit="finish_previous",
            config={
                "method": "nargnn",
                "method_family": "gnn",
                "T": T,
                "seed": args.seed,
                "n_params": n_params,
                "hidden": args.hidden,
                "heads": args.heads,
                "num_steps": args.num_steps,
                "max_updates": args.max_updates,
                "batch_size": args.batch_size,
                "peak_lr": args.peak_lr,
                "warmup_steps": args.warmup_steps,
                "weight_decay": 0.1,
                "intermediate_loss_weight": args.intermediate_loss_weight,
                "final_nash_gap_weight": args.final_nash_gap_weight,
                "algo_trace_source": args.algo_trace_source,
                "algo_hint_weight": args.algo_hint_weight,
                "algo_hint_weight_end": args.algo_hint_weight_end,
                "algo_hint_decay_schedule": args.algo_hint_decay_schedule,
                "algo_hint_decay_end_step": args.algo_hint_decay_end_step,
                "algo_hint_decay_floor": args.algo_hint_decay_floor,
                "teacher_stride": args.teacher_stride,
                "run_tag": args.run_tag,
                "exp_group": args.exp_group,
                "dims": args.dims,
                "multisize": bool(args.dims),
            },
        )

    _install_sigterm_handler()

    sampler_gen = torch.Generator(device=device).manual_seed(args.seed + 1)
    if args.no_resume:
        start_step, curves = 1, []
    else:
        start_step, curves = _try_resume(
            params_path, curves_path, model, optim, scheduler, sampler_gen, device,
        )
    t0 = time.time()
    step = max(start_step - 1, 0)

    using_trajectory_trace = args.algo_trace_source in ('fp', 'omwu', 'omwu_cesaro', 'rmplus')
    using_ts_pool = args.algo_trace_source == 'ts'
    ts_pool = None
    if using_ts_pool:
        if not args.ts_pool_path:
            raise SystemExit('--algo-trace-source=ts requires --ts-pool-path')
        ts_pool = _load_ts_pool(args.ts_pool_path, device)
        if ts_pool['T'] != T:
            raise SystemExit(f"TS pool T={ts_pool['T']} but test set T={T}")
        print(f"TS pool: {ts_pool['payoffs'].shape[0]} games (pool-based training)",
              flush=True)
    if args.dims and using_ts_pool:
        raise SystemExit('--dims (multi-size) is incompatible with --algo-trace-source ts')
    if args.dims:
        print(f"Multi-size training: per-batch T sampled uniformly from {args.dims}; "
              f"eval at T={T}", flush=True)
    if using_trajectory_trace:
        print(f"Trajectory teacher: {args.algo_trace_source} @ hint_weight={args.algo_hint_weight}, "
              f"eta={args.algo_hint_eta}", flush=True)

    try:
        for step in range(start_step, args.max_updates + 1):
            model.train()
            T_cur = T
            if using_ts_pool:
                payoffs, ts_p1, ts_p2 = _sample_from_pool(ts_pool, args.batch_size, sampler_gen)
            else:
                if args.dims:
                    T_cur = int(args.dims[torch.randint(
                        len(args.dims), (1,), generator=sampler_gen, device=device).item()])
                payoffs = sample_eis_torch(args.batch_size, T_cur, sampler_gen, device)
                ts_p1, ts_p2 = None, None
            batch = build_pyg_batch(payoffs, device=device)

            trace_torch = None
            if using_trajectory_trace and args.algo_hint_weight > 0:
                # PyTorch trace, returned as [B, num_steps+1, 2, T].
                trace_torch = _compute_trace_torch(
                    payoffs, args.algo_trace_source, args.num_steps,
                    args.algo_hint_eta, device,
                    stride=args.teacher_stride,
                )

            optim.zero_grad()
            logits_traj = model(batch, steps=args.num_steps)  # [B*2T, num_steps]
            logits_dense, mask = to_dense_batch(logits_traj, batch.batch)  # [B, 2T, num_steps]
            B = args.batch_size

            gaps_per_step = []
            for k in range(args.num_steps):
                logits_k = logits_dense[:, :, k]
                p1_k = F.softmax(logits_k[:, :T_cur], dim=-1)
                p2_k = F.softmax(logits_k[:, T_cur:], dim=-1)
                gap_k = nash_gap_torch(p1_k, p2_k, payoffs[:, 0], payoffs[:, 1])
                gaps_per_step.append(gap_k.mean())

            final_loss = gaps_per_step[-1]
            if args.num_steps > 1 and args.intermediate_loss_weight > 0:
                intermediate_loss = torch.stack(gaps_per_step[:-1]).mean()
            else:
                intermediate_loss = torch.tensor(0.0, device=device)
            loss = (args.final_nash_gap_weight * final_loss
                    + args.intermediate_loss_weight * intermediate_loss)

            hint_loss = torch.tensor(0.0, device=device)
            if args.algo_hint_weight > 0:
                if using_trajectory_trace and trace_torch is not None:
                    ce_per_step = []
                    for k in range(args.num_steps):
                        logits_k = logits_dense[:, :, k]  # [B, 2T]
                        log_p1_k = F.log_softmax(logits_k[:, :T_cur], dim=-1)  # [B, T]
                        log_p2_k = F.log_softmax(logits_k[:, T_cur:], dim=-1)
                        target_p1 = trace_torch[:, k + 1, 0]  # [B, T]
                        target_p2 = trace_torch[:, k + 1, 1]
                        ce_p1 = -(target_p1 * log_p1_k).sum(dim=-1).mean()
                        ce_p2 = -(target_p2 * log_p2_k).sum(dim=-1).mean()
                        ce_per_step.append(0.5 * (ce_p1 + ce_p2))
                    hint_loss = torch.stack(ce_per_step).mean()
                elif using_ts_pool and ts_p1 is not None:
                    logits_final = logits_dense[:, :, -1]  # [B, 2T]
                    log_p1_final = F.log_softmax(logits_final[:, :T], dim=-1)
                    log_p2_final = F.log_softmax(logits_final[:, T:], dim=-1)
                    ce_p1 = -(ts_p1 * log_p1_final).sum(dim=-1).mean()
                    ce_p2 = -(ts_p2 * log_p2_final).sum(dim=-1).mean()
                    hint_loss = 0.5 * (ce_p1 + ce_p2)
                cur_hint_weight = _hint_weight_at_step(
                    step, args.algo_hint_weight, args.algo_hint_weight_end,
                    args.max_updates,
                    schedule=args.algo_hint_decay_schedule,
                    decay_end_step=args.algo_hint_decay_end_step,
                    decay_floor=args.algo_hint_decay_floor,
                )
                loss = loss + cur_hint_weight * hint_loss

            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optim.step()
            scheduler.step()

            if not torch.isfinite(loss):
                raise SystemExit(f"FAIL: non-finite loss at step {step}: {loss.item()}")

            if step == 1 or step % args.log_every == 0 or step == args.max_updates:
                print(f"  step {step:6d} | train loss {loss.item():.6e} "
                      f"| final {final_loss.item():.6e} "
                      f"| intermed {intermediate_loss.item():.6e} "
                      f"| hint {hint_loss.item():.6e} "
                      f"| lr {scheduler.get_last_lr()[0]:.2e} "
                      f"| elapsed {time.time() - t0:.1f}s", flush=True)

            if step % args.eval_every == 0 or step == args.max_updates:
                metrics = evaluate()
                row = {"step": step, "train_loss": float(loss.item()),
                       "train_final_loss": float(final_loss.item()),
                       "train_intermediate_loss": float(intermediate_loss.item()),
                       "train_hint_loss": float(hint_loss.item()),
                       "elapsed_sec": time.time() - t0, **metrics}
                curves.append(row)
                print(f"  step {step:6d} | TEST mean {metrics['nash_gap_mean']:.6e} "
                      f"| worst {metrics['nash_gap_max']:.6e}", flush=True)
                with open(curves_path, "w") as f:
                    json.dump({"config": vars(args), "curves": curves}, f, indent=2)
                _save_checkpoint(params_path, model, optim, scheduler, sampler_gen, step, args, n_params)
                if wandb_run is not None:
                    wandb_run.log({
                        "train/loss": float(loss.item()),
                        "train/final_loss": float(final_loss.item()),
                        "train/intermediate_loss": float(intermediate_loss.item()),
                        "train/hint_loss": float(hint_loss.item()),
                        "test/nash_gap_mean": metrics['nash_gap_mean'],
                        "test/nash_gap_median": metrics['nash_gap_median'],
                        "test/nash_gap_p95": metrics['nash_gap_p95'],
                        "test/nash_gap_worst": metrics['nash_gap_max'],
                        "lr": scheduler.get_last_lr()[0],
                    }, step=step)

        summary = {
            "args": vars(args),
            "n_params": n_params,
            "final": curves[-1] if curves else {},
            "curves": curves,
        }
        with open(results_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"Saved: {results_path}")
        _save_checkpoint(params_path, model, optim, scheduler, sampler_gen, step, args, n_params)
        print(f"Saved final params: {params_path}")

    except KeyboardInterrupt as exc:
        print(f"Interrupted at step {step}: {exc}", flush=True)
        if step > 0:
            _save_checkpoint(params_path, model, optim, scheduler, sampler_gen, step, args, n_params)
            with open(curves_path, "w") as f:
                json.dump({"config": vars(args), "curves": curves}, f, indent=2)
            print(f"Saved defensive checkpoint at step {step}")
        raise


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument('--dim', type=int, required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--max-updates', type=int, default=200000)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--peak-lr', type=float, default=1e-4)
    p.add_argument('--warmup-steps', type=int, default=1000)
    p.add_argument('--eval-every', type=int, default=1000)
    p.add_argument('--eval-batch', type=int, default=512)
    p.add_argument('--log-every', type=int, default=100)
    p.add_argument('--hidden', type=int, default=32)
    p.add_argument('--heads', type=int, default=12)
    p.add_argument('--num-steps', type=int, default=30)
    p.add_argument('--dropout', type=float, default=0.0)
    p.add_argument('--intermediate-loss-weight', type=float, default=0.5,
                   help='Lambda_1 on intermediate Nash-gap loss.')
    p.add_argument('--final-nash-gap-weight', type=float, default=1.0,
                   help='Weight on the final-step Nash-gap loss. Set to 0 for trace-only supervision.')
    p.add_argument('--algo-trace-source', type=str, default='none',
                   choices=['none', 'fp', 'omwu', 'omwu_cesaro', 'rmplus', 'ts'],
                   help='Source of algorithm-trace supervision. '
                        '`none` disables trace supervision. '
                        '`fp`/`omwu`/`rmplus` add per-step CE against the '
                        'corresponding algorithm iterate (trajectory teacher). '
                        '`omwu_cesaro` uses OMWU dynamics but Cesaro-averaged '
                        'iterates as the supervision target (smoother, monotone-'
                        'decreasing in duality gap). '
                        '`ts` adds final-step CE against the pre-computed TS '
                        'equilibrium target (static teacher).')
    p.add_argument('--algo-hint-weight', type=float, default=0.0,
                   help='lambda_hint on the algorithm-trace CE term. 0 disables.')
    p.add_argument('--algo-hint-weight-end', type=float, default=None,
                   help='If set, linearly decay lambda_hint from --algo-hint-weight '
                        'at step 0 to this value at step --max-updates. Default None '
                        'keeps lambda_hint fixed.')
    p.add_argument('--algo-hint-eta', type=float, default=0.1,
                   help='Step-size for OMWU (and reserved for FP/RM+ if needed).')
    p.add_argument('--algo-hint-decay-schedule', type=str, default='none',
                   choices=['none', 'linear', 'cosine'],
                   help='Decay schedule applied to hint weight: `none` uses '
                        '--algo-hint-weight-end linear-over-training; `linear`/`cosine` '
                        'decay from --algo-hint-weight at step 0 to --algo-hint-decay-floor '
                        'at step --algo-hint-decay-end-step, then hold floor.')
    p.add_argument('--algo-hint-decay-end-step', type=int, default=None,
                   help='Step at which the new decay schedule reaches --algo-hint-decay-floor. '
                        'Only used if --algo-hint-decay-schedule != none.')
    p.add_argument('--algo-hint-decay-floor', type=float, default=0.0,
                   help='Floor value of hint weight after --algo-hint-decay-end-step (default 0.0).')
    p.add_argument('--teacher-stride', type=int, default=1,
                   help='Run algorithm teacher for stride * num_steps iterations '
                        'and use every stride-th iterate as supervision target. '
                        'Default 1 (one teacher iteration per network step). '
                        'Higher stride raises the effective teacher accuracy by '
                        'asking each network step to compress `stride` algorithm '
                        'iterations.')
    p.add_argument('--ts-pool-path', type=str, default='',
                   help='When --algo-trace-source=ts: path to .pkl pool with '
                        '(payoffs, sigma_TS_p1, sigma_TS_p2). Required for `ts`.')
    p.add_argument('--grad-clip', type=float, default=1.0,
                   help='Global gradient L2-norm clip. 0 to disable.')
    p.add_argument('--test-set-path', type=str, required=True)
    p.add_argument('--wandb-project', type=str, default='NAR-GT-nar-design')
    p.add_argument('--no-wandb', action='store_true')
    p.add_argument('--no-resume', action='store_true',
                   help='Force a fresh start. Ignores existing checkpoint at params_path.')
    p.add_argument('--results-dir', type=str, default='results/exp_nargnn_eis_scaled')
    p.add_argument('--run-tag', type=str, default='')
    p.add_argument('--exp-group', type=str, default='',
                   help='Experiment group tag. Sets the wandb run group, adds a '
                        'tag, and logs an `exp_group` config field so a sweep can '
                        'be filtered/grouped in the wandb UI.')
    p.add_argument('--dims', type=int, nargs='+', default=None,
                   help='Optional multi-size/generalist training: each batch samples '
                        'one size uniformly from this list (e.g. --dims 5 8 12 16). '
                        'Eval stays at --dim. Incompatible with --algo-trace-source ts.')
    return p


if __name__ == '__main__':
    args = build_argparser().parse_args()
    if args.algo_hint_weight_end is None:
        args.algo_hint_weight_end = args.algo_hint_weight
    main(args)
