"""Train NARGNN on 3-player EIS games.

3-player extension of `train_nargnn_eis.py`. Same training recipe, same
self-supervised intermediate Nash-gap loss, same evaluation on a frozen EIS
test set. Three graph-representation variants share one
training script and one unified interface; pick with `--variant`:

  cells     : Auxiliary cell-node bipartite graph (Option A). 3T action
              nodes + T^3 cell nodes, payoff triple on cell<->action
              edges. NARGNN reused unchanged from src/models/gnn.py.
  triadic   : No cells (Option B). 3T action nodes only; custom 3-arity
              hyperedge-attentional layer aggregates (h_self, h_o1,
              h_o2, payoff) tuples over incident hyperedges.
  hyperconv : No cells (Option C). PyG's HypergraphConv with attention
              over the same hypergraph.

All three follow the NARGNN scaffold (encoder + recurrent processor +
GRU with input re-injection + per-node decoder) at fixed depth/width
for a direct comparison.

The 2P case is the structural degeneration of Option A: each cell
collapses into a direct action<->action edge, recovering the existing
2P bimatrix graph.

Loss:
    L = gap3(sigma_final; G) + lambda_1 * mean_{k < K} gap3(sigma_k; G)

Usage (local smoke):
    python scripts/train/train_nargnn_3p_eis.py \
        --variant triadic \
        --dim 8 --max-updates 200 --batch-size 4 \
        --hidden 32 --heads 4 --num-steps 8 \
        --test-set-path data/eis/eis_T8x8x8_n10000_s0.npz \
        --no-wandb --eval-every 100

Usage (cluster):
    VARIANT=triadic sbatch slurm/exp_nargnn_3p_eis.sh
"""
from __future__ import annotations

import argparse
import hashlib
import json
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

current_file = Path(__file__).resolve()
project_root = current_file.parent.parent.parent
sys.path.insert(0, str(project_root))

from src.models.gnn_3p import build_model, VARIANT_REGISTRY


NUM_PLAYERS = 3


# ---------------------------------------------------------------------------
# 3P EIS sampler in pure PyTorch (matches Marris/Liu `l2_invariant` for N=3).
# ---------------------------------------------------------------------------
def sample_eis_3p_torch(batch_size: int, T: int, generator: torch.Generator,
                        device: torch.device) -> torch.Tensor:
    """Return [B, 3, T, T, T] EIS-sampled payoffs.

    Mirrors `nfg_transformer.games.l2_invariant` for the N=3, action-set
    (T,T,T) case. For each player p, the payoff slab is:
      1. centered along axis p (player p's own action axis), and
      2. L2-scaled with unit_variance=True (divide by ||.|| / sqrt(T^N)).
    """
    G = torch.randn(batch_size, NUM_PLAYERS, T, T, T,
                    generator=generator, device=device)
    centered = []
    for p in range(NUM_PLAYERS):
        slab = G[:, p]
        offset = slab.mean(dim=p + 1, keepdim=True)
        centered.append(slab - offset)
    centered = torch.stack(centered, dim=1)
    flat = centered.view(batch_size, NUM_PLAYERS, -1)
    norms = flat.norm(dim=-1).clamp_min(1e-12)
    scale = norms / (T ** (NUM_PLAYERS / 2.0))
    scale = scale.view(batch_size, NUM_PLAYERS, 1, 1, 1)
    return centered / scale


# ---------------------------------------------------------------------------
# 3P Nash gap loss.
# ---------------------------------------------------------------------------
def nash_gap_3p_torch(s1: torch.Tensor, s2: torch.Tensor, s3: torch.Tensor,
                      A: torch.Tensor, B: torch.Tensor, C: torch.Tensor
                      ) -> torch.Tensor:
    u1 = torch.einsum('bi,bj,bk,bijk->b', s1, s2, s3, A)
    u2 = torch.einsum('bi,bj,bk,bijk->b', s1, s2, s3, B)
    u3 = torch.einsum('bi,bj,bk,bijk->b', s1, s2, s3, C)
    br1 = torch.einsum('bj,bk,bijk->bi', s2, s3, A).amax(dim=-1)
    br2 = torch.einsum('bi,bk,bijk->bj', s1, s3, B).amax(dim=-1)
    br3 = torch.einsum('bi,bj,bijk->bk', s1, s2, C).amax(dim=-1)
    return torch.relu(
        torch.maximum(torch.maximum(br1 - u1, br2 - u2), br3 - u3)
    )


def per_player_softmax_3p(action_logits: torch.Tensor, T: int):
    s1 = F.softmax(action_logits[:, :T], dim=-1)
    s2 = F.softmax(action_logits[:, T:2 * T], dim=-1)
    s3 = F.softmax(action_logits[:, 2 * T:3 * T], dim=-1)
    return s1, s2, s3


# ---------------------------------------------------------------------------
# Checkpoint save / resume / SIGTERM handler.
# ---------------------------------------------------------------------------
def _save_checkpoint(path: Path, model: torch.nn.Module,
                     optim: torch.optim.Optimizer, scheduler,
                     sampler_gen: torch.Generator, step: int,
                     args: argparse.Namespace, n_params: int) -> None:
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
        "method": f"nargnn_3p_{args.variant}",
        "method_family": "gnn",
        "variant": args.variant,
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
    if not params_path.exists():
        return 1, []
    print(f"Resuming from {params_path}", flush=True)
    ckpt = torch.load(params_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["params"])
    start_step = int(ckpt["step"]) + 1
    if "optim_state" in ckpt:
        optim.load_state_dict(ckpt["optim_state"])
    if "scheduler_state" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state"])
    if "sampler_gen_state" in ckpt:
        sampler_gen.set_state(ckpt["sampler_gen_state"].cpu())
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
            print(f"WARN: could not restore curves from {curves_path}: {e}", flush=True)
            curves = []
    print(f"Resumed at step {start_step} with {len(curves)} prior curve rows.", flush=True)
    return start_step, curves


def _install_sigterm_handler() -> None:
    def _h(signum, _frame):
        raise KeyboardInterrupt(f"signal {signum} received (likely SLURM timeout)")
    signal.signal(signal.SIGTERM, _h)


# ---------------------------------------------------------------------------
# Main training loop.
# ---------------------------------------------------------------------------
def main(args) -> None:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}  variant: {args.variant}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    model = build_model(variant=args.variant, hidden_dim=args.hidden,
                        heads=args.heads, dropout=args.dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"NARGNN 3P [{args.variant}]: D={args.hidden}, H={args.heads}, "
          f"embedding={args.hidden * args.heads}, steps={args.num_steps}, "
          f"params={n_params:,}")

    optim = torch.optim.AdamW(model.parameters(), lr=args.peak_lr, weight_decay=0.1)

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
    n_pl = int(test_blob.get('num_players', 2))
    if n_pl != NUM_PLAYERS:
        raise SystemExit(f"Test set num_players={n_pl} but this script is hardcoded N={NUM_PLAYERS}")
    n_test = test_payoffs_np.shape[0]
    print(f"Test set: {n_test} games, T={T}, N={n_pl}")
    test_payoffs_torch = torch.from_numpy(test_payoffs_np).to(device)

    @torch.no_grad()
    def evaluate():
        model.eval()
        gaps = []
        for s in range(0, n_test, args.eval_batch):
            e = min(s + args.eval_batch, n_test)
            chunk = test_payoffs_torch[s:e]
            action_logits_traj = model(chunk, args.num_steps)  # [B, 3T, K]
            action_logits_final = action_logits_traj[:, :, -1]  # [B, 3T]
            s1, s2, s3 = per_player_softmax_3p(action_logits_final, T)
            gap = nash_gap_3p_torch(s1, s2, s3,
                                    chunk[:, 0], chunk[:, 1], chunk[:, 2])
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
    base = (f"nargnn3p_{args.variant}_T{T}_D{args.hidden}_H{args.heads}"
            f"_K{args.num_steps}_s{args.seed}{tag}")
    params_path = results_dir / f"{base}_params.pt"
    curves_path = results_dir / f"{base}_curves.json"
    results_path = results_dir / f"{base}.json"

    wandb_run = None
    if args.wandb_project and not args.no_wandb:
        import wandb
        wandb_id = hashlib.md5(base.encode()).hexdigest()[:32]
        wandb_run = wandb.init(
            project=args.wandb_project,
            id=wandb_id,
            resume="allow",
            name=base,
            group=f"nargnn_3p_{args.variant}",
            tags=["nargnn_3p", args.variant, f"T{T}", f"seed{args.seed}"],
            reinit="finish_previous",
            config={
                "method": f"nargnn_3p_{args.variant}",
                "method_family": "gnn",
                "variant": args.variant,
                "num_players": NUM_PLAYERS,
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
                "run_tag": args.run_tag,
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

    try:
        for step in range(start_step, args.max_updates + 1):
            model.train()
            payoffs = sample_eis_3p_torch(args.batch_size, T, sampler_gen, device)

            optim.zero_grad()
            action_logits_traj = model(payoffs, args.num_steps)  # [B, 3T, K]

            gaps_per_step = []
            for k in range(args.num_steps):
                s1_k, s2_k, s3_k = per_player_softmax_3p(
                    action_logits_traj[:, :, k], T)
                gap_k = nash_gap_3p_torch(s1_k, s2_k, s3_k,
                                          payoffs[:, 0], payoffs[:, 1], payoffs[:, 2])
                gaps_per_step.append(gap_k.mean())

            final_loss = gaps_per_step[-1]
            if args.num_steps > 1 and args.intermediate_loss_weight > 0:
                intermediate_loss = torch.stack(gaps_per_step[:-1]).mean()
            else:
                intermediate_loss = torch.tensor(0.0, device=device)
            loss = (args.final_nash_gap_weight * final_loss
                    + args.intermediate_loss_weight * intermediate_loss)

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
                      f"| lr {scheduler.get_last_lr()[0]:.2e} "
                      f"| elapsed {time.time() - t0:.1f}s", flush=True)

            if step % args.eval_every == 0 or step == args.max_updates:
                metrics = evaluate()
                row = {"step": step, "train_loss": float(loss.item()),
                       "train_final_loss": float(final_loss.item()),
                       "train_intermediate_loss": float(intermediate_loss.item()),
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
    p.add_argument('--variant', type=str, default='cells',
                   choices=sorted(VARIANT_REGISTRY.keys()),
                   help='Graph representation: cells | triadic | hyperconv.')
    p.add_argument('--dim', type=int, required=True, help='T (per-player action-set size)')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--max-updates', type=int, default=200000)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--peak-lr', type=float, default=1e-4)
    p.add_argument('--warmup-steps', type=int, default=1000)
    p.add_argument('--eval-every', type=int, default=1000)
    p.add_argument('--eval-batch', type=int, default=256)
    p.add_argument('--log-every', type=int, default=100)
    p.add_argument('--hidden', type=int, default=32)
    p.add_argument('--heads', type=int, default=4)
    p.add_argument('--num-steps', type=int, default=30)
    p.add_argument('--dropout', type=float, default=0.0)
    p.add_argument('--intermediate-loss-weight', type=float, default=0.5,
                   help='Lambda_1 on intermediate Nash-gap loss.')
    p.add_argument('--final-nash-gap-weight', type=float, default=1.0,
                   help='Weight on the final-step Nash-gap (property) loss.')
    p.add_argument('--grad-clip', type=float, default=1.0)
    p.add_argument('--test-set-path', type=str, required=True)
    p.add_argument('--wandb-project', type=str, default='NAR-GT-3p')
    p.add_argument('--no-wandb', action='store_true')
    p.add_argument('--no-resume', action='store_true')
    p.add_argument('--results-dir', type=str, default='results/exp_nargnn_3p_eis')
    p.add_argument('--run-tag', type=str, default='')
    return p


if __name__ == '__main__':
    args = build_argparser().parse_args()
    main(args)
