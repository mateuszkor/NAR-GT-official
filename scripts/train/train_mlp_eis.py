"""Train MLP-family baselines on the EIS unified test setting.

Supports three published MLP variants from the baselines doc, all at a shared
size-matched architecture. Online Marris EIS sampling at training time, frozen
test set from data/eis/eis_T{T}_n10000_s0.npz at evaluation time. Step-based
training under the NfgTransformer recipe (AdamW + cosine schedule).

Variants (--variant flag):
  mlp21          : BN with affine, no clamp, squared NashGap loss, adapted solver at test time
  mlp23          : BN without affine, weights clamped to [0, 1], raw NashGap loss
  equivariant    : no BN, no clamp, raw NashGap loss, action-mean sort preprocessing

Usage:
    python scripts/train/train_mlp_eis.py \
        --variant mlp21 --dim 5 --hidden-width 720 --num-hidden-layers 5 \
        --max-updates 200000 --batch-size 32 --peak-lr 1e-4 --weight-decay 0.1 \
        --warmup-steps 1000 --eval-every 1000 --seed 42 \
        --test-set data/eis/eis_T5_n10000_s0.npz \
        --wandb-project NAR-GT-eis-matched

    Add --smoke for a 100-step sanity check with param-count guard.
"""

from __future__ import annotations

import argparse
import copy
import json
import signal
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

current_file = Path(__file__).resolve()
project_root = current_file.parent.parent.parent
sys.path.insert(0, str(project_root))

from src.models.nea import (
    NashApproximator,
    clamp_parameters_,
    nash_approx_from_strategies,
    logits_to_strategies,
    _nash_gap_nplayer,
)


PARAM_BAND_MIN = 1_500_000
PARAM_BAND_MAX = 2_500_000


VARIANTS = {
    "mlp21": {
        "use_batchnorm": True,
        "affine_batchnorm": True,
        "clamp_weights": False,
        "loss_type": "squared",
        "supports_adapt": True,
        "init_positive": False,
    },
    "mlp23": {
        "use_batchnorm": True,
        "affine_batchnorm": False,
        "clamp_weights": True,
        "loss_type": "raw",
        "supports_adapt": False,
        "init_positive": True,
    },
    "equivariant": {
        "use_batchnorm": False,
        "affine_batchnorm": False,
        "clamp_weights": False,
        "loss_type": "raw",
        "supports_adapt": False,
        "init_positive": False,
    },
}


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sample_eis_batch_np(rng: np.random.Generator, batch_size: int, T: int,
                         num_players: int = 2) -> np.ndarray:
    """Sample a batch of EIS games using numpy. Returns [B, N, T, ..., T] float32.

    For each player p, centre that player's payoff slab on player p's own
    action axis (so each row along that axis has mean 0), then rescale to
    Frobenius norm T^(N/2). Matches the Marris L2-invariant sampler used
    elsewhere in the project (NfgT, NARGNN 3P), which generalises the
    original 2P "Frobenius norm = T" scaling rule as `T^(N/2)`.

    For 2-player games, the centring axes are (1, 2) for players (0, 1)
    respectively, and the target Frobenius norm is T.
    """
    if num_players == 2:
        raw = rng.standard_normal(size=(batch_size, 2, T, T)).astype(np.float32)
        raw[:, 0] -= raw[:, 0].mean(axis=1, keepdims=True)
        raw[:, 1] -= raw[:, 1].mean(axis=2, keepdims=True)
        fnorm = np.linalg.norm(raw.reshape(batch_size, 2, -1), axis=-1, keepdims=True)
        fnorm = np.maximum(fnorm, 1e-12)
        scaled = raw.reshape(batch_size, 2, -1) * (T / fnorm)
        return scaled.reshape(batch_size, 2, T, T)

    # N-player path: sample [B, N, T, ..., T] then per-player centre + L2 scale.
    shape = (batch_size, num_players) + (T,) * num_players
    raw = rng.standard_normal(size=shape).astype(np.float32)
    for p in range(num_players):
        # Centre player p's payoff slab on player p's own action axis.
        # Inside raw[:, p] (shape [B, T, T, ..., T]) player p's own axis is `1 + p`.
        raw[:, p] -= raw[:, p].mean(axis=1 + p, keepdims=True)
    # Per-player Frobenius scaling: unit-variance EIS convention is T^(N/2)
    # (i.e. ||G_p||_2 == sqrt(|joint_action_space|)).
    target_norm = T ** (num_players / 2.0)
    flat = raw.reshape(batch_size, num_players, -1)
    fnorm = np.linalg.norm(flat, axis=-1, keepdims=True)
    fnorm = np.maximum(fnorm, 1e-12)
    scaled = flat * (target_norm / fnorm)
    return scaled.reshape(shape)


def load_test_set(path: Path) -> tuple[np.ndarray, dict]:
    blob = np.load(path, allow_pickle=False)
    payoffs = np.asarray(blob["payoffs"], dtype=np.float32)
    # Some older 2P test sets omit num_players; infer it from the payoff tensor.
    if "num_players" in blob.files:
        num_players = int(blob["num_players"])
    else:
        num_players = int(payoffs.shape[1])
    meta = {
        "T": int(blob["T"]),
        "num_players": num_players,
        "n_games": int(blob["n_games"]),
        "seed": int(blob["seed"]),
        "distribution": str(blob["distribution"]),
    }
    return payoffs, meta


def equivariant_sort_payoffs(payoffs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """2P sort: actions per player by descending mean payoff.

    Returns (sorted_payoffs, perm_p1, perm_p2). For N-player use
    `equivariant_sort_payoffs_nplayer`.
    """
    G1 = payoffs[:, 0]
    G2 = payoffs[:, 1]
    mean_p1 = G1.mean(dim=2)  # [B, T] mean over P2's action of player 1's payoff
    mean_p2 = G2.mean(dim=1)  # [B, T] mean over P1's action of player 2's payoff

    perm_p1 = torch.argsort(mean_p1, dim=-1, descending=True)
    perm_p2 = torch.argsort(mean_p2, dim=-1, descending=True)

    B, T = mean_p1.shape
    arange_B = torch.arange(B, device=payoffs.device).unsqueeze(1)

    # Permute rows and columns of G1
    G1_sorted = G1[arange_B, perm_p1][..., :]  # permute rows
    # Need to permute columns too: G1_sorted[b, i, j] = G1[b, perm_p1[b, i], perm_p2[b, j]]
    B_idx = torch.arange(B, device=payoffs.device).view(B, 1, 1)
    p1_idx = perm_p1.view(B, T, 1).expand(B, T, T)
    p2_idx = perm_p2.view(B, 1, T).expand(B, T, T)
    G1_sorted = G1[B_idx, p1_idx, p2_idx]
    G2_sorted = G2[B_idx, p1_idx, p2_idx]

    payoffs_sorted = torch.stack([G1_sorted, G2_sorted], dim=1)
    return payoffs_sorted, perm_p1, perm_p2


def equivariant_sort_payoffs_nplayer(payoffs: torch.Tensor
                                     ) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """N-player generalisation of equivariant_sort_payoffs.

    For each player p, sort that player's actions by descending mean of
    player p's own payoff slab over the other N-1 players' joint actions.
    Then apply all N permutations to all N payoff slabs.

    payoffs: [B, N, T, T, ..., T] with N copies of T after the player axis.
    Returns:
      sorted_payoffs: same shape as payoffs, permuted.
      perms: list of N tensors, each [B, T] — the argsort indices for player p.

    At N=2 this is structurally equivalent to `equivariant_sort_payoffs`:
    same per-player sort criterion and same permutation construction.
    """
    B = payoffs.shape[0]
    N = payoffs.shape[1]
    T = payoffs.shape[2]

    perms = []
    for p in range(N):
        slab = payoffs[:, p]  # [B, T, T, ..., T] (N action axes)
        # Average over all action axes except player p's own (axis 1+p inside `slab`
        # uses dim index `1 + p` once we account for the batch axis).
        mean_dims = tuple(1 + q for q in range(N) if q != p)
        mean_p = slab.mean(dim=mean_dims)  # [B, T] indexed by player p's action
        perms.append(torch.argsort(mean_p, dim=-1, descending=True))

    # Build broadcasted index tensors for one advanced-index gather across all N axes.
    B_idx_shape = (B,) + (1,) * N
    B_idx = torch.arange(B, device=payoffs.device).view(*B_idx_shape)
    axis_indices = [B_idx]
    for axis in range(N):
        view_shape = [B] + [1] * N
        view_shape[1 + axis] = T
        axis_indices.append(perms[axis].view(view_shape))

    sorted_slabs = []
    for q in range(N):
        slab = payoffs[:, q]  # [B, T, T, ..., T]
        sorted_slabs.append(slab[tuple(axis_indices)])
    sorted_payoffs = torch.stack(sorted_slabs, dim=1)
    return sorted_payoffs, perms


def un_permute_strategies(p1: torch.Tensor, p2: torch.Tensor, perm_p1: torch.Tensor, perm_p2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Map sorted-action strategies back to original action labels (2P only).

    For N-player use `un_permute_strategies_nplayer`.
    """
    B, T = p1.shape
    p1_orig = torch.zeros_like(p1)
    p2_orig = torch.zeros_like(p2)
    p1_orig.scatter_(1, perm_p1, p1)
    p2_orig.scatter_(1, perm_p2, p2)
    return p1_orig, p2_orig


def un_permute_strategies_nplayer(strategies: Sequence[torch.Tensor],
                                   perms: Sequence[torch.Tensor]
                                   ) -> tuple[torch.Tensor, ...]:
    """N-player un-permutation: scatter each sorted strategy back to original action labels."""
    out = []
    for s, perm in zip(strategies, perms):
        s_orig = torch.zeros_like(s)
        s_orig.scatter_(1, perm, s)
        out.append(s_orig)
    return tuple(out)


def forward_with_strategies(
    model: nn.Module,
    payoffs: torch.Tensor,
    dim: int,
    equivariant_sort: bool,
    num_players: int = 2,
) -> tuple[torch.Tensor, ...]:
    """Run the model on a batch of payoffs and return per-player marginals.

    payoffs : [B, N, T, T, ..., T] (N copies of T after the player axis).
    Returns : a length-N tuple of [B, T] strategy tensors, in original
              (unsorted) action ordering.

    `num_players=2` returns `(p1, p2)`.
    """
    B = payoffs.shape[0]

    if equivariant_sort:
        if num_players == 2:
            sorted_payoffs, perm_p1, perm_p2 = equivariant_sort_payoffs(payoffs)
            x = sorted_payoffs.reshape(B, -1)
            logits = model(x)
            p1, p2 = logits_to_strategies(logits, dim, num_players=2)
            p1, p2 = un_permute_strategies(p1, p2, perm_p1, perm_p2)
            return p1, p2
        sorted_payoffs, perms = equivariant_sort_payoffs_nplayer(payoffs)
        x = sorted_payoffs.reshape(B, -1)
        logits = model(x)
        sorted_strategies = logits_to_strategies(logits, dim, num_players=num_players)
        return un_permute_strategies_nplayer(sorted_strategies, perms)
    else:
        x = payoffs.reshape(B, -1)
        logits = model(x)
        return logits_to_strategies(logits, dim, num_players=num_players)


def compute_loss_and_metrics(
    strategies: Sequence[torch.Tensor],
    payoffs: torch.Tensor,
    loss_type: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute training loss and per-game raw NashGap for N-player games.

    strategies : sequence of N [B, T] tensors.
    payoffs    : [B, N, T, T, ..., T] payoff tensor.

    At N=2 this delegates to `nash_approx_from_strategies`.
    """
    N = len(strategies)
    if N == 2:
        nash_apr, _, _ = nash_approx_from_strategies(
            strategies[0], strategies[1], payoffs[:, 0], payoffs[:, 1],
        )
    else:
        per_player_payoffs = [payoffs[:, p] for p in range(N)]
        nash_apr, _, _ = _nash_gap_nplayer(list(strategies), per_player_payoffs)

    if loss_type == "squared":
        loss = nash_apr.square().mean()
    elif loss_type == "raw":
        loss = nash_apr.mean()
    else:
        raise ValueError(f"Unknown loss_type: {loss_type}")
    return loss, nash_apr


def evaluate_on_test_set(
    model: nn.Module,
    test_payoffs: np.ndarray,
    device: torch.device,
    dim: int,
    equivariant_sort: bool,
    eval_batch: int = 256,
    num_players: int = 2,
) -> dict[str, float]:
    """Compute mean / median / p95 / max raw NashGap on the test set.

    `num_players=2` uses the bimatrix evaluation path.
    """
    model.eval()
    n = test_payoffs.shape[0]
    gaps = []
    with torch.no_grad():
        for s in range(0, n, eval_batch):
            e = min(s + eval_batch, n)
            chunk = torch.from_numpy(test_payoffs[s:e]).to(device)
            strategies = forward_with_strategies(model, chunk, dim, equivariant_sort,
                                                  num_players=num_players)
            if num_players == 2:
                nash_apr, _, _ = nash_approx_from_strategies(
                    strategies[0], strategies[1], chunk[:, 0], chunk[:, 1],
                )
            else:
                per_player_payoffs = [chunk[:, p] for p in range(num_players)]
                nash_apr, _, _ = _nash_gap_nplayer(list(strategies), per_player_payoffs)
            gaps.extend(nash_apr.cpu().tolist())
    arr = np.array(gaps, dtype=np.float64)
    return {
        "nash_gap_mean": float(arr.mean()),
        "nash_gap_median": float(np.median(arr)),
        "nash_gap_p95": float(np.quantile(arr, 0.95)),
        "nash_gap_max": float(arr.max()),
    }


def build_model(args, variant_cfg: dict) -> NashApproximator:
    return NashApproximator(
        dim=args.dim,
        hidden_channels=args.hidden_width,
        num_layers=args.num_hidden_layers,
        use_batchnorm=variant_cfg["use_batchnorm"],
        affine_batchnorm=variant_cfg["affine_batchnorm"],
        init_positive=variant_cfg["init_positive"],
        num_players=getattr(args, "num_players", 2),
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def check_param_band(n_params: int, lo: int, hi: int, label: str) -> None:
    if not (lo <= n_params <= hi):
        raise SystemExit(
            f"\nFAIL: {label} parameter count {n_params:,} is outside the locked band "
            f"[{lo:,}, {hi:,}]. Adjust --hidden-width / --num-hidden-layers."
        )
    print(f"PASS: {label} parameter count {n_params:,} is within [{lo:,}, {hi:,}]")


def build_optimiser_and_scheduler(model: nn.Module, args) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
    optim = torch.optim.AdamW(model.parameters(), lr=args.peak_lr, weight_decay=args.weight_decay)

    total = args.max_updates
    warmup = args.warmup_steps
    end_factor = 1e-2

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step) / max(1, warmup)
        progress = (step - warmup) / max(1, total - warmup)
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1 + np.cos(np.pi * progress))
        return end_factor + (1.0 - end_factor) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda)
    return optim, scheduler


def _save_mlp_checkpoint(
    params_path: Path,
    model: nn.Module,
    step: int,
    args,
    n_params: int,
    variant_cfg: dict,
    optim=None,
    scheduler=None,
    rng_state=None,
) -> None:
    """Atomic save of MLP state_dict (+ optimiser/scheduler/RNG state)
    + sidecar config.json.

    state_dict goes to `{params_path}`; config goes to `{params_path}.config.json`.
    Both writes use a tmp + rename pattern so a SIGTERM mid-write leaves the
    previous checkpoint intact. The sidecar carries enough information to
    reconstruct the model in `eval_on_eis_games.py` without re-supplying CLI flags.

    When `optim`, `scheduler`, `rng_state` are supplied (the common case from
    periodic saves), the checkpoint supports full resume via `_try_resume` —
    a SLURM TIMEOUT can be recovered by re-running the same command. Older
    format checkpoints (params only) cannot be resumed.
    """
    state = {
        "format_version": 2,
        "params": model.state_dict(),
        "step": step,
    }
    if optim is not None:
        state["optim_state"] = optim.state_dict()
    if scheduler is not None:
        state["scheduler_state"] = scheduler.state_dict()
    if rng_state is not None:
        state["numpy_rng_state"] = rng_state
    state["torch_rng_state"] = torch.get_rng_state()
    if torch.cuda.is_available():
        state["cuda_rng_state"] = torch.cuda.get_rng_state_all()

    tmp = params_path.with_suffix(params_path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(state, f)
    tmp.replace(params_path)

    config_path = params_path.with_suffix(".config.json")
    config = {
        "method": args.variant,
        "method_family": "mlp",
        "checkpoint_path": params_path.name,
        "step": step,
        "n_params": n_params,
        "args": vars(args),
        "variant_cfg": variant_cfg,
    }
    config_tmp = config_path.with_suffix(".json.tmp")
    with open(config_tmp, "w") as f:
        json.dump(config, f, indent=2)
    config_tmp.replace(config_path)


def _try_resume_mlp(params_path: Path, curves_path: Path, model: nn.Module,
                    optim: torch.optim.Optimizer, scheduler, device: torch.device):
    """Load a resumable checkpoint if present.

    Mutates `model`, `optim`, `scheduler` in-place. Returns either None or
    (step, rng_state, curves). Caller should restore the numpy rng state into
    its own np.random.Generator after this returns.
    """
    if not params_path.exists():
        return None
    ckpt = torch.load(params_path, map_location=device, weights_only=False)
    if ckpt.get("format_version", 1) < 2:
        print(f"WARN: checkpoint {params_path} is in old format (params only); "
              f"cannot resume — starting fresh.", flush=True)
        return None
    if "optim_state" not in ckpt or "scheduler_state" not in ckpt:
        print(f"WARN: checkpoint {params_path} missing resume fields — starting fresh.",
              flush=True)
        return None

    step = int(ckpt["step"])
    print(f"Resuming from {params_path} at step {step}", flush=True)

    model.load_state_dict(ckpt["params"])
    optim.load_state_dict(ckpt["optim_state"])
    scheduler.load_state_dict(ckpt["scheduler_state"])
    if "torch_rng_state" in ckpt:
        torch.set_rng_state(ckpt["torch_rng_state"].cpu())
    if ("cuda_rng_state" in ckpt and ckpt["cuda_rng_state"] is not None
            and torch.cuda.is_available()):
        torch.cuda.set_rng_state_all([s.cpu() for s in ckpt["cuda_rng_state"]])
    rng_state = ckpt.get("numpy_rng_state")

    curves = []
    if curves_path.exists():
        try:
            with open(curves_path) as f:
                blob = json.load(f)
                curves = blob.get("curves", [])
        except Exception as exc:
            print(f"WARN: could not reload curves from {curves_path}: {exc}", flush=True)
            curves = []

    return step, rng_state, curves


def _install_sigterm_handler() -> None:
    """Convert SIGTERM (SLURM pre-kill signal) into a KeyboardInterrupt so the
    training loop falls through to the finally / except block and the last
    periodic checkpoint becomes the recoverable state."""
    def _handler(signum, _frame):
        raise KeyboardInterrupt(f"signal {signum} received (likely SLURM timeout)")
    signal.signal(signal.SIGTERM, _handler)


def main(args) -> None:
    variant_cfg = VARIANTS[args.variant]
    equivariant_sort = (args.variant == "equivariant")

    print(f"=== Train MLP-EIS | variant={args.variant} | seed={args.seed} ===")
    print(f"  arch: {args.num_hidden_layers}L x {args.hidden_width}, BN={variant_cfg['use_batchnorm']} "
          f"affine={variant_cfg['affine_batchnorm']}, clamp={variant_cfg['clamp_weights']}, "
          f"loss={variant_cfg['loss_type']}, sort={equivariant_sort}")

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  device: {device}")

    model = build_model(args, variant_cfg).to(device)
    n_params = count_parameters(model)
    check_param_band(n_params, args.param_band_min, args.param_band_max, f"{args.variant}")

    test_payoffs, meta = load_test_set(Path(args.test_set))
    num_players = getattr(args, "num_players", 2)
    print(f"  test set: {meta['n_games']} games, T={meta['T']}, N={meta['num_players']}, "
          f"dist={meta['distribution']}")
    if meta["T"] != args.dim:
        raise SystemExit(f"test-set T={meta['T']} but --dim={args.dim}")
    if meta["num_players"] != num_players:
        raise SystemExit(
            f"test-set num_players={meta['num_players']} but --num-players={num_players}. "
            f"Generate a matching testset via scripts/data/generate_eis_testsets.py."
        )
    if equivariant_sort and num_players != 2 and not getattr(args, "allow_experimental_equivariant", False):
        raise SystemExit(
            "--variant=equivariant with --num-players>2 uses an N-player generalisation "
            "of the row/column sort. Equivariance properties for N>2 have not been formally "
            "verified. Pass --allow-experimental-equivariant to override."
        )

    if args.smoke:
        n_steps = 100
        eval_every = 50
        test_subset = test_payoffs[:256]
        print(f"  SMOKE MODE: {n_steps} steps, {test_subset.shape[0]} test games")
    else:
        n_steps = args.max_updates
        eval_every = args.eval_every
        test_subset = test_payoffs

    optim, scheduler = build_optimiser_and_scheduler(model, args)
    rng = np.random.default_rng(args.seed + 1)

    if num_players == 2:
        size_tag = f"T{args.dim}"
    else:
        size_tag = "T" + "x".join([str(args.dim)] * num_players)

    wandb_run = None
    if args.wandb_project and not args.no_wandb:
        import wandb
        tag_suffix = f"_{args.run_tag}" if args.run_tag else ""
        run_name = f"{args.variant}_eis_{size_tag}_h{args.hidden_width}L{args.num_hidden_layers}_s{args.seed}{tag_suffix}"
        if args.smoke:
            run_name = "smoke_" + run_name
        wandb_run = wandb.init(
            project=args.wandb_project,
            name=run_name,
            group=f"{args.variant}",
            job_type="training" if not args.smoke else "smoke",
            tags=[args.variant, "eis", f"T{args.dim}", f"seed{args.seed}"],
            reinit="finish_previous",
            config={
                "method": args.variant,
                "method_family": "mlp",
                "distribution": "eis",
                "T": args.dim,
                "num_players": num_players,
                "seed": args.seed,
                "n_params": n_params,
                "hidden_width": args.hidden_width,
                "num_hidden_layers": args.num_hidden_layers,
                "use_batchnorm": variant_cfg["use_batchnorm"],
                "affine_batchnorm": variant_cfg["affine_batchnorm"],
                "clamp_weights": variant_cfg["clamp_weights"],
                "loss_type": variant_cfg["loss_type"],
                "equivariant_sort": equivariant_sort,
                "max_updates": n_steps,
                "batch_size": args.batch_size,
                "peak_lr": args.peak_lr,
                "weight_decay": args.weight_decay,
                "warmup_steps": args.warmup_steps,
                "smoke": args.smoke,
            },
        )

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    tag_suffix = f"_{args.run_tag}" if args.run_tag else ""
    base = f"{args.variant}_eis_{size_tag}_s{args.seed}{tag_suffix}"
    if args.smoke:
        base = "smoke_" + base
    curves_path = results_dir / f"{base}_curves.json"
    results_path = results_dir / f"{base}.json"
    params_path = results_dir / f"{base}_params.pt"

    start_step = 0
    curves = []

    if not getattr(args, "no_resume", False):
        resume_data = _try_resume_mlp(params_path, curves_path, model, optim, scheduler, device)
        if resume_data is not None:
            start_step, rng_state, curves = resume_data
            if rng_state is not None:
                try:
                    rng.bit_generator.state = rng_state
                except Exception as exc:
                    print(f"WARN: could not restore numpy RNG state ({exc}); "
                          f"using fresh seed.", flush=True)
            print(f"  resumed: step={start_step}, curves={len(curves)} entries", flush=True)

    t0 = time.time()
    step = start_step

    _install_sigterm_handler()

    num_players = getattr(args, "num_players", 2)
    try:
        for step in range(start_step + 1, n_steps + 1):
            model.train()
            payoffs_np = sample_eis_batch_np(rng, args.batch_size, args.dim, num_players)
            payoffs = torch.from_numpy(payoffs_np).to(device)

            strategies = forward_with_strategies(
                model, payoffs, args.dim, equivariant_sort, num_players=num_players,
            )
            loss, _ = compute_loss_and_metrics(strategies, payoffs, variant_cfg["loss_type"])

            optim.zero_grad()
            loss.backward()
            optim.step()
            scheduler.step()

            if variant_cfg["clamp_weights"]:
                clamp_parameters_(model, 0.0, 1.0)

            if not torch.isfinite(loss):
                msg = f"FAIL: non-finite loss at step {step}: {loss.item()}"
                if wandb_run is not None:
                    wandb_run.log({"error": msg})
                raise SystemExit(msg)

            if step == 1 or step % args.log_every == 0 or step == n_steps:
                print(f"  step {step:6d} | train loss {loss.item():.6e} | "
                      f"lr {scheduler.get_last_lr()[0]:.2e} | elapsed {time.time()-t0:.1f}s", flush=True)

            if step % eval_every == 0 or step == n_steps:
                metrics = evaluate_on_test_set(
                    model, test_subset, device, args.dim, equivariant_sort,
                    args.eval_batch, num_players=num_players,
                )
                row = {"step": step, "train_loss": float(loss.item()), "elapsed_sec": time.time() - t0, **metrics}
                curves.append(row)
                print(f"  step {step:6d} | TEST mean {metrics['nash_gap_mean']:.6e} | "
                      f"worst {metrics['nash_gap_max']:.6e}", flush=True)

                if wandb_run is not None:
                    wandb_run.log({
                        "train/loss": float(loss.item()),
                        "lr": scheduler.get_last_lr()[0],
                        "test/nash_gap_mean": metrics["nash_gap_mean"],
                        "test/nash_gap_median": metrics["nash_gap_median"],
                        "test/nash_gap_p95": metrics["nash_gap_p95"],
                        "test/nash_gap_worst": metrics["nash_gap_max"],
                    }, step=step)

                with open(curves_path, "w") as f:
                    json.dump({"config": vars(args), "n_params": n_params, "curves": curves}, f, indent=2)
                _save_mlp_checkpoint(params_path, model, step, args, n_params, variant_cfg, optim=optim, scheduler=scheduler, rng_state=rng.bit_generator.state)

        final = curves[-1] if curves else {}
        summary = {
            "method": args.variant,
            "config": vars(args),
            "n_params": n_params,
            "test_set_meta": meta,
            "final": final,
            "curves": curves,
        }
        with open(results_path, "w") as f:
            json.dump(summary, f, indent=2)
        _save_mlp_checkpoint(params_path, model, step, args, n_params, variant_cfg, optim=optim, scheduler=scheduler, rng_state=rng.bit_generator.state)
        print(f"Saved final params: {params_path}")

        if args.smoke:
            gap_mean = final.get("nash_gap_mean", float("nan"))
            if not np.isfinite(gap_mean) or gap_mean <= 0 or gap_mean > 5.0:
                raise SystemExit(f"FAIL: smoke final mean NashGap {gap_mean} is not in (0, 5]")
            print(f"\nSMOKE PASS: {args.variant} | params {n_params:,} | final mean NashGap {gap_mean:.4e}")
        else:
            print(f"\nDONE: results saved to {results_path}")
    except KeyboardInterrupt as exc:
        print(f"Interrupted at step {step}: {exc}", flush=True)
        if step > 0:
            try:
                _save_mlp_checkpoint(params_path, model, step, args, n_params, variant_cfg, optim=optim, scheduler=scheduler, rng_state=rng.bit_generator.state)
                print(f"Defensive checkpoint saved: {params_path} (step {step})", flush=True)
            except Exception as save_exc:
                print(f"WARN: defensive checkpoint failed: {save_exc}", flush=True)
        raise
    finally:
        if wandb_run is not None:
            wandb_run.finish()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--variant", type=str, required=True, choices=list(VARIANTS.keys()))
    p.add_argument("--dim", type=int, default=5,
                   help="T (per-player action-set size). All players have the same number of actions.")
    p.add_argument("--num-players", type=int, default=2,
                   help="N (number of players). Default 2 is the bimatrix setting. "
                        "N>2 requires a matching N-player EIS test set generated via "
                        "scripts/data/generate_eis_testsets.py --num-players N.")
    p.add_argument("--allow-experimental-equivariant", action="store_true",
                   help="Permit --variant=equivariant with --num-players>2. The N-player "
                        "row/column sort generalisation is implemented but its equivariance "
                        "properties for N>2 have not been formally validated.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--hidden-width", type=int, default=720)
    p.add_argument("--num-hidden-layers", type=int, default=5)
    p.add_argument("--max-updates", type=int, default=200000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--run-tag", type=str, default="",
                   help="Optional suffix appended to wandb run name and on-disk result filenames.")
    p.add_argument("--peak-lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--warmup-steps", type=int, default=1000)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--eval-batch", type=int, default=256)
    p.add_argument("--test-set", type=str, required=True)
    p.add_argument("--results-dir", type=str, default="results/exp_v50_eis_matched")
    p.add_argument("--wandb-project", type=str, default="NAR-GT-eis-matched")
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--no-resume", action="store_true",
                   help="Force a fresh start. Ignores any existing checkpoint at params_path. "
                        "Without this flag, training resumes from the latest checkpoint if one "
                        "exists (saves model + optim + scheduler + RNG states + step). Useful "
                        "for SLURM TIMEOUT recovery — just re-run the same sbatch command.")
    p.add_argument("--param-band-min", type=int, default=PARAM_BAND_MIN)
    p.add_argument("--param-band-max", type=int, default=PARAM_BAND_MAX)
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
