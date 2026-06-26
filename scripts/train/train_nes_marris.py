"""
Train NES (Neural Equilibrium Solver, Marris et al. 2022) on Learning-Compute
distributions.

Implementation follows Liu et al. (ICLR 2024) Appendix B.1 description since
the original Marris 2022 code is not available to us. Bimatrix only.

Same JAX env as train_nfg_transformer.py: activate venv-nfgt first.

Usage:
    source venv-nfgt/bin/activate
    python scripts/train/train_nes_marris.py \
        --game-type uniform --dim 5 \
        --max-updates 20000 --batch-size 32 \
        --test-samples 10000 --seed 42 \
        --results-dir results/exp_v44_nes_marris
"""

from __future__ import annotations

import argparse
import json
import pickle
import signal
import sys
import time
from pathlib import Path

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
import optax

current_file = Path(__file__).resolve()
project_root = current_file.parent.parent.parent
sys.path.insert(0, str(project_root))

from src.baselines.nes import NES
from nfg_transformer import games as nfgt_games


def sample_uniform_batch(rng: np.random.Generator, batch_size: int, dim: int) -> np.ndarray:
    A = rng.uniform(0.0, 1.0, size=(batch_size, dim, dim)).astype(np.float32)
    B = rng.uniform(0.0, 1.0, size=(batch_size, dim, dim)).astype(np.float32)
    return np.stack([A, B], axis=1)


def sample_gaussian_batch(
    rng: np.random.Generator, batch_size: int, dim: int,
    mean_low: float = 0.0, mean_high: float = 1.0, std: float = 1.0,
) -> np.ndarray:
    means = rng.uniform(mean_low, mean_high, size=(batch_size,))
    payoffs = np.empty((batch_size, 2, dim, dim), dtype=np.float32)
    for b in range(batch_size):
        A = rng.normal(means[b], std, size=(dim, dim))
        B = rng.normal(means[b], std, size=(dim, dim))
        lo = float(min(A.min(), B.min()))
        hi = float(max(A.max(), B.max()))
        if hi - lo < 1e-12:
            payoffs[b, 0] = 0.0
            payoffs[b, 1] = 0.0
        else:
            payoffs[b, 0] = (A - lo) / (hi - lo)
            payoffs[b, 1] = (B - lo) / (hi - lo)
    return payoffs


_marris_jit_cache: dict = {}


def _marris_jitter(dim: int, num_players: int = 2):
    key = (int(dim), int(num_players))
    if key in _marris_jit_cache:
        return _marris_jit_cache[key]

    shape = (dim,) * num_players

    def _one(seed):
        payoffs, mask = nfgt_games.l2_invariant(seed, shape)
        return payoffs

    _batched = jax.jit(jax.vmap(_one))
    _marris_jit_cache[key] = _batched
    return _batched


def sample_marris_eis(jax_key, batch_size: int, dim: int, num_players: int = 2):
    keys = jax.random.split(jax_key, batch_size)
    return _marris_jitter(dim, num_players)(keys)


def sample_batch(args, rng, batch_size):
    num_players = getattr(args, "num_players", 2)
    if args.game_type == "uniform":
        if num_players != 2:
            raise ValueError("--game-type=uniform only supports 2 players.")
        return jnp.asarray(sample_uniform_batch(rng, batch_size, args.dim))
    if args.game_type == "gaussian":
        if num_players != 2:
            raise ValueError("--game-type=gaussian only supports 2 players.")
        return jnp.asarray(sample_gaussian_batch(rng, batch_size, args.dim,
                                                 mean_low=args.gaussian_mean_low,
                                                 mean_high=args.gaussian_mean_high,
                                                 std=args.gaussian_std))
    if args.game_type == "marris_eis":
        seed = int(rng.integers(0, 2**31 - 1))
        return sample_marris_eis(jax.random.PRNGKey(seed), batch_size, args.dim, num_players)
    raise ValueError(f"Unknown game-type: {args.game_type}")


def build_test_set(args):
    if args.test_set_path:
        blob = np.load(Path(args.test_set_path))
        payoffs_np = np.asarray(blob["payoffs"], dtype=np.float32)
        if args.test_samples and args.test_samples != payoffs_np.shape[0]:
            payoffs_np = payoffs_np[: args.test_samples]
        return jnp.asarray(payoffs_np)
    rng = np.random.default_rng(np.random.SeedSequence([args.seed, 2, 0]))
    if args.game_type == "uniform":
        return jnp.asarray(sample_uniform_batch(rng, args.test_samples, args.dim))
    if args.game_type == "gaussian":
        return jnp.asarray(sample_gaussian_batch(rng, args.test_samples, args.dim,
                                                  mean_low=args.gaussian_mean_low,
                                                  mean_high=args.gaussian_mean_high,
                                                  std=args.gaussian_std))
    if args.game_type == "marris_eis":
        jax_key = jax.random.PRNGKey(args.seed * 7919 + 31)
        return sample_marris_eis(jax_key, args.test_samples, args.dim,
                                 getattr(args, "num_players", 2))
    raise ValueError(f"Unknown game-type: {args.game_type}")


def nash_gap_jax(p1, p2, A, B):
    """2-player NashConv."""
    u1 = jnp.einsum("bi,bij,bj->b", p1, A, p2)
    br1 = jnp.max(jnp.einsum("bij,bj->bi", A, p2), axis=-1)
    u2 = jnp.einsum("bi,bij,bj->b", p1, B, p2)
    br2 = jnp.max(jnp.einsum("bi,bij->bj", p1, B), axis=-1)
    return jnp.maximum(jnp.maximum(br1 - u1, br2 - u2), 0.0)


def nash_gap_jax_nplayer(marginals, payoffs):
    """N-player NashConv via einsum over joint-action axes.

    marginals: list of N arrays, each [B, T] (player p's mixed strategy).
    payoffs:   [B, N, T, ..., T] (N copies of T after the player axis).
    Returns [B] = max_p (BR_p_utility - u_p), clamped >= 0.

    At N=2 this is numerically equivalent to nash_gap_jax under the same convention.
    """
    N = len(marginals)
    axis_names = [chr(ord('i') + q) for q in range(N)]
    payoff_sub = 'b' + ''.join(axis_names)
    marg_subs = ','.join('b' + a for a in axis_names)
    gains = []
    for p in range(N):
        u_p = jnp.einsum(f'{payoff_sub},{marg_subs}->b', payoffs[:, p], *marginals)
        other = [marginals[q] for q in range(N) if q != p]
        other_subs = ','.join('b' + axis_names[q] for q in range(N) if q != p)
        out_sub = 'b' + axis_names[p]
        br_per_action = jnp.einsum(
            f'{payoff_sub},{other_subs}->{out_sub}', payoffs[:, p], *other)
        br_p = jnp.max(br_per_action, axis=-1)
        gains.append(jnp.maximum(br_p - u_p, 0.0))
    return jnp.max(jnp.stack(gains, axis=-1), axis=-1)


def make_model(args):
    num_players = getattr(args, "num_players", 2)

    def _forward(payoffs):
        return NES(
            num_p2p_layers=args.num_p2p_layers,
            num_d2d_layers=args.num_d2d_layers,
            p2p_channels=args.p2p_channels,
            dual_channels=args.dual_channels,
            cell_embed=args.cell_embed,
            use_batchnorm=args.use_batchnorm,
            output_softplus=args.output_softplus,
            player_axis=args.player_axis,
            num_players=num_players,
        )(payoffs)

    def _loss_fn(payoffs):
        logits = _forward(payoffs)  # [B, N, T]
        if num_players == 2:
            p1 = jax.nn.softmax(logits[:, 0, :], axis=-1)
            p2 = jax.nn.softmax(logits[:, 1, :], axis=-1)
            gaps = nash_gap_jax(p1, p2, payoffs[:, 0], payoffs[:, 1])
        else:
            marginals = [jax.nn.softmax(logits[:, p, :], axis=-1) for p in range(num_players)]
            gaps = nash_gap_jax_nplayer(marginals, payoffs)
        return jnp.mean(gaps), gaps

    init = hk.transform(_loss_fn).init

    @jax.jit
    def evaluate(params, key, payoffs):
        return hk.transform(_loss_fn).apply(params, key, payoffs)

    return init, evaluate


def build_optimiser(args, total_steps):
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=args.peak_lr,
        warmup_steps=args.warmup_steps,
        decay_steps=total_steps,
        end_value=args.peak_lr * 1e-2,
        exponent=1.0,
    )
    if args.optimiser == "adam":
        core = optax.adam(schedule)
    elif args.optimiser == "adamw":
        core = optax.adamw(schedule, weight_decay=args.weight_decay)
    else:
        raise ValueError(f"Unknown optimiser {args.optimiser}; choose adam or adamw")
    if args.grad_clip > 0:
        return optax.chain(optax.adaptive_grad_clip(args.grad_clip), core)
    return core


def _save_nes_checkpoint(
    params_path: Path,
    params,
    step: int,
    args,
    n_params: int,
    opt_state=None,
    train_key=None,
    eval_key=None,
    rng_state=None,
) -> None:
    """Atomic save of haiku params (+ optimiser/RNG state) + sidecar config.json.

    Mirrors the NfgTransformer / MLP-EIS checkpoint convention so the unified
    `eval_on_eis_games.py` can reconstruct the NES model from the sidecar
    without re-supplying CLI flags.

    When `opt_state`, `train_key`, `eval_key`, `rng_state` are supplied (the
    common case from periodic saves), the checkpoint supports full resume via
    `_try_resume` — a SLURM TIMEOUT can be recovered by re-running the same
    command. Older-format checkpoints (params only) cannot be resumed.
    """
    np_params = jax.tree_util.tree_map(lambda x: np.asarray(x), params)
    state = {
        "format_version": 2,
        "params": np_params,
        "step": step,
    }
    if opt_state is not None:
        state["opt_state"] = jax.tree_util.tree_map(lambda x: np.asarray(x), opt_state)
    if train_key is not None:
        state["train_key"] = np.asarray(train_key)
    if eval_key is not None:
        state["eval_key"] = np.asarray(eval_key)
    if rng_state is not None:
        state["rng_state"] = rng_state

    tmp = params_path.with_suffix(params_path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(state, f)
    tmp.replace(params_path)

    config_path = params_path.with_suffix(".config.json")
    config = {
        "method": "nes",
        "method_family": "equivariant",
        "checkpoint_path": params_path.name,
        "step": step,
        "n_params": n_params,
        "args": vars(args),
    }
    config_tmp = config_path.with_suffix(".json.tmp")
    with open(config_tmp, "w") as f:
        json.dump(config, f, indent=2)
    config_tmp.replace(config_path)


def _try_resume(params_path: Path, curves_path: Path):
    """Load a resumable checkpoint if present. Returns either None or
    (step, params, opt_state, train_key, eval_key, rng_state, curves).
    """
    if not params_path.exists():
        return None
    with open(params_path, "rb") as f:
        ckpt = pickle.load(f)
    if ckpt.get("format_version", 1) < 2:
        print(f"WARN: checkpoint {params_path} is in old format (params only); "
              f"cannot resume — starting fresh.", flush=True)
        return None
    if "opt_state" not in ckpt or "train_key" not in ckpt or "eval_key" not in ckpt:
        print(f"WARN: checkpoint {params_path} missing resume fields — starting fresh.",
              flush=True)
        return None

    step = int(ckpt["step"])
    print(f"Resuming from {params_path} at step {step}", flush=True)

    params = jax.tree_util.tree_map(lambda x: jnp.asarray(x), ckpt["params"])
    opt_state = jax.tree_util.tree_map(lambda x: jnp.asarray(x), ckpt["opt_state"])
    train_key = jnp.asarray(ckpt["train_key"])
    eval_key = jnp.asarray(ckpt["eval_key"])
    rng_state = ckpt.get("rng_state")

    curves = []
    if curves_path.exists():
        try:
            with open(curves_path) as f:
                blob = json.load(f)
                curves = blob.get("curves", [])
        except Exception as exc:
            print(f"WARN: could not reload curves from {curves_path}: {exc}", flush=True)
            curves = []

    return step, params, opt_state, train_key, eval_key, rng_state, curves


def _install_sigterm_handler() -> None:
    """SIGTERM (SLURM pre-kill) -> KeyboardInterrupt, so the loop falls through
    to the except block and the last periodic checkpoint is preserved."""
    def _handler(signum, _frame):
        raise KeyboardInterrupt(f"signal {signum} received (likely SLURM timeout)")
    signal.signal(signal.SIGTERM, _handler)


def main(args):
    num_players = getattr(args, "num_players", 2)
    if num_players != 2 and args.player_axis:
        raise SystemExit(
            "--player-axis is only implemented for 2 players. For N>2 use the flat "
            "NES path (drop --player-axis)."
        )
    if num_players != 2 and args.game_type != "marris_eis":
        raise SystemExit(
            f"--num-players={num_players} requires --game-type=marris_eis "
            f"(uniform/gaussian samplers are 2P-only)."
        )
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    tag = f"_{args.run_tag}" if args.run_tag else ""
    size_str = "x".join([str(args.dim)] * num_players)
    base = f"nes_{args.game_type}_{size_str}_p2p{args.p2p_channels}_d{args.dual_channels}_s{args.seed}{tag}"
    results_path = results_dir / f"{base}.json"
    curves_path = results_dir / f"{base}_curves.json"
    params_path = results_dir / f"{base}_params.pkl"

    print(f"NES training | {args.game_type} {size_str} (N={num_players}) | seed {args.seed}")
    print(f"  p2p_channels={args.p2p_channels} dual_channels={args.dual_channels}")
    print(f"  num_p2p={args.num_p2p_layers} num_d2d={args.num_d2d_layers}")
    print(f"  max_updates={args.max_updates} batch={args.batch_size} peak_lr={args.peak_lr}")

    init, evaluate = make_model(args)
    optim = build_optimiser(args, args.max_updates)

    key = hk.PRNGSequence(args.seed)
    # Init shape parameterised by N.
    dummy = jnp.zeros((1, num_players) + (args.dim,) * num_players)
    params = init(next(key), dummy)
    n_params = sum(int(np.prod(v.shape)) for v in jax.tree_util.tree_leaves(params))
    print(f"  params: {n_params:,}")

    if args.param_band_min and not (args.param_band_min <= n_params <= args.param_band_max):
        raise SystemExit(
            f"FAIL: NES parameter count {n_params:,} is outside the locked band "
            f"[{args.param_band_min:,}, {args.param_band_max:,}]. Adjust --p2p-channels / --dual-channels."
        )
    print(f"PASS: NES parameter count {n_params:,} is within band")

    opt_state = optim.init(params)
    train_key = next(key)
    eval_key = next(key)

    if args.smoke:
        n_steps = 100
        eval_every = 50
        print(f"  SMOKE MODE: {n_steps} steps")
    else:
        n_steps = args.max_updates
        eval_every = args.eval_every

    test_payoffs = build_test_set(args)
    if args.smoke:
        test_payoffs = test_payoffs[:256]

    wandb_run = None
    if args.wandb_project and not args.no_wandb:
        import wandb
        run_size = f"T{args.dim}" if num_players == 2 else f"T{size_str}"
        run_name = f"nes_eis_{run_size}_p{args.p2p_channels}_d{args.dual_channels}_s{args.seed}{tag}"
        if args.smoke:
            run_name = "smoke_" + run_name
        wandb_run = wandb.init(
            project=args.wandb_project,
            name=run_name,
            group="nes",
            job_type="training" if not args.smoke else "smoke",
            tags=["nes", "eis", f"T{args.dim}", f"seed{args.seed}"],
            reinit="finish_previous",
            config={
                "method": "nes",
                "method_family": "equivariant",
                "distribution": "eis",
                "T": args.dim,
                "seed": args.seed,
                "n_params": n_params,
                "num_p2p_layers": args.num_p2p_layers,
                "num_d2d_layers": args.num_d2d_layers,
                "p2p_channels": args.p2p_channels,
                "dual_channels": args.dual_channels,
                "max_updates": n_steps,
                "batch_size": args.batch_size,
                "peak_lr": args.peak_lr,
                "warmup_steps": args.warmup_steps,
                "smoke": args.smoke,
            },
        )

    @jax.jit
    def update(params, key, opt_state, payoffs):
        (loss, _), grads = jax.value_and_grad(evaluate, has_aux=True)(params, key, payoffs)
        upd, opt_state = optim.update(grads, opt_state, params=params)
        params = optax.apply_updates(params, upd)
        return params, opt_state, loss

    @jax.jit
    def eval_batch(params, key, payoffs):
        _, gaps = evaluate(params, key, payoffs)
        return gaps

    def eval_full(params, key):
        gaps_all = []
        n = test_payoffs.shape[0]
        for s in range(0, n, args.eval_batch):
            e = min(s + args.eval_batch, n)
            gaps = eval_batch(params, key, test_payoffs[s:e])
            gaps_all.extend(np.asarray(gaps).tolist())
        arr = np.array(gaps_all, dtype=np.float64)
        return {
            "nash_gap_mean": float(arr.mean()),
            "nash_gap_median": float(np.median(arr)),
            "nash_gap_max": float(arr.max()),
            "nash_gap_p95": float(np.quantile(arr, 0.95)),
        }

    rng = np.random.default_rng(args.seed + 1)
    start_step = 0
    curves = []

    if not getattr(args, "no_resume", False):
        resume_data = _try_resume(params_path, curves_path)
        if resume_data is not None:
            start_step, params, opt_state, train_key, eval_key, rng_state, curves = resume_data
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

    try:
        for step in range(start_step + 1, n_steps + 1):
            payoffs = sample_batch(args, rng, args.batch_size)
            train_key, sub = jax.random.split(train_key)
            params, opt_state, loss = update(params, sub, opt_state, payoffs)

            if not np.isfinite(float(loss)):
                raise SystemExit(f"FAIL: non-finite loss at step {step}: {float(loss)}")

            if step % args.log_every == 0 or step == 1 or step == n_steps:
                print(f"  step {step:6d} | train loss {float(loss):.6e} | elapsed {time.time()-t0:.1f}s", flush=True)

            if step % eval_every == 0 or step == n_steps:
                eval_key, sub = jax.random.split(eval_key)
                metrics = eval_full(params, sub)
                row = {"step": step, "train_loss": float(loss), "elapsed_sec": time.time() - t0, **metrics}
                curves.append(row)
                print(f"  step {step:6d} | TEST mean {metrics['nash_gap_mean']:.6e} | worst {metrics['nash_gap_max']:.6e}", flush=True)
                with open(curves_path, "w") as f:
                    json.dump({"config": vars(args), "curves": curves}, f, indent=2)
                _save_nes_checkpoint(params_path, params, step, args, n_params, opt_state=opt_state, train_key=train_key, eval_key=eval_key, rng_state=rng.bit_generator.state)
                if wandb_run is not None:
                    wandb_run.log({
                        "train/loss": float(loss),
                        "test/nash_gap_mean": metrics["nash_gap_mean"],
                        "test/nash_gap_median": metrics["nash_gap_median"],
                        "test/nash_gap_p95": metrics["nash_gap_p95"],
                        "test/nash_gap_worst": metrics["nash_gap_max"],
                    }, step=step)

        final = curves[-1] if curves else {}
        summary = {
            "paper_target": "NES (Marris et al. 2022, reimplementation per Liu 2024 App. B.1)",
            "game_type": args.game_type,
            "dim": args.dim,
            "seed": args.seed,
            "config": vars(args),
            "n_params": n_params,
            "final": final,
            "curves": curves,
        }
        with open(results_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"Saved: {results_path}")
        _save_nes_checkpoint(params_path, params, step, args, n_params, opt_state=opt_state, train_key=train_key, eval_key=eval_key, rng_state=rng.bit_generator.state)
        print(f"Saved final params: {params_path}")

        if args.smoke:
            gap_mean = final.get("nash_gap_mean", float("nan"))
            if not np.isfinite(gap_mean) or gap_mean <= 0 or gap_mean > 5.0:
                raise SystemExit(f"FAIL: smoke final mean NashGap {gap_mean} not in (0, 5]")
            print(f"\nSMOKE PASS: nes | params {n_params:,} | final mean NashGap {gap_mean:.4e}")
    except KeyboardInterrupt as exc:
        print(f"Interrupted at step {step}: {exc}", flush=True)
        if step > 0:
            try:
                _save_nes_checkpoint(params_path, params, step, args, n_params, opt_state=opt_state, train_key=train_key, eval_key=eval_key, rng_state=rng.bit_generator.state)
                print(f"Defensive checkpoint saved: {params_path} (step {step})", flush=True)
            except Exception as save_exc:
                print(f"WARN: defensive checkpoint failed: {save_exc}", flush=True)
        raise
    finally:
        if wandb_run is not None:
            wandb_run.finish()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--game-type", type=str, default="uniform", choices=["uniform", "gaussian", "marris_eis"])
    p.add_argument("--dim", type=int, default=5)
    p.add_argument("--num-players", type=int, default=2,
                   help="Number of players N. Default 2 is the bimatrix setting. "
                        "N>2 requires --game-type=marris_eis and a matching N-player test set "
                        "(generate via scripts/data/generate_eis_testsets.py --num-players N). "
                        "N>2 uses the flat NES path; --player-axis is 2P-only.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-updates", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--peak-lr", type=float, default=1e-4)
    p.add_argument("--warmup-steps", type=int, default=1000)
    p.add_argument("--num-p2p-layers", type=int, default=4)
    p.add_argument("--num-d2d-layers", type=int, default=4)
    p.add_argument("--p2p-channels", type=int, default=128)
    p.add_argument("--dual-channels", type=int, default=256)
    p.add_argument("--cell-embed", type=int, default=128)
    p.add_argument("--test-samples", type=int, default=10000)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--eval-batch", type=int, default=256)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--gaussian-mean-low", type=float, default=0.0)
    p.add_argument("--gaussian-mean-high", type=float, default=1.0)
    p.add_argument("--gaussian-std", type=float, default=1.0)
    p.add_argument("--results-dir", type=str, default="results/exp_v44_nes_marris")
    p.add_argument("--test-set-path", type=str, default="", help="If set, load the frozen test set from this .npz instead of regenerating.")
    p.add_argument("--wandb-project", type=str, default="")
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--no-resume", action="store_true",
                   help="Force a fresh start. Ignores any existing checkpoint at params_path. "
                        "Without this flag, training resumes from the latest checkpoint if one "
                        "exists (saves model + opt_state + JAX keys + numpy RNG + step). Useful "
                        "for SLURM TIMEOUT recovery — just re-run the same sbatch command.")
    p.add_argument("--param-band-min", type=int, default=0)
    p.add_argument("--param-band-max", type=int, default=10**9)
    p.add_argument("--optimiser", type=str, default="adamw", choices=["adam", "adamw"])
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=0.01,
                   help="Adaptive grad clip value; <=0 disables clipping.")
    p.add_argument("--use-batchnorm", action="store_true",
                   help="Insert stateless BatchNorm-style normalisation between layers (Marris-style).")
    p.add_argument("--output-softplus", action="store_true",
                   help="Apply Softplus to per-action output (non-negative deviation gains, Marris NE branch).")
    p.add_argument("--player-axis", action="store_true",
                   help="Keep an explicit player axis through every layer (Marris primitives 18a-d/18k on P2P, 19a-d on D2D).")
    p.add_argument("--run-tag", type=str, default="",
                   help="Optional suffix appended to the run name for wandb / filenames.")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
