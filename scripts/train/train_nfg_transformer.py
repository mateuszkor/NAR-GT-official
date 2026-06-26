"""
Train NfgTransformer (Liu et al., ICLR 2024) on game distributions.

Uses the original DeepMind implementation in external/nfg_transformer.
Distinct venv from the main PyTorch env. Activate venv-nfgt before running.

Architecture: NfgTransformer(K, A, D) with H=8 attention heads.
Loss: Nash gap (equilibria.nash_approx, matching the nash_gap scalar).
Sampling: per-batch random games.
Eval: fixed test set for direct comparison with the other submitted methods.

Saves periodic JSON checkpoints and a per-step training curve so Section 8 figures
can be produced offline from saved data alone.

Usage:
    source venv-nfgt/bin/activate
    python scripts/train/train_nfg_transformer.py \
        --game-type uniform --dim 5 \
        --num-blocks 8 --num-action-channels 64 --num-self-attend-per-block 1 \
        --max-updates 20000 --batch-size 32 --eval-every 500 \
        --test-samples 10000 --seed 42 \
        --results-dir results/exp_v42_nfg_transformer
"""

from __future__ import annotations

import argparse
import json
import pickle
import signal
import sys
import time
from pathlib import Path
from typing import Sequence

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
import optax

current_file = Path(__file__).resolve()
project_root = current_file.parent.parent.parent
sys.path.insert(0, str(project_root))

from nfg_transformer import equilibria, games as nfgt_games, network


def _joint_mask_to_action_masks(mask: jnp.ndarray) -> Sequence[jnp.ndarray]:
    action_masks = []
    for p in range(mask.ndim):
        not_p = [q for q in range(mask.ndim) if q != p]
        action_masks.append(jnp.any(mask, axis=not_p))
    return action_masks


def make_model(
    num_heads: int,
    num_action_channels: int,
    num_qkv_channels: int,
    num_blocks: int,
    num_self_attend_per_block: int,
    share_blocks: bool = False,
    intermediate_loss_weight: float = 0.0,
    omwu_hint_weight: float = 0.0,
    omwu_eta: float = 0.1,
    monotone_reg_weight: float = 0.0,
    model_variant: str = "nfgt",
    decoder_variant: str = "softmax",
    algo_trace_source: str = "omwu",
    latent_cosine_weight: float = 0.0,
):
    """Build the submitted standard NfgTransformer objective."""

    if model_variant != "nfgt":
        raise ValueError("This code submission includes only the report's standard NfgTransformer variant.")
    if share_blocks:
        raise ValueError("--share-blocks is not included in this submission.")
    nfgt_cls = network.NfgTransformer
    if intermediate_loss_weight > 0:
        raise ValueError("--intermediate-loss-weight requires the pruned shared-block NfgT variant.")
    if omwu_hint_weight > 0:
        raise ValueError("--omwu-hint-weight requires the pruned shared-block NfgT variant.")
    if monotone_reg_weight > 0:
        raise ValueError("--monotone-reg-weight requires the pruned shared-block NfgT variant.")
    if latent_cosine_weight > 0:
        raise ValueError("--latent-cosine-weight requires the pruned shared-block NfgT variant.")
    if decoder_variant not in ("softmax", "dual"):
        raise ValueError(f"Unknown --decoder-variant {decoder_variant!r}; expected softmax | dual")
    if algo_trace_source not in ("omwu", "rmplus"):
        raise ValueError(f"Unknown --algo-trace-source {algo_trace_source!r}; expected omwu | rmplus")

    # Modules are cached so Haiku creates each decoder once per transform.
    _decoder_cache: dict = {}

    def _get_decoder_modules():
        if "softmax" in _decoder_cache or "dual" in _decoder_cache:
            return _decoder_cache
        if decoder_variant == "softmax":
            _decoder_cache["softmax"] = network.NfgPerAction(name="NE")
        else:
            _decoder_cache["dual"] = {
                "gain": [hk.Linear(1, name=f"NE_dual_gain_{p}") for p in range(2)],
                "tau":  [hk.Linear(1, name=f"NE_dual_tau_{p}")  for p in range(2)],
            }
        return _decoder_cache

    def _decode(action_embeddings):
        mods = _get_decoder_modules()
        if decoder_variant == "softmax":
            return mods["softmax"](action_embeddings)
        gain_lin = mods["dual"]["gain"]
        tau_lin = mods["dual"]["tau"]
        logits_list = []
        for p, emb in enumerate(action_embeddings):
            g = gain_lin[p](emb).squeeze(-1)                       # [T_p]
            pooled = jnp.mean(emb, axis=0, keepdims=True)           # [1, D]
            tau_pre = tau_lin[p](pooled).squeeze()
            tau = jax.nn.softplus(tau_pre) + 1e-3
            logits_list.append(-tau * g)
        return logits_list

    _algo_encoder_cache: list = []

    def _get_algo_encoders(D_emb: int):
        if _algo_encoder_cache:
            return _algo_encoder_cache
        for p in range(2):
            _algo_encoder_cache.append(hk.Linear(D_emb, name=f"algo_encoder_{p}"))
        return _algo_encoder_cache

    def _forward_per_step(payoffs, masks):
        """Return per-step decoded logits and raw per-step embeddings."""
        snapshots = nfgt_cls(
            num_heads=num_heads,
            num_action_channels=num_action_channels,
            num_qkv_channels=num_qkv_channels,
            num_blocks=num_blocks,
            num_self_attend_per_block=num_self_attend_per_block,
        )(payoffs, masks, return_per_step=True)
        per_step_logits = [_decode(emb) for emb in snapshots]
        return per_step_logits, snapshots

    def _forward(payoffs, masks):
        actions = nfgt_cls(
            num_heads=num_heads,
            num_action_channels=num_action_channels,
            num_qkv_channels=num_qkv_channels,
            num_blocks=num_blocks,
            num_self_attend_per_block=num_self_attend_per_block,
        )(payoffs, masks)
        return _decode(actions)

    def _loss_fn(payoffs, masks, omwu_hint_weight_dyn):
        if intermediate_loss_weight > 0:
            per_step_logits, per_step_embs = _forward_per_step(payoffs, masks)
            action_mask = _joint_mask_to_action_masks(masks)
            # Final-step loss (k = K - 1, last element). Standard Liu loss.
            final_logits = per_step_logits[-1]
            final_logits = [
                jnp.where(m, l, -jnp.inf) for m, l in zip(action_mask, final_logits)
            ]
            final_loss, extra = equilibria.nash_approx(payoffs, final_logits, joint_mask=masks)
            # Auxiliary intermediate losses (k = 0..K-2).
            aux_losses = []
            for k_logits in per_step_logits[:-1]:
                k_logits = [
                    jnp.where(m, l, -jnp.inf) for m, l in zip(action_mask, k_logits)
                ]
                aux_loss, _ = equilibria.nash_approx(payoffs, k_logits, joint_mask=masks)
                aux_losses.append(aux_loss)
            aux_mean = jnp.mean(jnp.stack(aux_losses))
            total_loss = final_loss + intermediate_loss_weight * aux_mean

            # Penalise blocks that increase the Nash gap relative to the previous block.
            if monotone_reg_weight > 0:
                # Order: aux_losses are delta_1..delta_{K-1}, then final_loss is delta_K.
                all_deltas = jnp.stack(aux_losses + [final_loss])  # [K]
                diffs = all_deltas[1:] - all_deltas[:-1]           # [K-1]
                mono_reg = jnp.mean(jax.nn.relu(diffs))
                total_loss = total_loss + monotone_reg_weight * mono_reg
                extra = dict(extra, monotone_reg_loss=mono_reg)

            if omwu_hint_weight > 0 or latent_cosine_weight > 0:
                if algo_trace_source == "omwu":
                    from src.data.omwu_trace import omwu_trace_single
                    trace = omwu_trace_single(payoffs, num_steps=num_blocks,
                                              eta=omwu_eta, mask=masks)
                elif algo_trace_source == "rmplus":
                    from src.data.rmplus_trace import rmplus_trace_single
                    trace = rmplus_trace_single(payoffs, num_steps=num_blocks, mask=masks)
                else:
                    raise ValueError(f"Unknown algo_trace_source: {algo_trace_source}")
                # trace: [K+1, 2, T]; we use indices 1..K (skip uniform init).

            # Strategy-space CE hint loss.
            if omwu_hint_weight > 0:
                hint_losses = []
                for k, k_logits in enumerate(per_step_logits):
                    target_p1 = trace[k + 1, 0]
                    target_p2 = trace[k + 1, 1]
                    k_logits_masked = [
                        jnp.where(m, l, -jnp.inf) for m, l in zip(action_mask, k_logits)
                    ]
                    log_pred_p1 = jax.nn.log_softmax(k_logits_masked[0])
                    log_pred_p2 = jax.nn.log_softmax(k_logits_masked[1])
                    ce_p1 = -jnp.sum(target_p1 * log_pred_p1)
                    ce_p2 = -jnp.sum(target_p2 * log_pred_p2)
                    hint_losses.append(0.5 * (ce_p1 + ce_p2))
                hint_mean = jnp.mean(jnp.stack(hint_losses))
                total_loss = total_loss + omwu_hint_weight_dyn * hint_mean
                extra = dict(extra, omwu_hint_loss=hint_mean,
                             omwu_hint_weight=omwu_hint_weight_dyn)

            # Latent-space trajectory alignment.
            if latent_cosine_weight > 0:
                D_emb = num_action_channels
                algo_encoders = _get_algo_encoders(D_emb)

                def _cos(a, b):
                    return jnp.sum(a * b, axis=-1) / (
                        jnp.linalg.norm(a, axis=-1) * jnp.linalg.norm(b, axis=-1) + 1e-8
                    )

                cos_losses = []
                for k, snap in enumerate(per_step_embs):
                    target_emb_p1 = algo_encoders[0](trace[k + 1, 0][:, None])  # [T1, D]
                    target_emb_p2 = algo_encoders[1](trace[k + 1, 1][:, None])  # [T2, D]
                    cos_p1 = jnp.mean(_cos(snap[0], target_emb_p1))
                    cos_p2 = jnp.mean(_cos(snap[1], target_emb_p2))
                    cos_losses.append(-0.5 * (cos_p1 + cos_p2))  # negate so minimising
                cos_mean = jnp.mean(jnp.stack(cos_losses))
                total_loss = total_loss + latent_cosine_weight * cos_mean
                extra = dict(extra, latent_cosine_loss=cos_mean)

            extra = dict(
                marginals=[jax.nn.softmax(l) for l in final_logits],
                final_loss=final_loss,
                aux_loss=aux_mean,
                **extra,
            )
            return total_loss, extra

        del omwu_hint_weight_dyn  # unused on the no-intermediate branch
        logits = _forward(payoffs, masks)
        action_mask = _joint_mask_to_action_masks(masks)
        logits = [jnp.where(m, l, -jnp.inf) for m, l in zip(action_mask, logits)]
        loss, extra = equilibria.nash_approx(payoffs, logits, joint_mask=masks)
        extra = dict(
            marginals=[jax.nn.softmax(l) for l in logits],
            **extra,
        )
        return loss, extra

    def initial_params(key, payoffs, masks):
        return hk.transform(_loss_fn).init(key, payoffs, masks, jnp.float32(0.0))

    @jax.jit
    def evaluate(params, key, payoffs, masks, omwu_hint_weight_dyn):
        key, this_key = jax.random.split(key)
        # vmap over the batch dims of payoffs and masks; omwu_hint_weight is a scalar.
        loss_fn = hk.transform(jax.vmap(_loss_fn, in_axes=(0, 0, None)))
        loss, extra = loss_fn.apply(params, this_key, payoffs, masks, omwu_hint_weight_dyn)
        return jnp.mean(loss), (key, extra)

    return initial_params, evaluate


def make_update_fn(optim, evaluate):
    @jax.jit
    def update(params, key, opt_state, payoffs, masks, omwu_hint_weight_dyn):
        (loss, (key, extra)), grads = jax.value_and_grad(evaluate, has_aux=True)(
            params, key, payoffs, masks, omwu_hint_weight_dyn
        )
        upd, opt_state = optim.update(grads, opt_state, params=params)
        params = optax.apply_updates(params, upd)
        return params, key, opt_state, loss, extra

    return update


def omwu_hint_weight_at_step(step: int, start: float, end: float, total_steps: int) -> float:
    """Linear interpolation start -> end over [0, total_steps]. Clamped at the ends."""
    if total_steps <= 0:
        return start
    frac = min(max(step / total_steps, 0.0), 1.0)
    return start + frac * (end - start)


_COMPONENT_LOSS_NAMES = (
    "final_loss",
    "aux_loss",
    "omwu_hint_loss",
    "monotone_reg_loss",
    "omwu_hint_weight",
    "latent_cosine_loss",
)


def _extract_component_losses(extra) -> dict:
    """Pull per-component scalar losses out of the vmapped extra dict for
    wandb logging. Each value in extra is post-vmap (shape [B] or scalar);
    jnp.mean handles either. Composite losses that constitute the total
    loss should be logged individually so calibration issues (one term
    dominating, others stuck) are visible from the run page alone.
    """
    out = {}
    for name in _COMPONENT_LOSS_NAMES:
        if name in extra:
            out[f"train/{name}"] = float(jnp.mean(extra[name]))
    return out


def build_optimiser(peak_lr: float, warmup: int, total_steps: int) -> optax.GradientTransformation:
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=peak_lr,
        warmup_steps=warmup,
        decay_steps=total_steps,
        end_value=peak_lr * 1e-2,
        exponent=1.0,
    )
    return optax.chain(
        optax.adaptive_grad_clip(0.01),
        optax.adamw(schedule, weight_decay=0.1),
    )


def sample_uniform_batch(rng: np.random.Generator, batch_size: int, dim: int) -> np.ndarray:
    """Each utility ~ U[0,1] for both players. Returns [B, 2, T, T] payoffs."""
    A = rng.uniform(0.0, 1.0, size=(batch_size, dim, dim)).astype(np.float32)
    B = rng.uniform(0.0, 1.0, size=(batch_size, dim, dim)).astype(np.float32)
    return np.stack([A, B], axis=1)  # [B, 2, T, T]


def sample_gaussian_batch(
    rng: np.random.Generator,
    batch_size: int,
    dim: int,
    mean_low: float = 0.0,
    mean_high: float = 1.0,
    std: float = 1.0,
) -> np.ndarray:
    """Each game gets a random mean ~ U[mean_low, mean_high], then per-game normalisation to [0,1]."""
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
    """Build a jitted batched sampler from the NfgT L2-invariant subspace.

    For 2 players the per-game shape is (T, T); for N players it is (T,) * N.
    `num_players` defaults to 2 for the bimatrix setting.
    """
    key = (int(dim), int(num_players))
    if key in _marris_jit_cache:
        return _marris_jit_cache[key]

    shape = (dim,) * num_players

    def _one(seed):
        payoffs, mask = nfgt_games.l2_invariant(seed, shape)
        return payoffs, mask

    _batched = jax.jit(jax.vmap(_one))
    _marris_jit_cache[key] = _batched
    return _batched


def sample_marris_eis_batch(jax_key, batch_size: int, dim: int, num_players: int = 2):
    """JAX-native Marris EIS sampler.

    Returns (payoffs [B, N, T, ..., T], mask [B, T, ..., T]) — N copies of T.
    Defaults to N=2 so callers without `num_players` see the original
    [B, 2, T, T] / [B, T, T] shapes."""
    keys = jax.random.split(jax_key, batch_size)
    return _marris_jitter(dim, num_players)(keys)


def sample_batch(args, rng: np.random.Generator, batch_size: int) -> tuple[jnp.ndarray, jnp.ndarray]:
    num_players = getattr(args, "num_players", 2)
    # Multi-size generalist training: pick T_cur uniformly per batch.
    # Empty --dims falls back to the single --dim path. JAX retraces the
    # update_fn once per new T_cur and caches; steady state is normal speed.
    dims = getattr(args, "dims", None) or []
    T_cur = int(rng.choice(dims)) if dims else args.dim
    if args.game_type == "uniform":
        if num_players != 2:
            raise ValueError("--game-type=uniform only supports 2 players.")
        payoffs_np = sample_uniform_batch(rng, batch_size, T_cur)
        payoffs = jnp.asarray(payoffs_np)
        masks = jnp.ones((batch_size,) + (T_cur,) * 2, dtype=jnp.float32)
        return payoffs, masks
    if args.game_type == "gaussian":
        if num_players != 2:
            raise ValueError("--game-type=gaussian only supports 2 players.")
        payoffs_np = sample_gaussian_batch(rng, batch_size, T_cur,
                                           mean_low=args.gaussian_mean_low,
                                           mean_high=args.gaussian_mean_high,
                                           std=args.gaussian_std)
        payoffs = jnp.asarray(payoffs_np)
        masks = jnp.ones((batch_size,) + (T_cur,) * 2, dtype=jnp.float32)
        return payoffs, masks
    if args.game_type == "marris_eis":
        # numpy rng -> jax key bridge.
        seed = int(rng.integers(0, 2**31 - 1))
        jax_key = jax.random.PRNGKey(seed)
        payoffs, masks = sample_marris_eis_batch(jax_key, batch_size, T_cur, num_players)
        return payoffs, masks
    raise ValueError(f"Unknown game-type: {args.game_type}")


def build_test_set(args) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Load the frozen test set, or regenerate Uniform/Gaussian test games."""
    num_players = getattr(args, "num_players", 2)
    if args.test_set_path:
        path = Path(args.test_set_path)
        blob = np.load(path)
        payoffs_np = np.asarray(blob["payoffs"], dtype=np.float32)
        n = payoffs_np.shape[0]
        if args.test_samples and args.test_samples != n:
            payoffs_np = payoffs_np[: args.test_samples]
            n = payoffs_np.shape[0]
        # Mask shape matches the joint-action axes of the payoff tensor:
        # [B, T, ..., T] with N copies of T.
        masks_np = np.ones((n,) + (args.dim,) * num_players, dtype=np.float32)
        return jnp.asarray(payoffs_np), jnp.asarray(masks_np)

    rng = np.random.default_rng(np.random.SeedSequence([args.seed, 2, 0]))
    if args.game_type == "uniform":
        if num_players != 2:
            raise ValueError("--game-type=uniform only supports 2 players.")
        payoffs = sample_uniform_batch(rng, args.test_samples, args.dim)
        masks = np.ones((args.test_samples,) + (args.dim,) * 2, dtype=np.float32)
        return jnp.asarray(payoffs), jnp.asarray(masks)
    if args.game_type == "gaussian":
        if num_players != 2:
            raise ValueError("--game-type=gaussian only supports 2 players.")
        payoffs = sample_gaussian_batch(rng, args.test_samples, args.dim,
                                        mean_low=args.gaussian_mean_low,
                                        mean_high=args.gaussian_mean_high,
                                        std=args.gaussian_std)
        masks = np.ones((args.test_samples,) + (args.dim,) * 2, dtype=np.float32)
        return jnp.asarray(payoffs), jnp.asarray(masks)
    if args.game_type == "marris_eis":
        jax_key = jax.random.PRNGKey(args.seed * 7919 + 31)
        payoffs, masks = sample_marris_eis_batch(jax_key, args.test_samples, args.dim, num_players)
        return payoffs, masks
    raise ValueError(f"Unknown game-type: {args.game_type}")


def _nash_gap_nplayer_np(payoffs: np.ndarray, marginals: list[np.ndarray]) -> float:
    """N-player NashConv for a single game.

    payoffs: [N, T, T, ..., T] payoff tensor (N copies of T after first axis).
    marginals: list of length N, each [T] mixed strategy for one player.
    Returns max_p (BR_p_utility - u_p), clamped to >= 0.

    Generalises the 2P 'p1 @ A @ p2' / 'max(A @ p2)' computation to arbitrary N
    via einsum over all joint-action axes. The 2P case (N=2) recovers
    `u = p1 @ A @ p2` and `br = max(A @ p2)` exactly.
    """
    N = len(marginals)
    # u_p = sum over joint actions of (prod marginals) * payoffs[p]
    # Build einsum string: payoffs[p] has axes named 0..N-1; marginals[q] has axis q.
    axis_names = [chr(ord('a') + q) for q in range(N)]
    payoff_subscript = ''.join(axis_names)
    marginal_subscripts = ','.join(axis_names)
    deviations = []
    for p in range(N):
        # u_p
        u_p = np.einsum(f'{payoff_subscript},{marginal_subscripts}->',
                        payoffs[p], *marginals)
        # BR_p: marginalise over all other players' actions, take max over p's axis.
        other_marginals = [marginals[q] for q in range(N) if q != p]
        other_axes = ''.join([axis_names[q] for q in range(N) if q != p])
        if other_axes:
            other_subscripts = ','.join([axis_names[q] for q in range(N) if q != p])
            br_per_action = np.einsum(
                f'{payoff_subscript},{other_subscripts}->{axis_names[p]}',
                payoffs[p], *other_marginals)
        else:
            br_per_action = payoffs[p]
        br_p = float(np.max(br_per_action))
        deviations.append(br_p - float(u_p))
    return max(0.0, max(deviations))


def eval_on_test(params, evaluate, test_payoffs, test_masks, key, eval_batch: int = 256,
                 omwu_hint_weight_dyn=None) -> dict:
    n = test_payoffs.shape[0]
    gaps = []
    if omwu_hint_weight_dyn is None:
        omwu_hint_weight_dyn = jnp.float32(0.0)
    for s in range(0, n, eval_batch):
        e = min(s + eval_batch, n)
        loss, (key, extra) = evaluate(params, key, test_payoffs[s:e], test_masks[s:e], omwu_hint_weight_dyn)
        # extra['marginals'] is a list of [B, T] arrays — one entry per player.
        marginals = extra["marginals"]
        if isinstance(marginals, list):
            marginals = [np.asarray(m) for m in marginals]
        else:
            marginals = list(np.asarray(marginals))
        payoffs_np = np.asarray(test_payoffs[s:e])
        num_players = len(marginals)
        for b in range(e - s):
            per_game_marginals = [marginals[p][b] for p in range(num_players)]
            gap = _nash_gap_nplayer_np(payoffs_np[b], per_game_marginals)
            gaps.append(gap)
    gaps_arr = np.array(gaps, dtype=np.float64)
    return {
        "nash_gap_mean": float(gaps_arr.mean()),
        "nash_gap_median": float(np.median(gaps_arr)),
        "nash_gap_max": float(gaps_arr.max()),
        "nash_gap_p95": float(np.quantile(gaps_arr, 0.95)),
    }, key


def _save_params(path: Path, params, step: int,
                  opt_state=None, train_key=None, eval_key=None,
                  rng_state=None, args=None, n_params: int = 0) -> None:
    """Atomically pickle haiku params + optimiser/RNG state + step counter.

    Uses tmp + rename so a SIGTERM mid-write leaves the previous checkpoint
    intact. JAX arrays are converted to numpy for portable pickling.

    When `opt_state`, `train_key`, `eval_key`, `rng_state` are supplied (the
    common case from periodic saves), the saved checkpoint supports full
    resume via `_try_resume` — a SLURM TIMEOUT can be recovered by simply
    re-running the same command. Older-format checkpoints (params only)
    cannot be resumed and a re-run will start from scratch.

    Also writes a sidecar config.json next to the pickle (when `args` is
    supplied) so `eval_on_eis_games.py` can reconstruct the architecture
    without re-supplying CLI flags.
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

    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(state, f)
    tmp.replace(path)

    if args is not None:
        config_path = path.with_suffix(".config.json")
        config = {
            "method": "nfgt",
            "method_family": "transformer",
            "checkpoint_path": path.name,
            "step": step,
            "n_params": n_params,
            "args": vars(args),
        }
        config_tmp = config_path.with_suffix(".json.tmp")
        with open(config_tmp, "w") as f:
            json.dump(config, f, indent=2)
        config_tmp.replace(config_path)


def _try_resume(params_path: Path, curves_path: Path):
    """Load a resumable checkpoint if present.

    Returns either None (no checkpoint, or old-format params-only checkpoint)
    or a tuple (step, params, opt_state, train_key, eval_key, rng_state, curves).
    Caller restores these into the active training loop and continues from
    step + 1.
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
    """Convert SIGTERM (SLURM pre-kill signal) into a KeyboardInterrupt so
    the training loop falls through to the finally block and the last
    periodic checkpoint is the recoverable state."""
    def _handler(signum, _frame):
        raise KeyboardInterrupt(f"signal {signum} received (likely SLURM timeout)")
    signal.signal(signal.SIGTERM, _handler)


def main(args) -> None:
    if args.omwu_hint_weight_end is None:
        args.omwu_hint_weight_end = args.omwu_hint_weight

    if getattr(args, "num_players", 2) != 2:
        if args.omwu_hint_weight > 0:
            raise SystemExit(
                "--omwu-hint-weight > 0 is only supported for --num-players=2 "
                "(trace generators in src/data/{omwu,rmplus}_trace.py are 2P-only).")
        if args.latent_cosine_weight > 0:
            raise SystemExit(
                "--latent-cosine-weight > 0 is only supported for --num-players=2 "
                "(latent-cosine algo encoders index per-player trace channels).")

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    tag_suffix = f"_{args.run_tag}" if args.run_tag else ""
    num_players = getattr(args, "num_players", 2)
    size_str = "x".join([str(args.dim)] * num_players)
    base = f"nfgt_{args.game_type}_{size_str}_D{args.num_action_channels}_K{args.num_blocks}_A{args.num_self_attend_per_block}_s{args.seed}{tag_suffix}"
    results_path = results_dir / f"{base}.json"
    curves_path = results_dir / f"{base}_curves.json"
    params_path = results_dir / f"{base}_params.pkl"

    print(f"NfgT training | {args.game_type} {size_str} | seed {args.seed}")
    print(f"  D={args.num_action_channels} K={args.num_blocks} A={args.num_self_attend_per_block} H={args.num_heads}")
    print(f"  max_updates={args.max_updates}, batch={args.batch_size}, peak_lr={args.peak_lr}")
    print(f"  test_samples={args.test_samples}")

    optim = build_optimiser(args.peak_lr, args.warmup_steps, args.max_updates)
    initial_params, evaluate = make_model(
        num_heads=args.num_heads,
        num_action_channels=args.num_action_channels,
        num_qkv_channels=args.num_action_channels,
        num_blocks=args.num_blocks,
        num_self_attend_per_block=args.num_self_attend_per_block,
        share_blocks=args.share_blocks,
        intermediate_loss_weight=args.intermediate_loss_weight,
        omwu_hint_weight=args.omwu_hint_weight,
        omwu_eta=args.omwu_eta,
        monotone_reg_weight=args.monotone_reg_weight,
        model_variant=args.model_variant,
        decoder_variant=args.decoder_variant,
        algo_trace_source=args.algo_trace_source,
        latent_cosine_weight=args.latent_cosine_weight,
    )
    update = make_update_fn(optim, evaluate)

    key = hk.PRNGSequence(args.seed)
    init_payoff = jnp.zeros((num_players,) + (args.dim,) * num_players)
    init_mask = jnp.ones((args.dim,) * num_players)
    params = initial_params(next(key), init_payoff, init_mask)
    n_params = sum(int(np.prod(v.shape)) for tree in jax.tree_util.tree_leaves(params) for v in [tree])
    print(f"  params: {n_params:,}")

    if args.param_band_min and not (args.param_band_min <= n_params <= args.param_band_max):
        raise SystemExit(
            f"FAIL: NfgT parameter count {n_params:,} is outside the locked band "
            f"[{args.param_band_min:,}, {args.param_band_max:,}]. Adjust --num-action-channels / --num-blocks."
        )
    print(f"PASS: NfgT parameter count {n_params:,} is within band")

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

    test_payoffs, test_masks = build_test_set(args)
    if args.smoke:
        test_payoffs = test_payoffs[:256]
        test_masks = test_masks[:256]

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

    wandb_run = None
    if args.wandb_project and not args.no_wandb:
        import wandb
        gen_infix = ""
        if args.dims:
            gen_infix = f"_gen{'_'.join(str(d) for d in args.dims)}"
        run_name = f"nfgt_eis_T{args.dim}{gen_infix}_D{args.num_action_channels}_K{args.num_blocks}_A{args.num_self_attend_per_block}_s{args.seed}{tag_suffix}"
        if args.smoke:
            run_name = "smoke_" + run_name
        wandb_run = wandb.init(
            project=args.wandb_project,
            name=run_name,
            group="nfgt",
            job_type="training" if not args.smoke else "smoke",
            tags=["nfgt", "eis", f"T{args.dim}", f"seed{args.seed}"]
                 + (["generalist"] if args.dims else []),
            reinit="finish_previous",
            config={
                "method": "nfgt",
                "method_family": "transformer",
                "distribution": "eis",
                "T": args.dim,
                "dims": args.dims,
                "multisize": bool(args.dims),
                "seed": args.seed,
                "n_params": n_params,
                "num_blocks_K": args.num_blocks,
                "num_action_channels_D": args.num_action_channels,
                "num_self_attend_per_block_A": args.num_self_attend_per_block,
                "num_heads_H": args.num_heads,
                "share_blocks": args.share_blocks,
                "intermediate_loss_weight": args.intermediate_loss_weight,
                "omwu_hint_weight": args.omwu_hint_weight,
                "omwu_hint_weight_end": args.omwu_hint_weight_end,
                "omwu_eta": args.omwu_eta,
                "monotone_reg_weight": args.monotone_reg_weight,
                "model_variant": args.model_variant,
                "decoder_variant": args.decoder_variant,
                "algo_trace_source": args.algo_trace_source,
                "latent_cosine_weight": args.latent_cosine_weight,
                "run_tag": args.run_tag,
                "max_updates": n_steps,
                "batch_size": args.batch_size,
                "peak_lr": args.peak_lr,
                "warmup_steps": args.warmup_steps,
                "smoke": args.smoke,
            },
        )

    t0 = time.time()
    step = start_step

    _install_sigterm_handler()

    try:
        last_extra = {}
        for step in range(start_step + 1, n_steps + 1):
            payoffs, masks = sample_batch(args, rng, args.batch_size)
            cur_lambda_omwu = jnp.float32(omwu_hint_weight_at_step(
                step, args.omwu_hint_weight, args.omwu_hint_weight_end, n_steps))
            params, train_key, opt_state, loss, last_extra = update(
                params, train_key, opt_state, payoffs, masks, cur_lambda_omwu)

            if not np.isfinite(float(loss)):
                msg = f"FAIL: non-finite loss at step {step}: {float(loss)}"
                raise SystemExit(msg)

            if step % args.log_every == 0 or step == 1 or step == n_steps:
                print(f"  step {step:6d} | train loss {float(loss):.6e} | elapsed {time.time()-t0:.1f}s", flush=True)

            if step % eval_every == 0 or step == n_steps:
                metrics, eval_key = eval_on_test(params, evaluate, test_payoffs, test_masks, eval_key, args.eval_batch, cur_lambda_omwu)
                component_losses = _extract_component_losses(last_extra)
                row = {"step": step, "train_loss": float(loss), "elapsed_sec": time.time() - t0,
                       **{k.split("/", 1)[1]: v for k, v in component_losses.items()},
                       **metrics}
                curves.append(row)
                comp_str = " | ".join(f"{k.split('/', 1)[1]} {v:.3e}" for k, v in component_losses.items())
                print(f"  step {step:6d} | TEST mean {metrics['nash_gap_mean']:.6e} | worst {metrics['nash_gap_max']:.6e}"
                      + (f" | {comp_str}" if comp_str else ""), flush=True)
                with open(curves_path, "w") as f:
                    json.dump({"config": vars(args), "curves": curves}, f, indent=2)
                _save_params(
                    params_path, params, step,
                    opt_state=opt_state, train_key=train_key, eval_key=eval_key,
                    rng_state=rng.bit_generator.state,
                    args=args, n_params=n_params)
                if wandb_run is not None:
                    wandb_run.log({
                        "train/loss": float(loss),
                        "test/nash_gap_mean": metrics["nash_gap_mean"],
                        "test/nash_gap_median": metrics["nash_gap_median"],
                        "test/nash_gap_p95": metrics["nash_gap_p95"],
                        "test/nash_gap_worst": metrics["nash_gap_max"],
                        **component_losses,
                    }, step=step)

        final = curves[-1] if curves else {}
        summary = {
            "paper_target": "NfgTransformer (Liu et al., ICLR 2024)",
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
        _save_params(
            params_path, params, step,
            opt_state=opt_state, train_key=train_key, eval_key=eval_key,
            rng_state=rng.bit_generator.state,
            args=args, n_params=n_params)
        print(f"Saved final params: {params_path}")

        if args.smoke:
            gap_mean = final.get("nash_gap_mean", float("nan"))
            if not np.isfinite(gap_mean) or gap_mean <= 0 or gap_mean > 5.0:
                raise SystemExit(f"FAIL: smoke final mean NashGap {gap_mean} not in (0, 5]")
            print(f"\nSMOKE PASS: nfgt | params {n_params:,} | final mean NashGap {gap_mean:.4e}")
    except KeyboardInterrupt as exc:
        print(f"Interrupted at step {step}: {exc}", flush=True)
        if step > 0:
            try:
                _save_params(
                    params_path, params, step,
                    opt_state=opt_state, train_key=train_key, eval_key=eval_key,
                    rng_state=rng.bit_generator.state,
                    args=args, n_params=n_params)
                print(f"Defensive checkpoint saved: {params_path} (step {step})", flush=True)
            except Exception as save_exc:
                print(f"WARN: defensive checkpoint failed: {save_exc}", flush=True)
        raise
    finally:
        if wandb_run is not None:
            wandb_run.finish()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--game-type", type=str, default="uniform", choices=["uniform", "gaussian", "marris_eis"])
    p.add_argument("--dim", type=int, default=5)
    p.add_argument("--dims", type=int, nargs="+", default=[],
                   help="Multi-size generalist training: each batch samples one "
                        "size T_cur uniformly from this list. Empty (default) uses "
                        "--dim as a single fixed training size. --dim still controls "
                        "model init, test-set anchor, and run-tag identity.")
    p.add_argument("--num-players", type=int, default=2,
                   help="Number of players N. Default 2 is the bimatrix setting. "
                        "N>2 requires --game-type=marris_eis and a matching N-player test set "
                        "(generate via scripts/data/generate_eis_testsets.py with --num-players).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-updates", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--peak-lr", type=float, default=1e-4)
    p.add_argument("--warmup-steps", type=int, default=1000)
    p.add_argument("--num-heads", type=int, default=8)
    p.add_argument("--num-blocks", type=int, default=8)
    p.add_argument("--num-action-channels", type=int, default=64)
    p.add_argument("--num-self-attend-per-block", type=int, default=1)
    p.add_argument("--share-blocks", action="store_true",
                   help="Shared-block NfgT variant; not included in this code submission.")
    p.add_argument("--intermediate-loss-weight", type=float, default=0.0,
                   help="Lambda_1 for self-supervised intermediate Nash-gap loss "
                        "in the pruned shared-block NfgT path. 0.0 disables.")
    p.add_argument("--omwu-hint-weight", type=float, default=0.0,
                   help="Lambda_2 for the pruned OMWU trajectory-hint path. 0.0 disables.")
    p.add_argument("--omwu-eta", type=float, default=0.1,
                   help="OMWU stepsize. Default 0.1 for unit-Frobenius EIS games. "
                        "Used only when --omwu-hint-weight > 0.")
    p.add_argument("--omwu-hint-weight-end", type=float, default=None,
                   help="End value of OMWU hint weight after linear decay across "
                        "max-updates. Default = same as --omwu-hint-weight (no decay). "
                        "Set e.g. 0.0 to decay from initial value to zero over training "
                        "(Bevilacqua-style hint annealing). The hint branch is included "
                        "in the JIT graph as long as the initial --omwu-hint-weight > 0; "
                        "the runtime value is a traced scalar so no recompile per step.")
    p.add_argument("--monotone-reg-weight", type=float, default=0.0,
                   help="Lambda_R for the pruned monotone-improvement regulariser. 0.0 disables. "
                        "Penalises blocks that increase Nash gap relative to the "
                        "previous block.")
    p.add_argument("--model-variant", type=str, default="nfgt",
                   choices=["nfgt"],
                   help="Architectural variant. This submission includes the report's standard NfgTransformer only.")
    p.add_argument("--decoder-variant", type=str, default="softmax",
                   choices=["softmax", "dual"],
                   help="Decoder head. 'softmax' (default) is Liu's NfgPerAction. "
                        "'dual' uses deviation gains and a learned temperature.")
    p.add_argument("--algo-trace-source", type=str, default="omwu",
                   choices=["omwu", "rmplus"],
                   help="Algorithm used to generate the trajectory hint trace. "
                        "Only matters when --omwu-hint-weight > 0 or "
                        "--latent-cosine-weight > 0.")
    p.add_argument("--latent-cosine-weight", type=float, default=0.0,
                   help="Lambda for the pruned latent-space trajectory-alignment path. 0.0 disables.")
    p.add_argument("--run-tag", type=str, default="",
                   help="Optional suffix appended to wandb run name and on-disk result filenames.")
    p.add_argument("--test-samples", type=int, default=10000)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--eval-batch", type=int, default=256)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--gaussian-mean-low", type=float, default=0.0)
    p.add_argument("--gaussian-mean-high", type=float, default=1.0)
    p.add_argument("--gaussian-std", type=float, default=1.0)
    p.add_argument("--results-dir", type=str, default="results/exp_v42_nfg_transformer")
    p.add_argument("--test-set-path", type=str, default="", help="If set, load the frozen test set from this .npz instead of regenerating.")
    p.add_argument("--wandb-project", type=str, default="")
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--no-resume", action="store_true",
                   help="Force a fresh start. Ignores any existing checkpoint at params_path. "
                        "Without this flag, training resumes from the latest checkpoint if one "
                        "exists (saves model + opt_state + RNG + step). Useful for SLURM "
                        "TIMEOUT recovery — just re-run the same sbatch command.")
    p.add_argument("--param-band-min", type=int, default=0, help="If >0, fail if parameter count is outside [min, max].")
    p.add_argument("--param-band-max", type=int, default=10**9)
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
