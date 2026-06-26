"""
NES (Neural Equilibrium Solver) baseline architecture, per Marris et al. 2022
"Turbocharging Solution Concepts: Solving NEs, CEs and CCEs with Neural Equilibrium Solvers".

Architecture description follows Liu et al. (ICLR 2024) Appendix B.1:

    The baseline NES architecture (Marris et al., 2022) consisted of
    4 'payoff to payoff' layers with 128 channels,
    a 'payoff to dual' layer with 256 channels,
    and 4 'dual to dual' layers with 256 channels.
    Each layer uses mean and max pooling functions.

Equivariant to permutations of each player's action set independently — the
same symmetry NfgT respects, but realised with deep-set pooling instead of
self-attention.

Input:  payoffs of shape [B, N, T, ..., T] (N copies of T) where T is the
        number of strategies per player. N=2 (bimatrix) is the default;
        N>2 uses `_forward_flat_nplayer`, with player identity folded into
        channels for the payoff layers and separate per-player dual stacks.
        The `player_axis=True` path remains 2-player only.
Output: per-player marginal logits of shape [B, N, T]; softmax over the last
        axis gives a strategy profile.
"""

from __future__ import annotations

from typing import Sequence

import haiku as hk
import jax
import jax.numpy as jnp


def _mean_max(x: jnp.ndarray, axes: Sequence[int]) -> jnp.ndarray:
    """Concatenate mean and max pooling along the channel axis with shape preserved
    on the pooled axes via keepdims=True. Returns x mean and max stacked then broadcastable."""
    m = jnp.mean(x, axis=tuple(axes), keepdims=True)
    M = jnp.max(x, axis=tuple(axes), keepdims=True)
    return jnp.concatenate([m, M], axis=-1)


class PayoffToPayoffLayer(hk.Module):
    """Equivariant layer on an N-player payoff embedding [B, T, ..., T, C].

    For each joint-action cell, concatenate:
      - the cell embedding
      - for each action axis a: mean+max pooled over all OTHER action axes
        (preserving axis a) -- one "marginal-along-a" summary per axis
      - global mean+max over all action axes
    then apply a linear projection. Permutation-equivariant over every
    action axis independently.

    N is inferred from `x.ndim` (action axes are 1 .. ndim-2). For the
    2-player case (x: [B, T1, T2, C]) this reduces to row/column/global
    pooling with concat order [x, axis-1 pool, axis-2 pool, global].
    """

    def __init__(self, channels: int, name: str | None = None):
        super().__init__(name=name)
        self.channels = channels

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        # Action axes are 1 .. ndim-2 (axis 0 is batch, last axis is channels).
        n_action_axes = x.ndim - 2
        action_axes = tuple(range(1, 1 + n_action_axes))

        pieces = [x]
        for a in action_axes:
            other = tuple(q for q in action_axes if q != a)
            # Preserve axis a, pool (mean+max) over all other action axes.
            pooled = _mean_max(x, axes=other) if other else _mean_max(x, axes=())
            pieces.append(jnp.broadcast_to(pooled, x.shape[:-1] + (pooled.shape[-1],)))
        glob_pool = _mean_max(x, axes=action_axes)
        pieces.append(jnp.broadcast_to(glob_pool, x.shape[:-1] + (glob_pool.shape[-1],)))

        h = jnp.concatenate(pieces, axis=-1)
        h = hk.Linear(self.channels, name="proj")(h)
        return jax.nn.relu(h)


class PayoffToDualLayer(hk.Module):
    """Pool a payoff embedding over the opponent axis to produce a per-action
    marginal representation.

    Input  [B, T1, T2, C], pooled along T2 (opponent of player 1).
    Output [B, T1, channels].
    """

    def __init__(self, channels: int, name: str | None = None):
        super().__init__(name=name)
        self.channels = channels

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        m = jnp.mean(x, axis=2)
        M = jnp.max(x, axis=2)
        h = jnp.concatenate([m, M], axis=-1)
        h = hk.Linear(self.channels, name="proj")(h)
        return jax.nn.relu(h)


class DualToDualLayer(hk.Module):
    """Set-like equivariant layer on a per-player marginal embedding [B, T, C]."""

    def __init__(self, channels: int, name: str | None = None):
        super().__init__(name=name)
        self.channels = channels

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        set_pool = _mean_max(x, axes=(1,))  # [B, 1, 2C]
        set_b = jnp.broadcast_to(set_pool, x.shape[:-1] + (set_pool.shape[-1],))
        h = jnp.concatenate([x, set_b], axis=-1)
        h = hk.Linear(self.channels, name="proj")(h)
        return jax.nn.relu(h)


# ---------------------------------------------------------------------------
# Player-axis-preserving layers (Marris 2022 App. D, full primitive set 18a-d
# + 18k pair for 2-player, plus dual-side 19a-d). Used when `player_axis=True`
# on the NES module. The tensor carries an explicit player axis through every
# P2P layer so pool-over-player primitives are well-defined.

class PayoffToPayoffLayerPA(hk.Module):
    """P2P with explicit player axis. Input/output shape [B, P, T1, T2, C].

    Concatenates the six Marris App. D primitives that apply to 2-player games:
      18a: identity
      18b: pool over (a_1, a_2)         -- per-player global action pool
      18c: pool over (p, a_1, a_2)      -- global pool over players AND actions
      18d: pool over p                  -- pool over the player axis
      18k_{q=1}: pool over a_1
      18k_{q=2}: pool over a_2
    Then a single Linear back to `channels` and ReLU.
    """

    def __init__(self, channels: int, name: str | None = None):
        super().__init__(name=name)
        self.channels = channels

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        # x: [B, P=2, T1, T2, C]
        target_shape = x.shape[:-1]  # [B, P, T1, T2]
        pool_18b = _mean_max(x, axes=(2, 3))      # [B, P, 1, 1, 2C]
        pool_18c = _mean_max(x, axes=(1, 2, 3))   # [B, 1, 1, 1, 2C]
        pool_18d = _mean_max(x, axes=(1,))        # [B, 1, T1, T2, 2C]
        pool_18k1 = _mean_max(x, axes=(2,))       # [B, P, 1, T2, 2C]
        pool_18k2 = _mean_max(x, axes=(3,))       # [B, P, T1, 1, 2C]
        pieces = [x]
        for p in (pool_18b, pool_18c, pool_18d, pool_18k1, pool_18k2):
            pieces.append(jnp.broadcast_to(p, target_shape + (p.shape[-1],)))
        h = jnp.concatenate(pieces, axis=-1)
        h = hk.Linear(self.channels, name="proj")(h)
        return jax.nn.relu(h)


class PayoffToDualLayerPA(hk.Module):
    """P2D with explicit player axis. Maps [B, P=2, T, T, C] -> [B, P=2, T, dual_channels].

    For each player p, pools over the OTHER player's action axis (the opponent
    response is marginalised out). Done symmetrically with a single shared Linear
    so the operation is permutation-equivariant across players.
    """

    def __init__(self, channels: int, name: str | None = None):
        super().__init__(name=name)
        self.channels = channels

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        p1_view = x[:, 0:1]                                      # [B, 1, T1, T2, C]
        p2_view = jnp.transpose(x[:, 1:2], (0, 1, 3, 2, 4))      # [B, 1, T2, T1, C]
        canon = jnp.concatenate([p1_view, p2_view], axis=1)      # [B, 2, T_p, T_opp, C]
        pooled_mean = jnp.mean(canon, axis=3)                    # [B, 2, T_p, C]
        pooled_max = jnp.max(canon, axis=3)
        pooled = jnp.concatenate([pooled_mean, pooled_max], axis=-1)  # [B, 2, T_p, 2C]
        h = hk.Linear(self.channels, name="proj")(pooled)
        return jax.nn.relu(h)


class DualToDualLayerPA(hk.Module):
    """D2D with explicit player axis. Operates on [B, P=2, T, C], weight-shared across players.

    Includes Marris 2022 App. D Equations 19a-19d (valid for cube-shape games
    i.e. all players have the same number of actions; T1 = T2 here):
      19a: identity
      19b: pool over action axis (a'_p)
      19c: pool over player axis
      19d: pool over (p, a'_p)
    """

    def __init__(self, channels: int, name: str | None = None):
        super().__init__(name=name)
        self.channels = channels

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        # x: [B, P=2, T, C]
        target_shape = x.shape[:-1]
        pool_19b = _mean_max(x, axes=(2,))     # [B, P, 1, 2C]
        pool_19c = _mean_max(x, axes=(1,))     # [B, 1, T, 2C]
        pool_19d = _mean_max(x, axes=(1, 2))   # [B, 1, 1, 2C]
        pieces = [x]
        for p in (pool_19b, pool_19c, pool_19d):
            pieces.append(jnp.broadcast_to(p, target_shape + (p.shape[-1],)))
        h = jnp.concatenate(pieces, axis=-1)
        h = hk.Linear(self.channels, name="proj")(h)
        return jax.nn.relu(h)


class NES(hk.Module):
    """Neural Equilibrium Solver for bimatrix games.

    Args:
        num_p2p_layers: number of payoff-to-payoff layers (default 4).
        num_d2d_layers: number of dual-to-dual layers (default 4).
        p2p_channels: channels in payoff-to-payoff layers (default 128).
        dual_channels: channels in dual layers (default 256).
        cell_embed: channels in the initial per-cell embedding (default 128,
            matches first p2p layer).
        use_batchnorm: insert hk.BatchNorm (learned affine) between every layer,
            per Marris 2022 App. D (default False, matches Liu 2024 reimplementation).
        output_softplus: apply Softplus to the per-action output and convert to
            strategies via sigma_p = softmax(-alpha_p) so high deviation gain maps
            to low probability (Marris 2022 NES branch, default False).
        player_axis: keep an explicit player axis through every layer (Marris
            2022 App. D primitives 18a-d + 18k for 2-player on P2P, 19a-d on D2D).
            Adds pool-over-player primitives and shares D2D weights across players.
            Default False matches the original implementation that folds the
            player axis into the channel dimension at the input cell-embed.
    """

    def __init__(
        self,
        num_p2p_layers: int = 4,
        num_d2d_layers: int = 4,
        p2p_channels: int = 128,
        dual_channels: int = 256,
        cell_embed: int = 128,
        use_batchnorm: bool = False,
        output_softplus: bool = False,
        player_axis: bool = False,
        num_players: int = 2,
        name: str | None = None,
    ):
        super().__init__(name=name)
        self.num_p2p_layers = num_p2p_layers
        self.num_d2d_layers = num_d2d_layers
        self.p2p_channels = p2p_channels
        self.dual_channels = dual_channels
        self.cell_embed = cell_embed
        self.use_batchnorm = use_batchnorm
        self.output_softplus = output_softplus
        self.player_axis = player_axis
        self.num_players = num_players

    def _maybe_bn(self, x, is_training, name):
        if not self.use_batchnorm:
            return x
        axes = tuple(range(x.ndim - 1))  # all but channel
        mean = jnp.mean(x, axis=axes, keepdims=True)
        var = jnp.var(x, axis=axes, keepdims=True)
        x_normed = (x - mean) / jnp.sqrt(var + 1e-5)
        scale = hk.get_parameter(f"{name}_scale", shape=(x.shape[-1],),
                                 init=hk.initializers.Constant(1.0))
        offset = hk.get_parameter(f"{name}_offset", shape=(x.shape[-1],),
                                  init=hk.initializers.Constant(0.0))
        return x_normed * scale + offset

    def __call__(self, payoffs: jnp.ndarray, is_training: bool = True) -> jnp.ndarray:
        # payoffs: [B, N, T, ..., T] (N copies of T after the player axis).
        if self.player_axis:
            if self.num_players != 2:
                raise ValueError(
                    "player_axis=True is only implemented for 2 players. The N-player "
                    "extension uses the flat path (player_axis=False)."
                )
            return self._forward_player_axis(payoffs, is_training)
        if self.num_players == 2:
            return self._forward_flat(payoffs, is_training)
        return self._forward_flat_nplayer(payoffs, is_training)

    def _forward_flat(self, payoffs: jnp.ndarray, is_training: bool) -> jnp.ndarray:
        # Build a [B, T, T, 2] cell tensor (channels = the two players' payoffs).
        cells = jnp.transpose(payoffs, (0, 2, 3, 1))  # [B, T, T, 2]

        x = hk.Linear(self.cell_embed, name="cell_embed")(cells)
        x = self._maybe_bn(x, is_training, name="bn_cell")
        x = jax.nn.relu(x)

        for i in range(self.num_p2p_layers):
            x = PayoffToPayoffLayer(self.p2p_channels, name=f"p2p_{i}")(x)
            x = self._maybe_bn(x, is_training, name=f"bn_p2p_{i}")

        # Player 1: pool over T2 (axis=2).
        d1 = PayoffToDualLayer(self.dual_channels, name="p2d_p1")(x)
        d1 = self._maybe_bn(d1, is_training, name="bn_p2d_p1")
        # Player 2: pool over T1 (axis=1). Reuse the same layer module by
        # transposing the spatial dims so player 2's actions land on axis 1.
        x_t = jnp.transpose(x, (0, 2, 1, 3))  # [B, T2, T1, C]
        d2 = PayoffToDualLayer(self.dual_channels, name="p2d_p2")(x_t)
        d2 = self._maybe_bn(d2, is_training, name="bn_p2d_p2")

        for i in range(self.num_d2d_layers):
            d1 = DualToDualLayer(self.dual_channels, name=f"d2d_p1_{i}")(d1)
            d1 = self._maybe_bn(d1, is_training, name=f"bn_d2d_p1_{i}")
            d2 = DualToDualLayer(self.dual_channels, name=f"d2d_p2_{i}")(d2)
            d2 = self._maybe_bn(d2, is_training, name=f"bn_d2d_p2_{i}")

        out1 = hk.Linear(1, name="logits_p1")(d1).squeeze(-1)  # [B, T1]
        out2 = hk.Linear(1, name="logits_p2")(d2).squeeze(-1)  # [B, T2]
        out = jnp.stack([out1, out2], axis=1)  # [B, 2, T]
        if self.output_softplus:
            out = -jax.nn.softplus(out)
        return out

    def _forward_flat_nplayer(self, payoffs: jnp.ndarray, is_training: bool) -> jnp.ndarray:
        """N-player generalisation of the flat path (N > 2).

        Faithful to the 2-player flat architecture: payoff-to-payoff layers
        operate on the joint-action structure (player identity folded into the
        input channels), then per-player payoff-to-dual + dual-to-dual stacks
        with SEPARATE (not weight-shared) modules per player, matching the 2P
        path's `p2d_p1`/`p2d_p2` and `d2d_p1_*`/`d2d_p2_*` design. Output is
        the per-player marginal logits stacked to [B, N, T].

        Player p's payoff-to-dual marginal is obtained by pooling the shared
        payoff embedding over every action axis except player p's own.
        """
        N = self.num_players
        # Fold the player axis into the channel dimension: [B, T, ..., T, N].
        cells = jnp.moveaxis(payoffs, 1, -1)
        x = hk.Linear(self.cell_embed, name="cell_embed")(cells)  # [B, T, ..., T, C]
        x = self._maybe_bn(x, is_training, name="bn_cell")
        x = jax.nn.relu(x)

        for i in range(self.num_p2p_layers):
            x = PayoffToPayoffLayer(self.p2p_channels, name=f"p2p_{i}")(x)
            x = self._maybe_bn(x, is_training, name=f"bn_p2p_{i}")

        # x action axes are 1 .. N (axis 1+p is player p's own action axis).
        action_axes = tuple(range(1, 1 + N))
        per_player_logits = []
        for p in range(N):
            own_axis = 1 + p
            other_axes = tuple(a for a in action_axes if a != own_axis)
            # Payoff-to-dual: pool over the other players' action axes.
            m = jnp.mean(x, axis=other_axes)
            M = jnp.max(x, axis=other_axes)
            dp = jnp.concatenate([m, M], axis=-1)              # [B, T_p, 2C]
            dp = hk.Linear(self.dual_channels, name=f"p2d_p{p}")(dp)
            dp = jax.nn.relu(dp)
            dp = self._maybe_bn(dp, is_training, name=f"bn_p2d_p{p}")
            # Dual-to-dual stack (separate modules per player).
            for i in range(self.num_d2d_layers):
                dp = DualToDualLayer(self.dual_channels, name=f"d2d_p{p}_{i}")(dp)
                dp = self._maybe_bn(dp, is_training, name=f"bn_d2d_p{p}_{i}")
            logits_p = hk.Linear(1, name=f"logits_p{p}")(dp).squeeze(-1)  # [B, T_p]
            per_player_logits.append(logits_p)

        out = jnp.stack(per_player_logits, axis=1)  # [B, N, T]
        if self.output_softplus:
            out = -jax.nn.softplus(out)
        return out

    def _forward_player_axis(self, payoffs: jnp.ndarray, is_training: bool) -> jnp.ndarray:
        # Keep the player axis explicit through every layer. Cell-embed is the
        # same Linear applied independently to each cell scalar, so it shares
        # weights across players (preserving permutation equivariance).
        cells = jnp.expand_dims(payoffs, -1)  # [B, P=2, T, T, 1]
        x = hk.Linear(self.cell_embed, name="cell_embed")(cells)  # [B, P, T, T, C]
        x = self._maybe_bn(x, is_training, name="bn_cell")
        x = jax.nn.relu(x)

        for i in range(self.num_p2p_layers):
            x = PayoffToPayoffLayerPA(self.p2p_channels, name=f"p2p_pa_{i}")(x)
            x = self._maybe_bn(x, is_training, name=f"bn_p2p_pa_{i}")

        d = PayoffToDualLayerPA(self.dual_channels, name="p2d_pa")(x)  # [B, P, T, C']
        d = self._maybe_bn(d, is_training, name="bn_p2d_pa")

        for i in range(self.num_d2d_layers):
            d = DualToDualLayerPA(self.dual_channels, name=f"d2d_pa_{i}")(d)
            d = self._maybe_bn(d, is_training, name=f"bn_d2d_pa_{i}")

        out = hk.Linear(1, name="logits_pa")(d).squeeze(-1)  # [B, P=2, T]
        if self.output_softplus:
            out = -jax.nn.softplus(out)
        return out
