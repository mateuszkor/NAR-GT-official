"""Hooked NfgTransformer forward pass for Figure-4-style interpretability plots.

Two pieces of instrumentation:

1. Subclass `network.NfgTransformer` so the forward pass returns the per-block
   action embeddings in addition to the final output. The subclass keeps the
   same parameter scope ("nfg_transformer/block_0/...") as the upstream
   module, so saved checkpoints load cleanly.

2. Monkey-patch `network.attend` with a version that appends the softmaxed
   attention weights to a module-level list. The attention modules inside the
   library look up `attend` at call time in their module's namespace, so
   replacing `network.attend` is enough to capture every attention head's
   weights during one forward pass.

The hooked forward is NOT jit-compiled, since the side-effect captures don't
survive jit. We only use this for visualisation, one game at a time, so this
is fine.
"""

from __future__ import annotations

import contextlib
from typing import Optional, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from nfg_transformer import network


_attention_captures: list = []
_original_attend = network.attend


def _log_attention(normalized):
    """Host-side sink for attention weights, called via jax.debug.callback so
    that captures survive any vmap or jit transformation in the upstream block."""
    _attention_captures.append(np.asarray(normalized))


def _instrumented_attend(q, k, v, attention_mask=None):
    q_indices, num_heads, q_head_dim = q.shape
    kv_indices, _, v_head_dim = v.shape
    hiddens = num_heads * v_head_dim

    attention = jnp.einsum("thd,Thd->htT", q, k)
    scale = 1.0 / jnp.sqrt(q_head_dim)
    attention *= scale

    if attention_mask is not None:
        assert attention_mask.shape == (q_indices, kv_indices)
        large_k = jnp.array(
            1e4 if attention.dtype == jnp.float16 else 1e30, dtype=attention.dtype
        )
        attention = jnp.where(attention_mask[None, :, :], attention, -large_k)

    normalized = jax.nn.softmax(attention)
    jax.debug.callback(_log_attention, normalized)
    summed = jnp.einsum("htT,Thd->thd", normalized, v)
    return jnp.reshape(summed, [q_indices, hiddens])


@contextlib.contextmanager
def attention_capture():
    """Patch network.attend to capture softmaxed weights for the duration."""
    _attention_captures.clear()
    network.attend = _instrumented_attend
    try:
        yield _attention_captures
    finally:
        network.attend = _original_attend


class InstrumentedNfgTransformer(network.NfgTransformer):
    """Same architecture as upstream NfgTransformer but returns per-block embeddings.

    Parameter scope is preserved exactly so trained checkpoints load identically.
    """

    def __call__(
        self,
        payoffs: jnp.ndarray,
        mask: Optional[jnp.ndarray] = None,
        initial_action_embeddings: Optional[Sequence[jnp.ndarray]] = None,
    ):
        num_players, *num_actions = payoffs.shape

        if initial_action_embeddings is None:
            action_embeddings = [
                jnp.zeros((na, self._num_action_channels), dtype=jnp.float32)
                for na in num_actions
            ]
        else:
            assert len(initial_action_embeddings) == num_players
            action_embeddings = list(initial_action_embeddings)

        per_block_embeddings = [tuple(action_embeddings)]

        for t in range(self._num_blocks):
            block = network.NfgTransformerBlock(
                num_heads=self._num_heads,
                qk_channels=self._num_qkv_channels,
                v_channels=self._num_qkv_channels,
                num_self_attend_per_block=self._num_self_attend_per_block,
                name=f"block_{t}",
            )
            action_embeddings = block(payoffs, action_embeddings, mask)
            per_block_embeddings.append(tuple(action_embeddings))

        action_embeddings = [
            network.layer_norm(embeddings, f"layer_norm_final_{p}")
            for p, embeddings in enumerate(action_embeddings)
        ]
        return action_embeddings, per_block_embeddings

