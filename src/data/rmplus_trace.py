"""Regret Matching+ (RM+) trace generator in JAX.

RM+ (Tammelin 2015, "Solving Heads-Up Limit Texas Hold'em")
has last-iterate convergence on two-player zero-sum games and approximate
convergence on general-sum, like OMWU. The dynamics are continuous (no
argmax), so the trace is smooth in the payoffs.

Update rule for each player p:
    Compute expected utility u_p^a(sigma_{-p}) for each action a.
    Compute current utility v_p = sum_a sigma_p^a * u_p^a.
    Cumulative non-negative regret: R_p^a(t+1) = max(0, R_p^a(t) + u_p^a - v_p).
    Strategy: sigma_p^a(t+1) = R_p^a(t+1) / sum_a' R_p^a'(t+1), or uniform
    if all regrets are zero.

Same API as src.data.omwu_trace.omwu_trace_single, so the training script
dispatches between the two via a CLI flag.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp


def rmplus_trace_single(
    payoffs: jnp.ndarray,
    num_steps: int,
    mask: jnp.ndarray | None = None,
    eta: float = None,
) -> jnp.ndarray:
    """RM+ trace for a single bimatrix game.

    Args:
        payoffs: [2, T, T] float32. payoffs[0] is P1 payoff A, payoffs[1] is P2 payoff B.
        num_steps: number of RM+ iterations (K).
        mask: optional [T, T] joint mask. Per-player action masks are derived
              by reducing along the opponent axis.
        eta: unused; present for API parity with omwu_trace_single.

    Returns:
        trace: [K+1, 2, T] float32. trace[0] is the uniform initial.
    """
    del eta  # RM+ has no stepsize; argument kept for API parity.

    A = payoffs[0]
    Bmat = payoffs[1]
    T1 = A.shape[0]
    T2 = A.shape[1]

    if mask is None:
        mask_p1 = jnp.ones((T1,), dtype=jnp.float32)
        mask_p2 = jnp.ones((T2,), dtype=jnp.float32)
    else:
        mask_p1 = jnp.any(mask, axis=1).astype(jnp.float32)
        mask_p2 = jnp.any(mask, axis=0).astype(jnp.float32)

    uniform_p1 = mask_p1 / jnp.sum(mask_p1)
    uniform_p2 = mask_p2 / jnp.sum(mask_p2)

    p1_init = uniform_p1
    p2_init = uniform_p2
    R1_init = jnp.zeros((T1,), dtype=jnp.float32)
    R2_init = jnp.zeros((T2,), dtype=jnp.float32)

    def step(carry, _):
        p1, p2, R1, R2 = carry
        # Expected payoff per action for each player given opponent's current strategy.
        u1 = A @ p2           # [T1]
        u2 = p1 @ Bmat        # [T2]
        # Current expected utility for the active strategy.
        v1 = jnp.dot(p1, u1)
        v2 = jnp.dot(p2, u2)
        # RM+ regret update: clip to non-negative.
        R1_new = jnp.maximum(0.0, R1 + (u1 - v1))
        R2_new = jnp.maximum(0.0, R2 + (u2 - v2))
        # Mask invalid actions (force their regret to 0).
        R1_new = R1_new * mask_p1
        R2_new = R2_new * mask_p2
        # New strategy: normalized non-negative regret, or uniform if all zero.
        sum_R1 = jnp.sum(R1_new)
        sum_R2 = jnp.sum(R2_new)
        p1_new = jnp.where(sum_R1 > 1e-12, R1_new / jnp.maximum(sum_R1, 1e-12), uniform_p1)
        p2_new = jnp.where(sum_R2 > 1e-12, R2_new / jnp.maximum(sum_R2, 1e-12), uniform_p2)
        snapshot = jnp.stack([p1_new, p2_new], axis=0)
        return (p1_new, p2_new, R1_new, R2_new), snapshot

    init_carry = (p1_init, p2_init, R1_init, R2_init)
    _, traj = jax.lax.scan(step, init_carry, jnp.arange(num_steps))
    init_snapshot = jnp.stack([p1_init, p2_init], axis=0)[None, :, :]  # [1, 2, T]
    return jnp.concatenate([init_snapshot, traj], axis=0)              # [K+1, 2, T]


def rmplus_trace_batch(
    payoffs: jnp.ndarray,
    num_steps: int,
    eta: float = None,
    mask: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Batched RM+ trace; vmap of single."""
    if mask is None:
        return jax.vmap(lambda p: rmplus_trace_single(p, num_steps, eta=eta))(payoffs)
    return jax.vmap(lambda p, m: rmplus_trace_single(p, num_steps, eta=eta, mask=m))(payoffs, mask)


def _smoke_test() -> None:
    rng = jax.random.PRNGKey(0)

    # Matching pennies: NE is uniform.
    A_mp = jnp.array([[1.0, -1.0], [-1.0, 1.0]], dtype=jnp.float32)
    B_mp = -A_mp
    pay_mp = jnp.stack([A_mp, B_mp])
    trace_mp = rmplus_trace_single(pay_mp, num_steps=500)
    final_mp = trace_mp[-1]
    print(f'[matching pennies] final p1={final_mp[0]} p2={final_mp[1]}')
    # RM+ has last-iterate convergence on zero-sum; expect close to uniform.
    assert jnp.all(jnp.abs(final_mp - 0.5) < 0.15), \
        f'RM+ on matching pennies should converge near uniform, got {final_mp}'

    # Dominant strategy.
    A_dom = jnp.array([[2.0, 0.0], [0.0, 0.0]], dtype=jnp.float32)
    B_dom = A_dom.T
    pay_dom = jnp.stack([A_dom, B_dom])
    trace_dom = rmplus_trace_single(pay_dom, num_steps=200)
    final_dom = trace_dom[-1]
    print(f'[dominant strategy] final p1={final_dom[0]} p2={final_dom[1]}')
    assert final_dom[0, 0] > 0.95 and final_dom[1, 0] > 0.95, \
        f'dominant game: action 0 should win, got {final_dom}'

    # Shape and initial-state checks on a random batch.
    pay_rand = jax.random.normal(rng, (4, 2, 5, 5))
    trace_rand = rmplus_trace_batch(pay_rand, num_steps=8)
    assert trace_rand.shape == (4, 9, 2, 5)
    assert jnp.allclose(trace_rand[:, 0], 1.0 / 5, atol=1e-6)
    row_sums = trace_rand.sum(axis=-1)
    assert jnp.allclose(row_sums, 1.0, atol=1e-5)
    print(f'[shape/init       ] OK -- trace shape {trace_rand.shape}, all rows sum to 1')

    # JIT compatibility.
    rmplus_jit = jax.jit(rmplus_trace_batch, static_argnames=('num_steps',))
    trace_jit = rmplus_jit(pay_rand, num_steps=8)
    assert jnp.allclose(trace_jit, trace_rand, atol=1e-6)
    print('[jit              ] OK -- jitted matches eager')

    print('all RM+ trace smoke tests passed')


if __name__ == '__main__':
    _smoke_test()
