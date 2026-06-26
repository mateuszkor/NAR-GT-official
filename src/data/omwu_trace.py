"""Optimistic Multiplicative Weights Update (OMWU) trace generator in JAX.

Given a bimatrix game (single or batch), compute the per-iterate mixed
strategy of each player under OMWU dynamics from a uniform initial condition.
Used as a trajectory-hint target: network step k is supervised toward OMWU
iterate k.

Algorithm (Daskalakis & Panageas 2019; Wei et al. 2021 for last-iterate
analysis): for player p
    x_p^{t+1} \propto x_p^t * exp(eta * (2 u_p^t - u_p^{t-1}))
where u_p^t is the expected-payoff vector to player p at the current
opponent strategies. u_p^{-1} is initialised to zero, so the first step is
MWU with effective stepsize 2*eta.

OMWU is smooth in the payoffs (no argmax), so small perturbations of G
produce small perturbations of the trace.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp


def omwu_trace_single(
    payoffs: jnp.ndarray,
    num_steps: int,
    eta: float = 0.1,
    mask: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """OMWU trace for a single bimatrix game.

    Args:
        payoffs: [2, T, T] float32. payoffs[0] is P1's payoff matrix A,
                 payoffs[1] is P2's payoff matrix B (general-sum, not -A).
        num_steps: number of OMWU iterations to run (K).
        eta: stepsize.
        mask: optional [T, T] joint mask. If supplied, per-player action
              masks are derived by reducing along the opponent axis and
              the OMWU updates respect them (invalid actions stay at 0).

    Returns:
        trace: [K+1, 2, T] float32. trace[0] is the uniform initial. trace[k]
               for k>=1 is OMWU's strategy after k iterations.
    """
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

    p1_init = mask_p1 / jnp.sum(mask_p1)
    p2_init = mask_p2 / jnp.sum(mask_p2)
    u1_prev_init = jnp.zeros((T1,), dtype=jnp.float32)
    u2_prev_init = jnp.zeros((T2,), dtype=jnp.float32)

    log_mask_p1 = jnp.where(mask_p1 > 0, 0.0, -jnp.inf)
    log_mask_p2 = jnp.where(mask_p2 > 0, 0.0, -jnp.inf)

    def step(carry, _):
        p1, p2, u1_prev, u2_prev = carry
        u1 = A @ p2                     # P1 expected payoff per action
        u2 = p1 @ Bmat                  # P2 expected payoff per action
        # log(p) + eta * (2 u_t - u_{t-1}); invalid actions stay at -inf.
        log_p1_new = jnp.log(jnp.maximum(p1, 1e-30)) + eta * (2.0 * u1 - u1_prev) + log_mask_p1
        log_p2_new = jnp.log(jnp.maximum(p2, 1e-30)) + eta * (2.0 * u2 - u2_prev) + log_mask_p2
        p1_new = jax.nn.softmax(log_p1_new, axis=-1)
        p2_new = jax.nn.softmax(log_p2_new, axis=-1)
        snapshot = jnp.stack([p1_new, p2_new], axis=0)
        return (p1_new, p2_new, u1, u2), snapshot

    init_carry = (p1_init, p2_init, u1_prev_init, u2_prev_init)
    _, traj = jax.lax.scan(step, init_carry, jnp.arange(num_steps))
    init_snapshot = jnp.stack([p1_init, p2_init], axis=0)[None, :, :]  # [1, 2, T]
    return jnp.concatenate([init_snapshot, traj], axis=0)              # [K+1, 2, T]


def omwu_trace_batch(
    payoffs: jnp.ndarray,
    num_steps: int,
    eta: float = 0.1,
    mask: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """OMWU trace for a batch of bimatrix games. Just a vmap of the single-game version."""
    if mask is None:
        return jax.vmap(lambda p: omwu_trace_single(p, num_steps, eta))(payoffs)
    return jax.vmap(lambda p, m: omwu_trace_single(p, num_steps, eta, m))(payoffs, mask)


def _smoke_test() -> None:
    """Sanity checks against analytically known equilibria."""
    rng = jax.random.PRNGKey(0)

    # 1. Matching pennies: A=[[1,-1],[-1,1]], B=-A. NE is uniform; OMWU has
    # last-iterate convergence on zero-sum games (Daskalakis-Panageas 2019).
    A_mp = jnp.array([[1.0, -1.0], [-1.0, 1.0]], dtype=jnp.float32)
    B_mp = -A_mp
    pay_mp = jnp.stack([A_mp, B_mp])
    trace_mp = omwu_trace_single(pay_mp, num_steps=500, eta=0.1)
    final_mp = trace_mp[-1]
    print(f'[matching pennies] final p1={final_mp[0]} p2={final_mp[1]}')
    assert jnp.all(jnp.abs(final_mp - 0.5) < 0.05), 'OMWU should converge to uniform on matching pennies'

    # 2. Dominant strategy: A=[[2,0],[0,0]], B=A.T. Pure NE = (action 0, action 0).
    A_dom = jnp.array([[2.0, 0.0], [0.0, 0.0]], dtype=jnp.float32)
    B_dom = A_dom.T
    pay_dom = jnp.stack([A_dom, B_dom])
    trace_dom = omwu_trace_single(pay_dom, num_steps=200, eta=0.5)
    final_dom = trace_dom[-1]
    print(f'[dominant strategy] final p1={final_dom[0]} p2={final_dom[1]}')
    assert final_dom[0, 0] > 0.95 and final_dom[1, 0] > 0.95, 'dominant game should converge to action 0'

    # 3. Shape and initial-state checks on a random batch (general-sum).
    pay_rand = jax.random.normal(rng, (4, 2, 5, 5))
    trace_rand = omwu_trace_batch(pay_rand, num_steps=8, eta=0.1)
    assert trace_rand.shape == (4, 9, 2, 5), f'unexpected shape {trace_rand.shape}'
    assert jnp.allclose(trace_rand[:, 0], 1.0 / 5, atol=1e-6), 'step 0 should be uniform'
    row_sums = trace_rand.sum(axis=-1)
    assert jnp.allclose(row_sums, 1.0, atol=1e-5), 'rows should sum to 1'
    print(f'[shape/init       ] OK -- trace shape {trace_rand.shape}, all rows sum to 1')

    # 4. JIT compatibility.
    omwu_jit = jax.jit(omwu_trace_batch, static_argnames=('num_steps',))
    trace_jit = omwu_jit(pay_rand, num_steps=8)
    assert jnp.allclose(trace_jit, trace_rand, atol=1e-6)
    print('[jit              ] OK -- jitted matches eager')

    # 5. Smoothness in payoffs: small perturbation of G -> small perturbation of trace.
    pay_perturbed = pay_rand + 1e-3 * jax.random.normal(jax.random.PRNGKey(1), pay_rand.shape)
    trace_perturbed = omwu_trace_batch(pay_perturbed, num_steps=8, eta=0.1)
    max_diff = float(jnp.max(jnp.abs(trace_perturbed - trace_rand)))
    print(f'[smoothness       ] OK -- max iterate-diff under 1e-3 payoff perturb = {max_diff:.4e}')
    assert max_diff < 0.1, 'OMWU should be smooth in payoffs at this scale'

    print('all OMWU trace smoke tests passed')


if __name__ == '__main__':
    _smoke_test()
