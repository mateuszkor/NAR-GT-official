"""PyTorch trace generators for FP, OMWU, RM+ trajectory teachers.

Mirrors the JAX trace generators (`src/data/fp_trace.py`, `omwu_trace.py`,
`rmplus_trace.py`) for use in the PyTorch training pipeline. These traces
are supervision targets only, so they run under `torch.no_grad()` and do
not participate in backprop.

All three functions share the same signature:
    f(payoffs[B, 2, T, T], num_steps, ...) -> [B, K+1, 2, T] torch tensor

where K+1 includes the uniform initial state (index 0) plus K iterates.
For per-step supervision in NARGNN's K-step recurrence, the training
script uses trace[:, 1:K+1] (skipping the uniform init).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from src.data._scripted_loops import (
    fp_loop_scripted,
    omwu_loop_scripted,
    omwu_cesaro_loop_scripted,
    rmplus_loop_scripted,
)


@torch.no_grad()
def fp_trace_batch_torch(payoffs: torch.Tensor, num_steps: int,
                         eta: float = None, stride: int = 1) -> torch.Tensor:
    """Pure Fictitious Play (Brown 1951): argmax best-response + empirical belief.

    Discrete and tie-sensitive because it uses argmax best responses.

    Stride: run algorithm for `num_steps * stride` iterations, snapshot every
    `stride`-th iterate. Returned trace shape is [B, num_steps+1, 2, T] where
    snapshot k is the algorithm state after k*stride iterations.

    Inner loop is dispatched to a TorchScript-compiled kernel that fuses the
    Python loop into a single graph (substantial speedup on GPU where per-op
    kernel-launch overhead would otherwise dominate at large stride).
    """
    del eta
    return fp_loop_scripted(
        payoffs[:, 0], payoffs[:, 1],
        total_iters=num_steps * stride,
        stride=stride,
        num_steps=num_steps,
    )


@torch.no_grad()
def omwu_trace_batch_torch(payoffs: torch.Tensor, num_steps: int,
                            eta: float = 0.1, stride: int = 1) -> torch.Tensor:
    """Optimistic MWU (Rakhlin-Sridharan 2013; Daskalakis 2018).

    Smooth, last-iterate convergent on zero-sum games. Softmax-exp update
    aligns with NARGNN's per-player softmax decoder.

    Stride: run for `num_steps * stride` iterations, snapshot every `stride`-th.
    Inner loop dispatched to a TorchScript-compiled kernel for GPU speedup.
    """
    return omwu_loop_scripted(
        payoffs[:, 0], payoffs[:, 1],
        total_iters=num_steps * stride,
        stride=stride,
        num_steps=num_steps,
        eta=float(eta),
    )


@torch.no_grad()
def omwu_cesaro_trace_batch_torch(payoffs: torch.Tensor, num_steps: int,
                                   eta: float = 0.1, stride: int = 1) -> torch.Tensor:
    """OMWU dynamics with Cesaro-averaged iterates as the supervision target.

    Identical OMWU update rule to `omwu_trace_batch_torch`, but each snapshot
    is the running average of all iterates so far instead of the most recent
    iterate. The Cesaro average is monotone in duality gap (no-regret folk
    theorem) and provides a smoother supervision signal than the spiraling
    last-iterate trajectory characterised by Daskalakis & Panageas 2018.
    """
    return omwu_cesaro_loop_scripted(
        payoffs[:, 0], payoffs[:, 1],
        total_iters=num_steps * stride,
        stride=stride,
        num_steps=num_steps,
        eta=float(eta),
    )


@torch.no_grad()
def rmplus_trace_batch_torch(payoffs: torch.Tensor, num_steps: int,
                              eta: float = None, stride: int = 1) -> torch.Tensor:
    """Regret Matching+ (Tammelin 2015).

    Cumulative non-negative regret, normalised. Smooth + last-iterate
    convergent on zero-sum. Different inductive bias from OMWU.

    Stride: run for `num_steps * stride` iterations, snapshot every `stride`-th.
    Inner loop dispatched to a TorchScript-compiled kernel for GPU speedup.
    """
    del eta
    return rmplus_loop_scripted(
        payoffs[:, 0], payoffs[:, 1],
        total_iters=num_steps * stride,
        stride=stride,
        num_steps=num_steps,
    )


TRACE_GENERATORS = {
    'fp': fp_trace_batch_torch,
    'omwu': omwu_trace_batch_torch,
    'omwu_cesaro': omwu_cesaro_trace_batch_torch,
    'rmplus': rmplus_trace_batch_torch,
}


def _smoke_test() -> None:
    """Quick correctness checks against analytical equilibria."""
    torch.manual_seed(0)

    # Matching pennies for OMWU and RM+ (last-iterate convergent on zero-sum).
    A_mp = torch.tensor([[1.0, -1.0], [-1.0, 1.0]])
    B_mp = -A_mp
    pay_mp = torch.stack([A_mp, B_mp])[None]  # [1, 2, 2, 2]
    for name, fn in TRACE_GENERATORS.items():
        trace = fn(pay_mp, num_steps=500)
        final = trace[0, -1]
        ok = bool(torch.all(torch.abs(final - 0.5) < 0.15))
        print(f"[{name:6s} matching-pennies] final p1={final[0].tolist()} "
              f"p2={final[1].tolist()} -> {'OK' if ok else 'CHECK'}")

    # Dominant strategy: all three should put mass on action 0.
    A_dom = torch.tensor([[2.0, 0.0], [0.0, 0.0]])
    B_dom = A_dom.T.contiguous()
    pay_dom = torch.stack([A_dom, B_dom])[None]
    for name, fn in TRACE_GENERATORS.items():
        trace = fn(pay_dom, num_steps=100)
        final = trace[0, -1]
        ok = bool(final[0, 0] > 0.95 and final[1, 0] > 0.95)
        print(f"[{name:6s} dominant-strat] final p1={final[0].tolist()} "
              f"p2={final[1].tolist()} -> {'OK' if ok else 'CHECK'}")

    # Shape and uniform-init on random batch.
    pay_rand = torch.randn(4, 2, 5, 5)
    for name, fn in TRACE_GENERATORS.items():
        trace = fn(pay_rand, num_steps=8)
        shape_ok = trace.shape == (4, 9, 2, 5)
        init_ok = torch.allclose(trace[:, 0], torch.full_like(trace[:, 0], 1 / 5), atol=1e-6)
        rows_ok = torch.allclose(trace.sum(dim=-1), torch.ones_like(trace.sum(dim=-1)), atol=1e-5)
        print(f"[{name:6s} shape/init/sum] shape={trace.shape} "
              f"-> {'OK' if (shape_ok and init_ok and rows_ok) else 'FAIL'}")

    print("torch_traces smoke tests done")


if __name__ == '__main__':
    _smoke_test()
