"""TorchScript-compiled inner loops for the trace generators.

The eager (Python-loop) versions in `torch_traces.py` are slow on GPU due to
kernel-launch overhead per iteration. These versions wrap the inner loop in
`@torch.jit.script`, fusing the loop body into a single TorchScript graph
that executes the K iterations with minimal Python / dispatch overhead.

These are drop-in replacements that produce numerically identical output.
"""
from __future__ import annotations

import torch


@torch.jit.script
def fp_loop_scripted(A: torch.Tensor, Bm: torch.Tensor,
                     total_iters: int, stride: int,
                     num_steps: int) -> torch.Tensor:
    B = A.shape[0]
    T = A.shape[-1]
    device = A.device
    dtype = A.dtype
    p1 = torch.full((B, T), 1.0 / T, device=device, dtype=dtype)
    p2 = torch.full((B, T), 1.0 / T, device=device, dtype=dtype)
    out = torch.zeros((B, num_steps + 1, 2, T), device=device, dtype=dtype)
    out[:, 0, 0] = p1
    out[:, 0, 1] = p2
    snap_idx = 1
    for t in range(total_iters):
        u1 = torch.einsum('bij,bj->bi', A, p2)
        u2 = torch.einsum('bi,bij->bj', p1, Bm)
        a1 = torch.nn.functional.one_hot(u1.argmax(dim=-1), num_classes=T).to(dtype)
        a2 = torch.nn.functional.one_hot(u2.argmax(dim=-1), num_classes=T).to(dtype)
        t_f = float(t)
        p1 = (t_f * p1 + a1) / (t_f + 1.0)
        p2 = (t_f * p2 + a2) / (t_f + 1.0)
        if (t + 1) % stride == 0:
            out[:, snap_idx, 0] = p1
            out[:, snap_idx, 1] = p2
            snap_idx += 1
    return out


@torch.jit.script
def omwu_loop_scripted(A: torch.Tensor, Bm: torch.Tensor,
                       total_iters: int, stride: int,
                       num_steps: int, eta: float) -> torch.Tensor:
    B = A.shape[0]
    T = A.shape[-1]
    device = A.device
    dtype = A.dtype
    p1 = torch.full((B, T), 1.0 / T, device=device, dtype=dtype)
    p2 = torch.full((B, T), 1.0 / T, device=device, dtype=dtype)
    u1_prev = torch.zeros((B, T), device=device, dtype=dtype)
    u2_prev = torch.zeros((B, T), device=device, dtype=dtype)
    out = torch.zeros((B, num_steps + 1, 2, T), device=device, dtype=dtype)
    out[:, 0, 0] = p1
    out[:, 0, 1] = p2
    snap_idx = 1
    for t in range(total_iters):
        u1 = torch.einsum('bij,bj->bi', A, p2)
        u2 = torch.einsum('bi,bij->bj', p1, Bm)
        log_p1 = torch.log(p1.clamp_min(1e-30)) + eta * (2.0 * u1 - u1_prev)
        log_p2 = torch.log(p2.clamp_min(1e-30)) + eta * (2.0 * u2 - u2_prev)
        p1 = torch.softmax(log_p1, dim=-1)
        p2 = torch.softmax(log_p2, dim=-1)
        u1_prev = u1
        u2_prev = u2
        if (t + 1) % stride == 0:
            out[:, snap_idx, 0] = p1
            out[:, snap_idx, 1] = p2
            snap_idx += 1
    return out


@torch.jit.script
def omwu_cesaro_loop_scripted(A: torch.Tensor, Bm: torch.Tensor,
                              total_iters: int, stride: int,
                              num_steps: int, eta: float) -> torch.Tensor:
    """OMWU run identically to `omwu_loop_scripted`, but snapshots are the
    Cesaro running average of all iterates so far, not the last iterate.

    The OMWU dynamics are unchanged; only the reported snapshot is averaged.

    Cesaro averaging is the standard convergence guarantee for no-regret
    algorithms (Robinson 1951, Hart-Mas-Colell 2000) and produces a smooth
    monotone-decreasing-in-duality-gap supervision target, in contrast to
    the spiraling last-iterate trajectory (Daskalakis-Panageas 2018).
    """
    B = A.shape[0]
    T = A.shape[-1]
    device = A.device
    dtype = A.dtype
    p1 = torch.full((B, T), 1.0 / T, device=device, dtype=dtype)
    p2 = torch.full((B, T), 1.0 / T, device=device, dtype=dtype)
    u1_prev = torch.zeros((B, T), device=device, dtype=dtype)
    u2_prev = torch.zeros((B, T), device=device, dtype=dtype)
    sum1 = torch.zeros((B, T), device=device, dtype=dtype)
    sum2 = torch.zeros((B, T), device=device, dtype=dtype)
    out = torch.zeros((B, num_steps + 1, 2, T), device=device, dtype=dtype)
    out[:, 0, 0] = p1
    out[:, 0, 1] = p2
    snap_idx = 1
    for t in range(total_iters):
        u1 = torch.einsum('bij,bj->bi', A, p2)
        u2 = torch.einsum('bi,bij->bj', p1, Bm)
        log_p1 = torch.log(p1.clamp_min(1e-30)) + eta * (2.0 * u1 - u1_prev)
        log_p2 = torch.log(p2.clamp_min(1e-30)) + eta * (2.0 * u2 - u2_prev)
        p1 = torch.softmax(log_p1, dim=-1)
        p2 = torch.softmax(log_p2, dim=-1)
        u1_prev = u1
        u2_prev = u2
        sum1 = sum1 + p1
        sum2 = sum2 + p2
        if (t + 1) % stride == 0:
            denom = float(t + 1)
            out[:, snap_idx, 0] = sum1 / denom
            out[:, snap_idx, 1] = sum2 / denom
            snap_idx += 1
    return out


@torch.jit.script
def rmplus_loop_scripted(A: torch.Tensor, Bm: torch.Tensor,
                         total_iters: int, stride: int,
                         num_steps: int) -> torch.Tensor:
    B = A.shape[0]
    T = A.shape[-1]
    device = A.device
    dtype = A.dtype
    uniform = torch.full((B, T), 1.0 / T, device=device, dtype=dtype)
    p1 = uniform.clone()
    p2 = uniform.clone()
    R1 = torch.zeros((B, T), device=device, dtype=dtype)
    R2 = torch.zeros((B, T), device=device, dtype=dtype)
    out = torch.zeros((B, num_steps + 1, 2, T), device=device, dtype=dtype)
    out[:, 0, 0] = p1
    out[:, 0, 1] = p2
    snap_idx = 1
    for t in range(total_iters):
        u1 = torch.einsum('bij,bj->bi', A, p2)
        u2 = torch.einsum('bi,bij->bj', p1, Bm)
        v1 = (p1 * u1).sum(dim=-1, keepdim=True)
        v2 = (p2 * u2).sum(dim=-1, keepdim=True)
        R1 = (R1 + (u1 - v1)).clamp_min(0.0)
        R2 = (R2 + (u2 - v2)).clamp_min(0.0)
        sum_R1 = R1.sum(dim=-1, keepdim=True)
        sum_R2 = R2.sum(dim=-1, keepdim=True)
        p1 = torch.where(sum_R1 > 1e-12, R1 / sum_R1.clamp_min(1e-12), uniform)
        p2 = torch.where(sum_R2 > 1e-12, R2 / sum_R2.clamp_min(1e-12), uniform)
        if (t + 1) % stride == 0:
            out[:, snap_idx, 0] = p1
            out[:, snap_idx, 1] = p2
            snap_idx += 1
    return out
