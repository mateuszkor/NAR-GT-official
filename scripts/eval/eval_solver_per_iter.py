"""Canonical solver-only per-iteration NE-gap eval.

Computes the per-iteration NE gap of a classical NE solver (FP-Cesaro,
OMWU last-iter, RM+-Cesaro) on a given EIS test set, and saves the result
to a dedicated canonical solver JSON. Future model comparison scripts read
these canonical files instead of recomputing solver curves alongside each
model eval, saving redundant compute.

Output: `results/figures/solvers/solver_{teacher}_T{T}_K{K}[_eta{eta}].json`
shape: `{"teacher": ..., "eval_T": ..., "k_iter": ..., "eta": ...,
         "solver_gaps_per_iter": [g_0, g_1, ..., g_K]}`
where index 0 is the uniform-init NE gap and indices 1..K are the per-iter NE
gaps. Matches the `teacher_gaps_per_iter` field produced by
`eval_per_step_acceleration.py` so the two are drop-in compatible.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

# Reuse the standalone solver evaluator already in the per-step script.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from scripts.eval.eval_per_step_acceleration import per_step_teacher_eval


def main(args) -> None:
    device = torch.device(args.device)
    arr = np.load(args.test_set_path)['payoffs']  # [N, 2, T, T]
    payoffs = torch.from_numpy(arr).to(dtype=torch.float32)
    T = payoffs.shape[-1]
    if args.eval_T is not None and args.eval_T != T:
        raise SystemExit(f"--eval-T {args.eval_T} but test set has T={T}")
    if args.subset > 0:
        payoffs = payoffs[:args.subset]
    print(f"teacher: {args.teacher} | T={T} | K_iter={args.k_iter} | "
          f"eta={args.eta} | n_games={payoffs.shape[0]} | device={args.device}",
          flush=True)

    gaps = per_step_teacher_eval(payoffs, T=T, teacher=args.teacher,
                                 K_max=args.k_iter, batch_size=args.batch_size,
                                 device=device, cesaro=True, eta=args.eta)

    # Output path: convention `solver_{teacher}_T{T}_K{K}.json`. OMWU adds eta
    # since it's a real parameter; FP/RM+ ignore eta in per_step_teacher_eval.
    if args.output_json:
        out = Path(args.output_json)
    else:
        eta_tag = f"_eta{str(args.eta).replace('.', 'p')}" if args.teacher == 'omwu' else ""
        out = Path('results/figures/solvers') / f"solver_{args.teacher}_T{T}_K{args.k_iter}{eta_tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "teacher": args.teacher,
        "eval_T": int(T),
        "k_iter": int(args.k_iter),
        "eta": float(args.eta),
        "n_games": int(payoffs.shape[0]),
        "test_set_path": str(args.test_set_path),
        "solver_gaps_per_iter": gaps.tolist(),
    }
    with open(out, 'w') as f:
        json.dump(payload, f, indent=2)
    print(f"solver NE gap at iter 1: {gaps[1]:.6f}", flush=True)
    print(f"solver NE gap at iter {args.k_iter}: {gaps[-1]:.6f}", flush=True)
    print(f"Saved: {out}", flush=True)


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--test-set-path', type=str, required=True)
    p.add_argument('--teacher', type=str, required=True, choices=['fp', 'omwu', 'rmplus'])
    p.add_argument('--eval-T', type=int, default=None,
                   help='Optional sanity-check on the test set T.')
    p.add_argument('--k-iter', type=int, default=130,
                   help='Number of solver iterations (default 130 to match existing per-step plots).')
    p.add_argument('--eta', type=float, default=0.1,
                   help='OMWU step size (ignored for FP/RM+).')
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--subset', type=int, default=0,
                   help='If >0, use only the first N games (for quick smoke tests).')
    p.add_argument('--output-json', type=str, default=None,
                   help='Override the canonical output path.')
    p.add_argument('--device', type=str, default='cpu')
    return p


if __name__ == '__main__':
    main(build_argparser().parse_args())
