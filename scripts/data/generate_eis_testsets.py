"""Generate canonical Marris equilibrium-invariant-subspace (EIS) test sets.

Produces one frozen test set per action-set size T at seed 0. All later
learned-method and classical-solver runs load these files rather than resampling.

Usage (2-player, default):
    venv-nfgt/bin/python scripts/data/generate_eis_testsets.py \
        --sizes 5 16 64 --n-games 10000 --seed 0 --out-dir data/eis

Usage (N-player, e.g. 3-player 8x8x8):
    venv-nfgt/bin/python scripts/data/generate_eis_testsets.py \
        --sizes 8 --num-players 3 --n-games 10000 --seed 0 --out-dir data/eis

Output (2P):  data/eis/eis_T{T}_n{n}_s{seed}.npz
Output (NP):  data/eis/eis_T{T}x{T}x...x{T}_n{n}_s{seed}.npz   (N copies of T)
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from nfg_transformer.games import l2_invariant


def sample_eis_games(n_games: int, T: int, num_players: int, seed: int) -> np.ndarray:
    """Return a [n_games, N, T, T, ..., T] float32 array of EIS-sampled payoffs.

    The Marris/Liu l2_invariant sampler is N-player by construction (its
    `num_strategies` argument is a sequence of length N). We sample with
    `num_strategies = (T,) * N`.
    """
    shape = (T,) * num_players
    key = jax.random.PRNGKey(seed)
    keys = jax.random.split(key, n_games)
    sample_one = jax.jit(lambda k: l2_invariant(k, shape)[0])
    payoffs = jax.vmap(sample_one)(keys)
    return np.asarray(payoffs, dtype=np.float32)


def _filename(T: int, num_players: int, n_games: int, seed: int) -> str:
    if num_players == 2:
        return f"eis_T{T}_n{n_games}_s{seed}.npz"
    size_str = "x".join([str(T)] * num_players)
    return f"eis_T{size_str}_n{n_games}_s{seed}.npz"


def main(args) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for T in args.sizes:
        fname = out_dir / _filename(T, args.num_players, args.n_games, args.seed)
        if fname.exists() and not args.overwrite:
            print(f"skip (exists): {fname}")
            continue
        print(f"sampling T={T} (N={args.num_players}): {args.n_games} games ...", flush=True)
        t0 = time.perf_counter()
        payoffs = sample_eis_games(args.n_games, T, args.num_players, args.seed)
        elapsed = time.perf_counter() - t0
        np.savez_compressed(
            fname,
            payoffs=payoffs,
            T=T,
            num_players=args.num_players,
            n_games=args.n_games,
            seed=args.seed,
            distribution="marris_eis",
        )
        size_mb = fname.stat().st_size / 1e6
        # Frobenius norm per player: flatten the per-player payoff tensor.
        per_player = payoffs.reshape(args.n_games, args.num_players, -1)
        print(
            f"  saved {fname.name} ({size_mb:.1f} MB, {elapsed:.1f}s)  "
            f"mean abs payoff {np.abs(payoffs).mean():.4f}  "
            f"frobenius {np.linalg.norm(per_player, axis=-1).mean():.4f}"
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--sizes", type=int, nargs="+", default=[5, 16, 64],
                   help="Per-player action-set sizes T. Each player gets T actions.")
    p.add_argument("--num-players", type=int, default=2,
                   help="Number of players N. Output tensor shape is [n_games, N, T, ..., T].")
    p.add_argument("--n-games", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", type=str, default="data/eis")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
