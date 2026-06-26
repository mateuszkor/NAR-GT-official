"""Precompute trajectories for the static (GitHub Pages) build of the dashboard.

Runs the NAR-GT solver on the preset games plus a library of random EIS games
at each size, and writes one trimmed JSON per game into ``docs/data/games/``
together with a ``manifest.json``. The static frontend (``docs/app.js``) then
animates these precomputed trajectories with Plotly.js -- no Python server.

Trimming: the attention strip only shows the sampled steps, so we store
attention at those steps only (cross-player blocks, self-loop dropped). The
strategy, Nash-gap, and PCA panels keep all K steps (cheap).

Usage:
    source venv/bin/activate
    python dashboard/build_static.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from dashboard.engine import (K, available_eis_sizes, load_eis,  # noqa: E402
                              preset_games, solve)

SAMPLED_STEPS = [1, 2, 3, 5, 8, 15, 22, 30]
OUT = REPO / "docs"
GAMES_DIR = OUT / "data" / "games"

# How many random games to precompute per size. Larger sizes cost more JSON, so
# taper the count. Games are the first N of the seed-0 pool (reproducible).
LIBRARY = {5: 24, 16: 16, 32: 10, 64: 6}

PRESET_LABELS = {
    "rps": "Rock-Paper-Scissors",
    "pure": "Pick-one game (each player favours a single action)",
    "mixed": "Two-way mix (each player blends two actions)",
    "uniform": "Spread-out game (play split across many actions)",
}
PRESET_ORDER = ["rps", "pure", "mixed", "uniform"]


def rps_payoffs() -> np.ndarray:
    A = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0]], dtype=np.float32)
    return np.stack([A, -A]) * (A.shape[0] / np.linalg.norm(A))


def trim(out: dict) -> dict:
    """Serialise a solved trajectory, storing attention only at sampled steps."""
    T = out["T"]
    attn = out["attn"]  # [K, 2T, T+1]
    steps = [s for s in SAMPLED_STEPS if s <= K]
    p1 = np.stack([attn[s - 1, :T, :T] for s in steps])   # [n, T, T] P1->P2
    p2 = np.stack([attn[s - 1, T:, :T] for s in steps])   # [n, T, T] P2->P1
    return {
        "T": int(T),
        "K": int(K),
        "sampled_steps": steps,
        "A": np.round(out["A"], 4).tolist(),
        "B": np.round(out["B"], 4).tolist(),
        "attn_p1": np.round(p1, 4).tolist(),
        "attn_p2": np.round(p2, 4).tolist(),
        "sigma": np.round(out["sigma"], 5).tolist(),
        "gap": np.round(out["gap"], 6).tolist(),
        "pca": np.round(out["pca"], 3).tolist(),
        "pca_var": np.round(out["pca_var"], 4).tolist(),
        "gap_final": round(float(out["gap_final"]), 6),
    }


def write_game(game_id: str, payoffs: np.ndarray) -> int:
    data = trim(solve(np.asarray(payoffs, dtype=np.float32)))
    path = GAMES_DIR / f"{game_id}.json"
    path.write_text(json.dumps(data, separators=(",", ":")))
    return path.stat().st_size


def main() -> None:
    GAMES_DIR.mkdir(parents=True, exist_ok=True)
    groups = []
    total = 0

    # Presets.
    preset_entries = []
    pg = preset_games()
    for key in PRESET_ORDER:
        payoffs = rps_payoffs() if key == "rps" else pg[key]
        size = write_game(key, payoffs)
        total += size
        preset_entries.append({"id": key, "label": PRESET_LABELS[key]})
        print(f"  preset {key:8} -> {size/1024:6.1f} KB")
    groups.append({"key": "preset", "label": "Presets", "games": preset_entries})

    # Random library per available size.
    for T in available_eis_sizes():
        n = LIBRARY.get(T, 6)
        pool = load_eis(T)
        n = min(n, pool.shape[0])
        entries = []
        gsize = 0
        for i in range(n):
            gid = f"rand_T{T}_{i}"
            gsize += write_game(gid, pool[i])
            entries.append({"id": gid, "label": f"#{i + 1}"})
        total += gsize
        groups.append({"key": f"T{T}", "label": f"Random · {T} actions per player",
                       "games": entries})
        print(f"  random T={T:<3} x{n:<3} -> {gsize/1024:7.1f} KB")

    manifest = {"K": int(K), "sampled_steps": SAMPLED_STEPS, "groups": groups}
    (OUT / "data" / "manifest.json").write_text(json.dumps(manifest))
    print(f"\nTotal game JSON: {total/1024/1024:.2f} MB across "
          f"{sum(len(g['games']) for g in groups)} games")
    print(f"Wrote {OUT/'data'/'manifest.json'}")


if __name__ == "__main__":
    main()
