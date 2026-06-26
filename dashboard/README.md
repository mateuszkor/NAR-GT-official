# NAR-GT live solver dashboard

Interactive Plotly Dash app that streams the K=30 recurrent computation of a
self-supervised NAR-GT (H4, K30) as it solves a normal-form game. The panels
mirror Figures 5.3 / 5.4 of the dissertation (per-step GATv2 attention,
per-step strategy, GRU hidden-state PCA trajectory) and add a per-step Nash-gap
curve, all driven by a step slider and a Play button.

## Run

```bash
source venv/bin/activate
python dashboard/app.py
# open http://127.0.0.1:8050
```

## Game input modes

- **Preset** — Rock-Paper-Scissors plus the three EIS T=5 report games:
  near-pure (1338), mixed (7410), near-uniform (6683).
- **Random EIS** — draw a fresh game from the seed-0 EIS test set at a chosen
  size T. Defaults to T=5 (in-distribution). T in {16, 32, 64} is **out of
  distribution** for this T5-trained checkpoint, so the Nash gap is expected to
  be high — this is the size-OOD degradation studied in Section 5.5.
- **Manual entry** — pick a size T (2–10), then fill the T×T grid of number
  cells for payoff A. Tick "zero-sum" to auto-fill B = -A, or untick to reveal
  a second grid for B (general-sum). **Random** fills A with a fresh
  EIS-normalised zero-sum game; **Clear** zeroes the grids. For larger sizes use
  Random EIS rather than hand-entry.

## Model

Single checkpoint: the self-supervised H4 K30 model used for Figures 5.3b /
5.4a / 5.4b:
`results/exp_ch1_diagnostics/nargnn_T5_D32_H4_K30_s42_..._50000_params.pt`.
The report's RPS panel (Fig 5.3a) used a different seed (s43); with this s42
checkpoint RPS still plays near-uniform but with a small residual gap.

## Files

- `engine.py` — loads the frozen model, runs the recurrent loop on one game,
  and captures per-step attention, strategy, GRU hidden states, and Nash gap.
  (Lifted from `scripts/plots/nargnn_internals_candC.py`.)
- `app.py` — the Dash UI and Plotly figure builders.

## EIS data

The app ships with small, self-contained data in `dashboard/data/` (~20 MB) so
it can be hosted for free with no external files:

- `preset_games.npz` — the three preset games (inlined, ~1 KB).
- `eis_T{5,16,32,64}_n512_s0.npz` — 512-game seed-0 EIS pools for the Random
  mode. Same canonical distribution as the report, just fewer games.

`load_eis` prefers `dashboard/data/` and falls back to the full repo cache at
`data/eis/` if present. To regenerate the small pools (needs the JAX env):

```bash
venv-nfgt/bin/python scripts/data/generate_eis_testsets.py \
    --sizes 5 16 32 64 --n-games 512 --seed 0 --out-dir dashboard/data
```

The full 10k-game sets under `data/eis/` (~400 MB) are **not** needed by the
dashboard and are not bundled for deployment.
