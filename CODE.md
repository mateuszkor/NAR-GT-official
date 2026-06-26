# NAR-GT — Code Submission

This archive contains the code required to retrain every learned method
and reproduce every table and figure in the dissertation. It does not
contain trained checkpoints, cached results, or frozen test sets;
those are regenerable from the scripts below.

## Supported Models And Solvers

This code bundle supports the models and solver baselines used in the
dissertation:

- **NAR-GT 2P bipartite graph model**: self-supervised/no-trace training;
  FP, OMWU, and RM+ trace-supervised training; fixed-trace and decay-trace
  variants; specialist and multi-size generalist training.
- **NAR-GT 3P triadic hypergraph model**: three-player, 3-uniform
  hypergraph training on EIS games.
- **MLP learned baselines**: MLP21, MLP23, and Equivariant MLP, including the
  three-player baseline setting.
- **NES learned baseline**: Neural Equilibrium Solver for two-player and
  three-player EIS games.
- **NfgTransformer learned baseline**: Liu et al. NfgTransformer specialist
  and multi-size generalist runs, including the three-player baseline setting.
- **Classical solver baselines and trace teachers**: Fictitious Play (FP),
  Optimistic Multiplicative Weights Update (OMWU), and Regret Matching+
  (RM+), both as standalone solver trajectories and as NAR-GT trace teachers.

## Layout

```
src/                         PyTorch model + data code
  config.py                  Default hyperparameter constants
  models/
    gnn.py                   NARGNN (2P bipartite, the main architecture)
    gnn_3p.py                NARGNN (3P triadic hypergraph)
    nea.py                   MLP21 / MLP23 / Equivariant-MLP backbones
  baselines/nes.py           NES (Neural Equilibrium Solver)
  data/
    learning_compute.py      Game sampler used by plot_eis_samples
    torch_traces.py          PyTorch FP / OMWU / RM+ trace generators
    _scripted_loops.py       Backing implementations of the above
    omwu_trace.py            JAX OMWU trace (for NfgT trace-hint training)
    rmplus_trace.py          JAX RM+ trace

scripts/
  train/
    train_nargnn_eis.py      NAR-GT 2P training (every H, K, T)
    train_nargnn_3p_eis.py   NAR-GT 3P training (triadic hypergraph)
    train_mlp_eis.py         MLP21 / MLP23 / Equivariant-MLP
    train_nes_marris.py      NES
    train_nfg_transformer.py NfgTransformer (JAX/Haiku; activate venv-nfgt)
  eval/
    eval_nargnn_on_eis.py    NAR-GT 2P evaluation on frozen EIS test sets
    eval_solver_per_iter.py  Classical FP / OMWU / RM+ per-iteration solver
                             trajectories on EIS (writes the JSONs read by
                             plot_nar_vs_solver_pairs_grid.py)
    eval_per_step_acceleration.py  Per-step NE-gap rollouts past K_train;
                                   exports per_step_teacher_eval used by
                                   eval_solver_per_iter.py
    attention_temperature_sweep.py NAR-GT τ sweep at OOD sizes
    run_multi_seed_tau_sweep.py    Multi-seed τ sweep driver
    eval_size_ood.py         NAR-GT OOD evaluation
    eval_size_ood_nfgt.py    NfgT OOD evaluation
    bench_compute_quality_torch.py NAR-GT compute-quality bench (PyTorch)
    bench_compute_quality_jax.py   NfgT compute-quality bench (JAX)
    attention_entropy_diag.py      Per-checkpoint GATv2 attention entropy
                                   and max-weight diagnostic (Fig 5.5)
    attention_logit_diag.py        Pre-softmax logit dispersion diagnostic
    attention_tau_per_step_sweep.py Per-step τ sweep diagnostic
  plots/
    plot_baselines_eis_figure.py   Baseline learning curves
    fetch_baselines_eis_curves.py  Pulls baseline curves from W&B
    plot_compute_quality.py        Compute-quality frontier panels
    plot_nar_vs_solver_pairs_grid.py  Per-step rollout grids
    plot_attention_dispersion_diagnostic.py  Attention dispersion
    plot_tau_sweep_multicell.py    τ sweep
    plot_eis_samples.py            EIS-projection illustration
    plot_nfgt_figure4.py           NfgT internals (Liu Fig. 4)
    nfgt_instrumented.py           NfgT forward-pass instrumentation helper
    nargnn_internals_*.py          NARGNN attention / strategy visualisation
  data/
    generate_eis_testsets.py       Deterministic EIS test-set generator

slurm/                       Optional SLURM batch wrappers for a GPU cluster
                             (A100-80GB). The Python entry points above
                             run directly on any GPU — see "Reproducing
                             the report" below.
external/nfg_transformer/    Liu et al. (2024) ICLR reference (Apache 2.0).
                             Imported by the NfgTransformer training path.
                             Upstream: https://github.com/google-deepmind/nfg_transformer

requirements.txt             PyTorch environment (NAR-GT, MLP, plots/eval)
.python-version              Pyenv convenience file; Python 3.11 or 3.12 works
```

## Environments

Two virtual environments are required because the NfgTransformer training
and evaluation path uses JAX/Haiku while everything else uses PyTorch.
The code has been smoke-tested with Python 3.11 and Python 3.12. The
`.python-version` file pins 3.11 for pyenv users, but the commands below use
the active `python`; using Python 3.12 is acceptable if 3.11 is unavailable.

### PyTorch environment (`venv`)

```bash
python -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt

python - <<'PY'
import torch
import torch_geometric
print("torch", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
PY
```

Used by: `train_nargnn_eis.py`, `train_nargnn_3p_eis.py`, `train_mlp_eis.py`,
every `scripts/eval/*.py` that touches PyTorch checkpoints, every NARGNN
internals plot, `bench_compute_quality_torch.py`.

### JAX environment (`venv-nfgt`)

```bash
python -m venv venv-nfgt
source venv-nfgt/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r external/nfg_transformer/requirements.txt
python -m pip install --no-build-isolation -e external/nfg_transformer

python - <<'PY'
import jax
import haiku
import optax
import nfg_transformer
import pandas
import sklearn
print("JAX devices:", jax.devices())
print("nfg_transformer:", nfg_transformer.__file__)
PY
```

Used by: `train_nfg_transformer.py`, `train_nes_marris.py`,
`bench_compute_quality_jax.py`, `eval_size_ood_nfgt.py`,
`generate_eis_testsets.py`, `plot_nfgt_figure4.py`,
and the `fetch_*` plot data-pulling helpers.

The `external/nfg_transformer/requirements.txt` file pins the JAX / Haiku /
Optax-side stack used by the dissertation scripts. It installs
`jax[cuda12]==0.4.29`; on a GPU reviewer machine the verification snippet
above should list a GPU JAX device.

### GPU

Every training and evaluation script runs as a plain `python …` command on
a single GPU. The PyTorch scripts auto-detect CUDA
(`torch.cuda.is_available()`); the JAX scripts pick up whatever JAX backend
is installed in `venv-nfgt`. No `--device` flag or scheduler is required.
On a GPU box, the verification snippets above should report a CUDA GPU for
PyTorch and a GPU device for JAX. If JAX reports CPU only, the JAX environment
is not ready for the NfgTransformer/NES path.

## Quick reviewer smoke test

These commands are not report-scale runs. They check that the submission can
generate data, train the main entry points briefly, and write outputs from a
clean unzip. For short tests, keep `--warmup-steps` smaller than
`--max-updates`.

```bash
# Data generation uses the JAX/NfgTransformer environment.
# Generate the canonical 2P files needed by the examples and figure scripts.
source venv-nfgt/bin/activate
python scripts/data/generate_eis_testsets.py \
    --sizes 5 16 64 --n-games 10000 --seed 0 --out-dir data/eis
python scripts/data/generate_eis_testsets.py \
    --sizes 5 --num-players 3 --n-games 256 --seed 0 --out-dir data/eis

# PyTorch-side smoke runs.
source venv/bin/activate
python scripts/train/train_nargnn_eis.py \
    --dim 5 --hidden 32 --heads 4 --num-steps 8 \
    --batch-size 8 --max-updates 5 --warmup-steps 2 --eval-every 5 \
    --test-set-path data/eis/eis_T5_n10000_s0.npz \
    --no-wandb --no-resume --results-dir results/smoke/nargnn2p
python scripts/train/train_nargnn_3p_eis.py \
    --variant triadic --dim 5 --hidden 32 --heads 4 --num-steps 4 \
    --batch-size 2 --max-updates 5 --warmup-steps 2 --eval-every 5 \
    --test-set-path data/eis/eis_T5x5x5_n256_s0.npz \
    --no-wandb --no-resume --results-dir results/smoke/nargnn3p
python scripts/train/train_mlp_eis.py \
    --variant mlp21 --dim 5 --batch-size 8 --max-updates 5 \
    --warmup-steps 2 --eval-every 5 \
    --test-set data/eis/eis_T5_n10000_s0.npz \
    --no-wandb --no-resume --results-dir results/smoke/mlp21

# JAX-side smoke runs.
source venv-nfgt/bin/activate
python scripts/train/train_nes_marris.py \
    --game-type marris_eis --dim 5 --batch-size 8 \
    --max-updates 5 --warmup-steps 2 --eval-every 5 \
    --test-set-path data/eis/eis_T5_n10000_s0.npz \
    --no-wandb --no-resume --results-dir results/smoke/nes
python scripts/train/train_nfg_transformer.py \
    --game-type marris_eis --dim 5 \
    --num-blocks 2 --num-action-channels 16 --num-self-attend-per-block 1 \
    --num-heads 4 --batch-size 4 --max-updates 5 --warmup-steps 2 \
    --eval-every 5 --test-samples 128 \
    --test-set-path data/eis/eis_T5_n10000_s0.npz \
    --no-wandb --no-resume --results-dir results/smoke/nfgt
```

## Reproducing the report

### 1. Regenerate the frozen EIS test sets

All evaluation uses fixed test sets of $10^{4}$ games per action-set size,
drawn at seed 0:

```bash
source venv-nfgt/bin/activate
python scripts/data/generate_eis_testsets.py \
    --sizes 5 16 32 64 128 \
    --n-games 10000 --seed 0 --out-dir data/eis

python scripts/data/generate_eis_testsets.py \
    --sizes 8 16 --num-players 3 \
    --n-games 10000 --seed 0 --out-dir data/eis
```

Output: `data/eis/eis_T{T}_n10000_s0.npz` for the two-player sizes and
`data/eis/eis_T{T}x{T}x{T}_n10000_s0.npz` for the three-player sizes.

### 2. Train a representative model

A single representative invocation for each main-text method follows.
Every script writes per-run JSON files under `results/exp_*/` and (if
configured) logs to W&B. Final cell values are read from the
`"final"` block of each run summary JSON, e.g.
`results/exp_v62_h12_k30_T16/nargnn_T16_D32_H12_K30_s42.json`.

```bash
# NAR-GT (2P): the H=12, K=30 specialist row in Table 5.3
source venv/bin/activate
python scripts/train/train_nargnn_eis.py \
    --dim 16 --hidden 32 --heads 12 --num-steps 30 \
    --batch-size 32 --max-updates 200000 \
    --peak-lr 1e-4 --warmup-steps 1000 \
    --test-set-path data/eis/eis_T16_n10000_s0.npz \
    --seed 42 --results-dir results/exp_v62_h12_k30_T16

# MLP21 baseline at T=16 (Table 5.1).  Use --variant mlp23 or equivariant
# for the other two MLP rows.
python scripts/train/train_mlp_eis.py \
    --variant mlp21 --dim 16 --batch-size 32 \
    --max-updates 200000 --peak-lr 1e-4 \
    --test-set data/eis/eis_T16_n10000_s0.npz \
    --seed 42 --results-dir results/exp_mlp21_T16

# NES baseline at T=16 (Table 5.1)
source venv-nfgt/bin/activate
python scripts/train/train_nes_marris.py \
    --game-type marris_eis --dim 16 \
    --batch-size 32 --max-updates 200000 \
    --peak-lr 1e-4 \
    --test-set-path data/eis/eis_T16_n10000_s0.npz \
    --seed 42 --results-dir results/exp_nes_T16

# NfgTransformer baseline (D=72, K=8, A=1, H=8) at T=16
python scripts/train/train_nfg_transformer.py \
    --game-type marris_eis --dim 16 \
    --num-blocks 8 --num-action-channels 72 \
    --num-self-attend-per-block 1 --num-heads 8 \
    --batch-size 32 --max-updates 200000 \
    --test-set-path data/eis/eis_T16_n10000_s0.npz \
    --seed 42 --results-dir results/exp_nfgt_T16
```

For NAR-GT with a classical-trace teacher (Table 5.5, the trace
supervision results), add for example:

```bash
python scripts/train/train_nargnn_eis.py \
    --dim 16 --hidden 32 --heads 4 --num-steps 30 \
    --batch-size 32 --max-updates 200000 \
    --peak-lr 1e-4 --warmup-steps 1000 \
    --test-set-path data/eis/eis_T16_n10000_s0.npz \
    --algo-trace-source fp --algo-hint-weight 0.2 \
    --algo-hint-decay-schedule cosine --algo-hint-decay-end-step 5000 \
    --seed 42 --results-dir results/exp_v62_h4_k30_T16_fp_decay
```

Substitute `fp` with `omwu` or `rmplus` for the NAR-OMWU / NAR-RM+ rows.
For OMWU at T = 16 add `--algo-hint-eta 0.05`.  Omit the `--algo-hint-decay-*`
flags to get the fixed-trace variant.

For a NAR-GT generalist rather than a specialist, add the multi-size training
flag. This is the Chapter 5 OOD setting:

```bash
source venv/bin/activate
python scripts/train/train_nargnn_eis.py \
    --dim 16 --dims 5 8 12 16 \
    --hidden 32 --heads 4 --num-steps 30 \
    --batch-size 32 --max-updates 50000 \
    --peak-lr 1e-4 --warmup-steps 1000 \
    --test-set-path data/eis/eis_T16_n10000_s0.npz \
    --seed 42 --results-dir results/exp_nargnn_h4_k30_generalist
```

Use `--heads 12` for the H12 generalist comparison in Table 5.8.

For the 3P NAR-GT (Table 5.4) the entry point is
`scripts/train/train_nargnn_3p_eis.py`, which is a separate script (the 2P
and 3P trainers do not share a `--num-players` flag).  Example:

```bash
python scripts/train/train_nargnn_3p_eis.py \
    --variant triadic --dim 16 \
    --hidden 32 --heads 4 --num-steps 30 \
    --batch-size 32 --max-updates 200000 \
    --peak-lr 1e-4 --warmup-steps 1000 \
    --test-set-path data/eis/eis_T16x16x16_n10000_s0.npz \
    --seed 42 --results-dir results/exp_nargnn_3p_eis
```

For the 3P MLP baselines, pass `--num-players 3` and use the
`T16x16x16` test set. The 3P Equivariant MLP additionally requires
`--allow-experimental-equivariant`. For 3P NES and NfgT, also pass
`--game-type marris_eis`.

### 3. Evaluate

In most of the dissertation, the final NE gap reported in a table is the
training-time `"final"` value (already in the JSON written by the training
script above). Two evaluations that are separate from training:

```bash
# Per-step rollouts past K_train  (Figures 5.2 / 5.3).  Action-set size is
# read from the test-set file; --k-test-max sets the rollout horizon.
source venv/bin/activate
python scripts/eval/eval_per_step_acceleration.py \
    --checkpoint results/exp_v62_h4_k30_T16_fp_decay/nargnn_T16_D32_H4_K30_s42_params.pt \
    --test-set-path data/eis/eis_T16_n10000_s0.npz \
    --teacher fp --k-test-max 130 \
    --output-json results/per_step/h4_k30_T16_fp_decay.json

# Classical-solver per-iteration trajectories (Table 5.5 classical rows
# and the classical curves in Figs 5.2 / 5.3).
python scripts/eval/eval_solver_per_iter.py \
    --teacher fp --k-iter 130 \
    --test-set-path data/eis/eis_T16_n10000_s0.npz \
    --output-json results/figures/solvers/solver_fp_T16_K130.json

# Test-time τ sweep  (Figure 5.6 / Table 5.6).  One eval-T per invocation;
# repeat for each target OOD size.
python scripts/eval/attention_temperature_sweep.py \
    --checkpoint results/exp_v62_h4_k30_T16/nargnn_T16_D32_H4_K30_s42_params.pt \
    --eis-path data/eis/eis_T64_n10000_s0.npz --eval-T 64 \
    --hidden 32 --heads 4 --steps 30 \
    --taus 0.3 0.5 0.7 0.9 1.0 1.5 \
    --output-json results/tau_sweep/h4_k30_T16_at_T64.json
```

### 4. Plot

Each figure script reads JSON or CSV input from one of the scripts above
and writes a PDF/PNG. Examples:

```bash
# Figure 5.0 — baseline learning curves.  The fetch step pulls the per-run
# curves from Weights & Biases; the plot step reads the resulting CSV.
python scripts/plots/fetch_baselines_eis_curves.py \
    --wandb-project NAR-GT-eis-matched \
    --out results/figures/learning_curves/baselines_eis_curves.csv
python scripts/plots/plot_baselines_eis_figure.py \
    --csv results/figures/learning_curves/baselines_eis_curves.csv \
    --out results/figures/baselines_learning_curves_eis.pdf

# Figure 5.2 — fixed-trace NAR-vs-solver grid.  --variant 'baseline' for the
# fixed-trace figure; 'decay' for Fig 5.3.  --input-dir points at the parent
# of the per-step JSONs from eval_per_step_acceleration.py and the solver
# JSONs from eval_solver_per_iter.py.
python scripts/plots/plot_nar_vs_solver_pairs_grid.py \
    --variant baseline --input-dir results/figures \
    --output-path results/figures/nar_vs_solver_pairs_grid.pdf

# Figure 5.6 — τ sweep across recipes.  The plot script reads JSONs from
# results/eval/temp_sweep/ (the default output of run_multi_seed_tau_sweep.py
# / attention_temperature_sweep.py).
python scripts/plots/plot_tau_sweep_multicell.py \
    --output-path results/figures/tau_sweep_multicell_linear.pdf

# EIS sample illustration.
python scripts/plots/plot_eis_samples.py \
    --eis-dir data/eis --out-dir results/figures/eis_samples

# Attention dispersion diagnostic.
python scripts/plots/plot_attention_dispersion_diagnostic.py \
    --input-dir results/eval/logit_diag \
    --output-path results/figures/ood/attention_dispersion_diagnostic.pdf
```

The figure files in the dissertation source tree are produced by these
scripts; the dissertation LaTeX itself is not part of this submission.

## Optional: SLURM batch scripts

The direct `python …` commands above are the primary way to run the code.
The `slurm/` directory is supplementary: it contains the batch files used
on an A100-80GB SLURM GPU cluster for the dissertation runs. They are useful
in two cases — to inspect the large-run hyperparameters, or to schedule
equivalent runs on a SLURM cluster.
Each script is a thin wrapper that loads GPU/Python modules, activates the right
venv, and calls one of the training entry points already documented above.

| File                                | Wraps                                                                     |
|-------------------------------------|---------------------------------------------------------------------------|
| `exp_nargnn_eis_scaled.sh`          | 2P NAR-GT — every specialist / generalist / trace / decay variant via env |
| `exp_nargnn_3p_eis.sh`              | 3P NAR-GT (triadic hypergraph)                                            |
| `exp_v72_wider_generalists.sh`      | H = 12 wider-mixture generalists                                          |
| `exp_v73_k100_specialists.sh`       | H = 12 K = 100 specialists                                                |
| `exp_v50_mlp_eis_matched.sh`        | MLP21 / MLP23 / Equivariant-MLP baselines (2P)                            |
| `exp_mlp_3p_eis.sh`                 | MLP baselines (3P)                                                        |
| `exp_nes_baseline_retrain.sh`       | NES baseline (2P)                                                         |
| `exp_nes_3p_baseline.sh`            | NES baseline (3P)                                                         |
| `exp_nfgt_baseline_retrain.sh`      | NfgTransformer baseline (2P specialist)                                   |
| `exp_nfgt_3p_baseline.sh`           | NfgTransformer baseline (3P)                                              |
| `setup.sh`                          | One-time SLURM environment bootstrap                                      |

The compute-quality measurements that feed Fig 5.1 come from
`scripts/eval/bench_compute_quality_{torch,jax}.py`, invoked directly on a
GPU (no SLURM wrapper).

The **NfgTransformer generalist** used in the §5.6 OOD comparison was launched
ad-hoc with no committed SLURM wrapper. The direct invocation is:

```bash
source venv-nfgt/bin/activate
python scripts/train/train_nfg_transformer.py \
    --game-type marris_eis --dim 16 --dims 5 8 12 16 \
    --num-blocks 8 --num-action-channels 72 --num-self-attend-per-block 1 \
    --num-heads 8 --batch-size 32 --max-updates 200000 \
    --test-set-path data/eis/eis_T16_n10000_s0.npz \
    --seed 42 --results-dir results/exp_nfgt_generalist
```

## Excluded from this submission

- Trained model checkpoints (regenerate via the SLURM / `train_*.py` entry points).
- Cached evaluation JSONs, per-figure CSVs, and W&B logs (regenerable by the eval / plot scripts).
- Frozen EIS test sets (regenerate via `scripts/data/generate_eis_testsets.py`; deterministic at seed 0).
- The dissertation LaTeX source and the workshop-paper code.
- Working notes and project briefs used during development.
- Training and SLURM scripts that did not contribute to the dissertation tables or figures.
