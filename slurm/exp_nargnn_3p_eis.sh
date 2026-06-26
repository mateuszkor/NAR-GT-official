#!/bin/bash
#SBATCH -J exp_nargnn_3p_eis
#SBATCH -A GPU_ACCOUNT
#SBATCH -p ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --mem=24G
#SBATCH --array=0-0
#SBATCH -o slurm/logs/exp_nargnn_3p_eis_%A_%a.out
#SBATCH -e slurm/logs/exp_nargnn_3p_eis_%A_%a.err

set -euo pipefail

. /etc/profile.d/modules.sh
module purge
module load rhel8/default-amp
module load python/3.11.0-icl

cd "$SLURM_SUBMIT_DIR"
source venv/bin/activate
export PYTHONUNBUFFERED=1

# NAR-GT 3P EIS training wrapper.
#   - online EIS sampling (Marris L2-normalised, generalised to N=3)
#   - AdamW (wd 0.1), peak LR 1e-4, 1k warmup, cosine decay to 1%
#   - intermediate + final Nash-gap loss
#   - eval every 1k steps on a frozen 10k EIS test set
# Architecture variants (pick via VARIANT env var):
#   cells     : 3T action nodes + T^3 cell nodes; payoff triple on
#               cell<->action edges. NARGNN reused unchanged.
#   triadic   : No cells. Custom 3-arity hyperedge-attentional layer.
#   hyperconv : No cells. PyG HypergraphConv with attention.
# All three share the NARGNN scaffold (encoder + recurrent processor +
# GRU with input re-injection + per-node decoder) for direct comparison
# at fixed depth/width.
# Defaults use the triadic report-scale configuration unless overridden.

VARIANT="${VARIANT:-cells}"
SEED="${SEED:-42}"
DIM="${DIM:-8}"
MAX_UPDATES="${MAX_UPDATES:-200000}"
BATCH_SIZE="${BATCH_SIZE:-32}"
PEAK_LR="${PEAK_LR:-0.0001}"
WARMUP_STEPS="${WARMUP_STEPS:-1000}"
EVAL_EVERY="${EVAL_EVERY:-1000}"
HIDDEN="${HIDDEN:-32}"
HEADS="${HEADS:-4}"
NUM_STEPS="${NUM_STEPS:-30}"
INTERMEDIATE_LOSS_WEIGHT="${INTERMEDIATE_LOSS_WEIGHT:-0.5}"
FINAL_NASH_GAP_WEIGHT="${FINAL_NASH_GAP_WEIGHT:-1.0}"

L1_TAG=$(python -c "v=$INTERMEDIATE_LOSS_WEIGHT; print(f'{v:g}'.replace('.', 'p'))")
RUN_TAG="${RUN_TAG:-nargnn3p_${VARIANT}_D${HIDDEN}_H${HEADS}_K${NUM_STEPS}_intermed_l1_${L1_TAG}_${MAX_UPDATES}}"

WANDB_PROJECT="${WANDB_PROJECT:-NAR-GT-3p}"
TEST_SET_PATH="${TEST_SET_PATH:-data/eis/eis_T${DIM}x${DIM}x${DIM}_n10000_s0.npz}"
RESULTS_DIR="${RESULTS_DIR:-results/exp_nargnn_3p_eis}"

mkdir -p "$RESULTS_DIR"
mkdir -p slurm/logs

echo "Exp NARGNN 3P EIS | variant=$VARIANT | seed=$SEED | T=$DIM (3 players)"
echo "  D=$HIDDEN  H=$HEADS  K=$NUM_STEPS  emb=$((HIDDEN * HEADS))"
echo "  max_updates=$MAX_UPDATES  batch=$BATCH_SIZE  peak_lr=$PEAK_LR"
echo "  intermediate_loss_weight (lambda_1) = $INTERMEDIATE_LOSS_WEIGHT"
echo "  final_nash_gap_weight = $FINAL_NASH_GAP_WEIGHT"
echo "  test set: $TEST_SET_PATH"
echo "  run_tag : $RUN_TAG"
echo "  Node: $(hostname)"
echo "  Started: $(date --iso-8601=seconds)"
nvidia-smi || { echo "FAIL: nvidia-smi reports no GPU on this node."; exit 1; }

python -u -c "
import torch
print('torch.cuda.is_available:', torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit('PyTorch cannot see a CUDA device')
"

# Generate the frozen test set if it is missing.
if [ ! -f "$TEST_SET_PATH" ]; then
    echo "Test set missing, generating $TEST_SET_PATH ..."
    venv-nfgt/bin/python scripts/data/generate_eis_testsets.py \
        --sizes "$DIM" --num-players 3 --n-games 10000 --seed 0 \
        --out-dir "$(dirname "$TEST_SET_PATH")"
fi

python -u scripts/train/train_nargnn_3p_eis.py \
    --variant "$VARIANT" \
    --dim "$DIM" \
    --seed "$SEED" \
    --max-updates "$MAX_UPDATES" \
    --batch-size "$BATCH_SIZE" \
    --peak-lr "$PEAK_LR" \
    --warmup-steps "$WARMUP_STEPS" \
    --eval-every "$EVAL_EVERY" \
    --hidden "$HIDDEN" \
    --heads "$HEADS" \
    --num-steps "$NUM_STEPS" \
    --intermediate-loss-weight "$INTERMEDIATE_LOSS_WEIGHT" \
    --final-nash-gap-weight "$FINAL_NASH_GAP_WEIGHT" \
    --test-set-path "$TEST_SET_PATH" \
    --wandb-project "$WANDB_PROJECT" \
    --results-dir "$RESULTS_DIR" \
    --run-tag "$RUN_TAG"

echo "Exp NARGNN 3P EIS completed | variant $VARIANT | seed $SEED | T $DIM"
echo "Finished: $(date --iso-8601=seconds)"
