#!/bin/bash
#SBATCH -J exp_v72_wider_gen
#SBATCH -A GPU_ACCOUNT
#SBATCH -p ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --mem=24G
#SBATCH --array=0-3
#SBATCH -o slurm/logs/exp_v72_%A_%a.out
#SBATCH -e slurm/logs/exp_v72_%A_%a.err

set -euo pipefail

. /etc/profile.d/modules.sh
module purge
module load rhel8/default-amp
module load python/3.11.0-icl

cd "$SLURM_SUBMIT_DIR"
source venv/bin/activate
export PYTHONUNBUFFERED=1

# Wider-range generalist NAR-GT trainings on EIS, matched 50k budget.
# Four array tasks (seed 42, K=30, --dims 5 8 12 16 32):
#   0: no trace
#   1: decay + FP trace,    lambda_hint cosine-decayed 0.2 -> 0 by step 5000
#   2: decay + OMWU trace,  lambda_hint cosine-decayed 0.2 -> 0 by step 5000, eta=0.05
#   3: decay + RM+ trace,   lambda_hint cosine-decayed 0.2 -> 0 by step 5000

SEED="${SEED:-42}"
DIM_EVAL="${DIM_EVAL:-16}"
MAX_UPDATES="${MAX_UPDATES:-50000}"
BATCH_SIZE="${BATCH_SIZE:-32}"
PEAK_LR="${PEAK_LR:-0.0001}"
WARMUP_STEPS="${WARMUP_STEPS:-1000}"
EVAL_EVERY="${EVAL_EVERY:-1000}"
HIDDEN="${HIDDEN:-32}"
HEADS="${HEADS:-12}"
NUM_STEPS="${NUM_STEPS:-30}"
INTERMEDIATE_LOSS_WEIGHT="${INTERMEDIATE_LOSS_WEIGHT:-0.5}"
FINAL_NASH_GAP_WEIGHT="${FINAL_NASH_GAP_WEIGHT:-1.0}"
DIMS="${DIMS:-5 8 12 16 32}"
DIMS_TAG="${DIMS_TAG:-T5_8_12_16_32}"
ALGO_HINT_WEIGHT="${ALGO_HINT_WEIGHT:-0.2}"
ALGO_HINT_DECAY_SCHEDULE="${ALGO_HINT_DECAY_SCHEDULE:-cosine}"
ALGO_HINT_DECAY_END_STEP="${ALGO_HINT_DECAY_END_STEP:-5000}"
ALGO_HINT_DECAY_FLOOR="${ALGO_HINT_DECAY_FLOOR:-0.0}"

WANDB_PROJECT="${WANDB_PROJECT:-NAR-GT-nar-design}"
EXP_GROUP="${EXP_GROUP:-v72_wider_generalists}"
TEST_SET_PATH="${TEST_SET_PATH:-data/eis/eis_T${DIM_EVAL}_n10000_s0.npz}"
RESULTS_DIR="${RESULTS_DIR:-results/exp_v72_wider_generalists}"

mkdir -p "$RESULTS_DIR"
mkdir -p slurm/logs

case "${SLURM_ARRAY_TASK_ID:-0}" in
    0)
        ARM="no_trace"
        ALGO_TRACE_SOURCE="none"
        RUN_TAG="gen_no_trace_K30_${DIMS_TAG}_s${SEED}"
        ;;
    1)
        ARM="decay_FP"
        ALGO_TRACE_SOURCE="fp"
        ALGO_HINT_ETA="0.1"
        RUN_TAG="gen_decay_FP_K30_${DIMS_TAG}_s${SEED}"
        ;;
    2)
        ARM="decay_OMWU"
        ALGO_TRACE_SOURCE="omwu"
        ALGO_HINT_ETA="0.05"
        RUN_TAG="gen_decay_OMWU_K30_${DIMS_TAG}_s${SEED}"
        ;;
    3)
        ARM="decay_RMPLUS"
        ALGO_TRACE_SOURCE="rmplus"
        ALGO_HINT_ETA="0.1"
        RUN_TAG="gen_decay_RMPLUS_K30_${DIMS_TAG}_s${SEED}"
        ;;
    *)
        echo "FAIL: unknown SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID:-unset}"
        exit 1
        ;;
esac

echo "Exp wider generalist | arm=$ARM | seed=$SEED"
echo "  D=$HIDDEN  H=$HEADS  K=$NUM_STEPS  dims=$DIMS  (eval @ T=$DIM_EVAL)"
echo "  max_updates=$MAX_UPDATES batch=$BATCH_SIZE peak_lr=$PEAK_LR"
echo "  algo_trace_source=$ALGO_TRACE_SOURCE  hint_weight=$ALGO_HINT_WEIGHT"
if [ "$ALGO_TRACE_SOURCE" != "none" ]; then
    echo "  decay_schedule=$ALGO_HINT_DECAY_SCHEDULE  decay_end_step=$ALGO_HINT_DECAY_END_STEP  decay_floor=$ALGO_HINT_DECAY_FLOOR"
    echo "  hint_eta=$ALGO_HINT_ETA"
fi
echo "  run_tag : $RUN_TAG"
echo "  Node: $(hostname)"
echo "  Started: $(date --iso-8601=seconds)"
nvidia-smi || { echo "FAIL: nvidia-smi reports no GPU on this node."; exit 1; }

python -u -c "
import torch
if not torch.cuda.is_available():
    raise SystemExit('PyTorch cannot see a CUDA device')
print('cuda OK:', torch.cuda.get_device_name(0))
"

EXTRA_ARGS=""
if [ "$ALGO_TRACE_SOURCE" != "none" ]; then
    EXTRA_ARGS="--algo-trace-source $ALGO_TRACE_SOURCE \
        --algo-hint-weight $ALGO_HINT_WEIGHT \
        --algo-hint-eta $ALGO_HINT_ETA \
        --algo-hint-decay-schedule $ALGO_HINT_DECAY_SCHEDULE \
        --algo-hint-decay-end-step $ALGO_HINT_DECAY_END_STEP \
        --algo-hint-decay-floor $ALGO_HINT_DECAY_FLOOR"
fi

python -u scripts/train/train_nargnn_eis.py \
    --dim "$DIM_EVAL" \
    --dims $DIMS \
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
    --run-tag "$RUN_TAG" \
    --exp-group "$EXP_GROUP" \
    $EXTRA_ARGS

echo "Exp wider generalist arm=$ARM completed | seed $SEED | dims $DIMS"
echo "Finished: $(date --iso-8601=seconds)"
