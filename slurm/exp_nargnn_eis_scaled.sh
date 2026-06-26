#!/bin/bash
#SBATCH -J exp_nargnn_eis
#SBATCH -A GPU_ACCOUNT
#SBATCH -p ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --mem=24G
#SBATCH --array=0-0
#SBATCH -o slurm/logs/exp_nargnn_eis_%A_%a.out
#SBATCH -e slurm/logs/exp_nargnn_eis_%A_%a.err

set -euo pipefail

. /etc/profile.d/modules.sh
module purge
module load rhel8/default-amp
module load python/3.11.0-icl

cd "$SLURM_SUBMIT_DIR"
# Activate the PyTorch+PyG venv. See README for one-time setup.
source venv/bin/activate
export PYTHONUNBUFFERED=1

# NAR-GT 2P EIS training wrapper. Defaults match the report-scale H12/K30 run.
# Override the variables below before sbatch for specialists, generalists, or
# trace-teacher variants.
SEED="${SEED:-42}"
DIM="${DIM:-5}"
MAX_UPDATES="${MAX_UPDATES:-200000}"
BATCH_SIZE="${BATCH_SIZE:-32}"
PEAK_LR="${PEAK_LR:-0.0001}"
WARMUP_STEPS="${WARMUP_STEPS:-1000}"
EVAL_EVERY="${EVAL_EVERY:-1000}"
HIDDEN="${HIDDEN:-32}"
HEADS="${HEADS:-12}"
NUM_STEPS="${NUM_STEPS:-30}"
INTERMEDIATE_LOSS_WEIGHT="${INTERMEDIATE_LOSS_WEIGHT:-0.5}"
# Weight on the final-step Nash-gap term. Set to 0 for trace-only runs.
FINAL_NASH_GAP_WEIGHT="${FINAL_NASH_GAP_WEIGHT:-1.0}"
# Algorithm-trace supervision source: none, fp, omwu, omwu_cesaro, rmplus, or ts.
ALGO_TRACE_SOURCE="${ALGO_TRACE_SOURCE:-none}"
ALGO_HINT_WEIGHT="${ALGO_HINT_WEIGHT:-0.0}"
# Optional linear decay endpoint for the algorithm-trace hint weight.
ALGO_HINT_WEIGHT_END="${ALGO_HINT_WEIGHT_END:-}"
ALGO_HINT_ETA="${ALGO_HINT_ETA:-0.1}"
ALGO_TEACHER_STRIDE="${ALGO_TEACHER_STRIDE:-1}"
TS_POOL_PATH="${TS_POOL_PATH:-}"

L1_TAG=$(python -c "v=$INTERMEDIATE_LOSS_WEIGHT; print(f'{v:g}'.replace('.', 'p'))")
if [ "$ALGO_TRACE_SOURCE" = "none" ]; then
    RUN_TAG="${RUN_TAG:-nargnn_D${HIDDEN}_H${HEADS}_K${NUM_STEPS}_intermed_l1_${L1_TAG}_${MAX_UPDATES}}"
else
    L2_TAG=$(python -c "v=$ALGO_HINT_WEIGHT; print(f'{v:g}'.replace('.', 'p'))")
    STRIDE_TAG=""
    if [ "$ALGO_TEACHER_STRIDE" != "1" ]; then
        STRIDE_TAG="_str${ALGO_TEACHER_STRIDE}"
    fi
    RUN_TAG="${RUN_TAG:-nargnn_D${HIDDEN}_H${HEADS}_K${NUM_STEPS}_${ALGO_TRACE_SOURCE}${STRIDE_TAG}_l1_${L1_TAG}_lh_${L2_TAG}_${MAX_UPDATES}}"
fi
WANDB_PROJECT="${WANDB_PROJECT:-NAR-GT-nar-design}"
# Experiment-group tag for wandb filtering/grouping (sets run group + config field).
EXP_GROUP="${EXP_GROUP:-}"
TEST_SET_PATH="${TEST_SET_PATH:-data/eis/eis_T${DIM}_n10000_s0.npz}"
RESULTS_DIR="${RESULTS_DIR:-results/exp_nargnn_eis_scaled}"

mkdir -p "$RESULTS_DIR"
mkdir -p slurm/logs

echo "Exp NARGNN EIS scaled | seed=$SEED | T=$DIM"
echo "  D=$HIDDEN  H=$HEADS  K=$NUM_STEPS  emb=$((HIDDEN * HEADS))"
echo "  max_updates=$MAX_UPDATES batch=$BATCH_SIZE peak_lr=$PEAK_LR"
echo "  intermediate_loss_weight (lambda_1) = $INTERMEDIATE_LOSS_WEIGHT"
echo "  final_nash_gap_weight = $FINAL_NASH_GAP_WEIGHT"
echo "  algo_trace_source = $ALGO_TRACE_SOURCE  hint_weight = $ALGO_HINT_WEIGHT  hint_eta = $ALGO_HINT_ETA  teacher_stride = $ALGO_TEACHER_STRIDE"
if [ "$ALGO_TRACE_SOURCE" = "ts" ]; then
    echo "  ts_pool_path = $TS_POOL_PATH"
fi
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

EXTRA_ARGS=""
if [ "$ALGO_TRACE_SOURCE" != "none" ]; then
    EXTRA_ARGS="--algo-trace-source $ALGO_TRACE_SOURCE --algo-hint-weight $ALGO_HINT_WEIGHT --algo-hint-eta $ALGO_HINT_ETA --teacher-stride $ALGO_TEACHER_STRIDE"
    if [ -n "$ALGO_HINT_WEIGHT_END" ]; then
        EXTRA_ARGS="$EXTRA_ARGS --algo-hint-weight-end $ALGO_HINT_WEIGHT_END"
    fi
fi
if [ "$ALGO_TRACE_SOURCE" = "ts" ] && [ -n "$TS_POOL_PATH" ]; then
    EXTRA_ARGS="$EXTRA_ARGS --ts-pool-path $TS_POOL_PATH"
fi

python -u scripts/train/train_nargnn_eis.py \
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
    --run-tag "$RUN_TAG" \
    --exp-group "$EXP_GROUP" \
    $EXTRA_ARGS

echo "Exp NARGNN EIS scaled completed | seed $SEED | T $DIM | source $ALGO_TRACE_SOURCE"
echo "Finished: $(date --iso-8601=seconds)"
