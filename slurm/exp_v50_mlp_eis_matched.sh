#!/bin/bash
#SBATCH -J exp_v50_mlp
#SBATCH -A GPU_ACCOUNT
#SBATCH -p ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --mem=24G
#SBATCH --array=0-8
#SBATCH -o slurm/logs/exp_v50_mlp_%A_%a.out
#SBATCH -e slurm/logs/exp_v50_mlp_%A_%a.err

set -euo pipefail

. /etc/profile.d/modules.sh
module purge
module load rhel8/default-amp
module load python/3.11.0-icl

cd "$SLURM_SUBMIT_DIR"
source venv/bin/activate
export PYTHONUNBUFFERED=1

# MLP family baselines on the EIS test setting, size-matched at about 2M params (T=5).
# Array decodes (variant, seed) tuples. Default 3 variants x 3 seeds = 9 jobs.
# Array layout (NUM_SEEDS=3):
#   idx 0  = (mlp21, seed 42)
#   idx 1  = (mlp21, seed 43)
#   idx 2  = (mlp21, seed 44)
#   idx 3  = (mlp23, seed 42)
#   idx 4  = (mlp23, seed 43)
#   idx 5  = (mlp23, seed 44)
#   idx 6  = (equivariant, seed 42)
#   idx 7  = (equivariant, seed 43)
#   idx 8  = (equivariant, seed 44)
# To run at larger T, set DIM=16 or DIM=64 (test sets must exist at
# data/eis/eis_T{T}_n10000_s0.npz). The param-band auto-adjusts because
# MLPs scale as T^2 in their first layer.

VARIANTS=(mlp21 mlp23 equivariant)
SEEDS=(42 43 44)
NUM_SEEDS="${NUM_SEEDS:-3}"

VARIANT_IDX=$((SLURM_ARRAY_TASK_ID / NUM_SEEDS))
SEED_IDX=$((SLURM_ARRAY_TASK_ID % NUM_SEEDS))
VARIANT=${VARIANTS[$VARIANT_IDX]}
SEED=${SEEDS[$SEED_IDX]}

DIM="${DIM:-5}"
HIDDEN_WIDTH="${HIDDEN_WIDTH:-720}"
NUM_HIDDEN_LAYERS="${NUM_HIDDEN_LAYERS:-5}"
MAX_UPDATES="${MAX_UPDATES:-200000}"
BATCH_SIZE="${BATCH_SIZE:-32}"
PEAK_LR="${PEAK_LR:-0.0001}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.1}"
WARMUP_STEPS="${WARMUP_STEPS:-1000}"
EVAL_EVERY="${EVAL_EVERY:-1000}"

# Param band scales with T because MLPs are O(T^2) in their first layer.
# Defaults below correspond to 5L x 720 MLP at the stated T (~10% tolerance).
if [ -z "${PARAM_BAND_MIN:-}" ] || [ -z "${PARAM_BAND_MAX:-}" ]; then
    case "$DIM" in
        5)  PARAM_BAND_MIN="${PARAM_BAND_MIN:-1500000}"; PARAM_BAND_MAX="${PARAM_BAND_MAX:-2500000}" ;;
        16) PARAM_BAND_MIN="${PARAM_BAND_MIN:-2200000}"; PARAM_BAND_MAX="${PARAM_BAND_MAX:-2800000}" ;;
        64) PARAM_BAND_MIN="${PARAM_BAND_MIN:-7000000}"; PARAM_BAND_MAX="${PARAM_BAND_MAX:-9000000}" ;;
        *)  PARAM_BAND_MIN="${PARAM_BAND_MIN:-1000000}"; PARAM_BAND_MAX="${PARAM_BAND_MAX:-50000000}" ;;
    esac
fi

WANDB_PROJECT="${WANDB_PROJECT:-NAR-GT-eis-matched}"
TEST_SET_PATH="${TEST_SET_PATH:-data/eis/eis_T${DIM}_n10000_s0.npz}"
RESULTS_DIR="${RESULTS_DIR:-results/exp_v50_eis_matched}"

mkdir -p "$RESULTS_DIR"
mkdir -p slurm/logs

echo "Exp MLP EIS | array $SLURM_ARRAY_TASK_ID | variant=$VARIANT | seed=$SEED"
echo "  T=$DIM | arch: ${NUM_HIDDEN_LAYERS}L x $HIDDEN_WIDTH"
echo "  recipe: AdamW LR=$PEAK_LR cosine, wd=$WEIGHT_DECAY, batch=$BATCH_SIZE, updates=$MAX_UPDATES"
echo "  test set: $TEST_SET_PATH"
echo "  param band: [$PARAM_BAND_MIN, $PARAM_BAND_MAX]"
echo "  Node: $(hostname)"
echo "  Started: $(date --iso-8601=seconds)"
nvidia-smi || {
    echo "FAIL: nvidia-smi reports no GPU on this node. Aborting before walltime is consumed."
    exit 1
}

# Fast-fail if PyTorch cannot allocate on the GPU.
check_torch_gpu() {
    python -u -c "
import sys, torch
if not torch.cuda.is_available():
    sys.exit('PyTorch cannot see a CUDA device')
try:
    x = torch.zeros(1, device='cuda')
    del x
    torch.cuda.empty_cache()
except Exception as e:
    sys.exit(f'PyTorch CUDA allocation failed: {e}')
print(f'PyTorch CUDA OK: {torch.cuda.get_device_name(0)}')
"
}

GPU_OK=false
for attempt in 1 2 3; do
    if check_torch_gpu; then GPU_OK=true; break; fi
    echo "PyTorch GPU init failed on attempt $attempt; sleeping 30s before retry..."
    sleep 30
done
if [ "$GPU_OK" != "true" ]; then
    echo "FAIL: PyTorch CUDA not usable after 3 attempts. Aborting before walltime is consumed."
    exit 1
fi

python -u scripts/train/train_mlp_eis.py \
    --variant "$VARIANT" \
    --dim "$DIM" \
    --seed "$SEED" \
    --hidden-width "$HIDDEN_WIDTH" \
    --num-hidden-layers "$NUM_HIDDEN_LAYERS" \
    --max-updates "$MAX_UPDATES" \
    --batch-size "$BATCH_SIZE" \
    --peak-lr "$PEAK_LR" \
    --weight-decay "$WEIGHT_DECAY" \
    --warmup-steps "$WARMUP_STEPS" \
    --eval-every "$EVAL_EVERY" \
    --test-set "$TEST_SET_PATH" \
    --wandb-project "$WANDB_PROJECT" \
    --param-band-min "$PARAM_BAND_MIN" \
    --param-band-max "$PARAM_BAND_MAX" \
    --results-dir "$RESULTS_DIR"

echo "Exp MLP EIS completed | variant=$VARIANT | seed $SEED"
echo "Finished: $(date --iso-8601=seconds)"
