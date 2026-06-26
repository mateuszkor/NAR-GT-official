#!/bin/bash
#SBATCH -J exp_mlp_3p_eis
#SBATCH -A GPU_ACCOUNT
#SBATCH -p ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=03:30:00
#SBATCH --mem=32G
#SBATCH -o slurm/logs/exp_mlp_3p_eis_%j.out
#SBATCH -e slurm/logs/exp_mlp_3p_eis_%j.err

set -euo pipefail

. /etc/profile.d/modules.sh
module purge
module load rhel8/default-amp
module load python/3.11.0-icl

cd "$SLURM_SUBMIT_DIR"
source venv/bin/activate
export PYTHONUNBUFFERED=1

# MLP family baselines (mlp21 / mlp23 / equivariant) on 3-player EIS games.
# Defaults use a 5-layer, width-720 MLP with AdamW and a cosine schedule.
# Input dimension scales as N*T^N; at T=8, N=3 the input has 1536 elements.
# Batch size 32 matches the other 3P learned baselines.
# Choose variant via VARIANT env var. The 'equivariant' variant uses an
# N-player generalisation of the row/column sort whose equivariance for
# N>2 has not been formally validated -- ALLOW_EXPERIMENTAL=1 to opt in.
# Example:
#   VARIANT=mlp21 sbatch slurm/exp_mlp_3p_eis.sh
#   VARIANT=mlp23 SEED=43 sbatch slurm/exp_mlp_3p_eis.sh
#   VARIANT=equivariant ALLOW_EXPERIMENTAL=1 sbatch slurm/exp_mlp_3p_eis.sh

VARIANT="${VARIANT:-mlp21}"
SEED="${SEED:-42}"
DIM="${DIM:-8}"
NUM_PLAYERS="${NUM_PLAYERS:-3}"
HIDDEN_WIDTH="${HIDDEN_WIDTH:-720}"
NUM_HIDDEN_LAYERS="${NUM_HIDDEN_LAYERS:-5}"
MAX_UPDATES="${MAX_UPDATES:-80000}"
BATCH_SIZE="${BATCH_SIZE:-32}"
PEAK_LR="${PEAK_LR:-0.0001}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.1}"
WARMUP_STEPS="${WARMUP_STEPS:-1000}"
EVAL_EVERY="${EVAL_EVERY:-1000}"
ALLOW_EXPERIMENTAL="${ALLOW_EXPERIMENTAL:-0}"

# Wider parameter band for 3P T=8, where the first layer is about 1.1M params.
PARAM_BAND_MIN="${PARAM_BAND_MIN:-1500000}"
PARAM_BAND_MAX="${PARAM_BAND_MAX:-10000000}"

WANDB_PROJECT="${WANDB_PROJECT:-NAR-GT-3p}"
SIZE_TAG=$(python -c "print('x'.join(['$DIM'] * $NUM_PLAYERS))")
TEST_SET_PATH="${TEST_SET_PATH:-data/eis/eis_T${SIZE_TAG}_n10000_s0.npz}"
RESULTS_DIR="${RESULTS_DIR:-results/exp_mlp_3p_eis}"
RUN_TAG="${RUN_TAG:-mlp_3p_baseline_${MAX_UPDATES}}"

mkdir -p "$RESULTS_DIR"
mkdir -p slurm/logs

echo "Exp MLP 3P EIS | variant=$VARIANT seed=$SEED T=$DIM N=$NUM_PLAYERS"
echo "  arch: ${NUM_HIDDEN_LAYERS}L x $HIDDEN_WIDTH | batch=$BATCH_SIZE | updates=$MAX_UPDATES"
echo "  recipe: AdamW LR=$PEAK_LR cosine, wd=$WEIGHT_DECAY"
echo "  test set: $TEST_SET_PATH"
echo "  results dir: $RESULTS_DIR"
echo "  wandb project: $WANDB_PROJECT"
echo "  run tag: $RUN_TAG"
echo "  Node: $(hostname)"
echo "  Started: $(date --iso-8601=seconds)"
nvidia-smi || { echo "FAIL: nvidia-smi reports no GPU on this node."; exit 1; }

check_torch_gpu() {
    python -u -c "
import sys, torch
if not torch.cuda.is_available():
    sys.exit('PyTorch cannot see a CUDA device')
try:
    x = torch.zeros(1, device='cuda')
    del x; torch.cuda.empty_cache()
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
    echo "FAIL: PyTorch CUDA not usable after 3 attempts. Aborting."; exit 1
fi

if [ ! -f "$TEST_SET_PATH" ]; then
    echo "FAIL: test set $TEST_SET_PATH not found."
    echo "Generate via:"
    echo "  venv-nfgt/bin/python scripts/data/generate_eis_testsets.py \\"
    echo "      --sizes $DIM --num-players $NUM_PLAYERS --n-games 10000 --seed 0"
    exit 1
fi

EXTRA_FLAGS=""
if [ "$VARIANT" = "equivariant" ] && [ "$ALLOW_EXPERIMENTAL" = "1" ]; then
    EXTRA_FLAGS="--allow-experimental-equivariant"
fi

python -u scripts/train/train_mlp_eis.py \
    --variant "$VARIANT" \
    --dim "$DIM" \
    --num-players "$NUM_PLAYERS" \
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
    --results-dir "$RESULTS_DIR" \
    --run-tag "$RUN_TAG" \
    $EXTRA_FLAGS

echo "Exp MLP 3P EIS completed | variant=$VARIANT seed=$SEED T=$DIM"
echo "Finished: $(date --iso-8601=seconds)"
