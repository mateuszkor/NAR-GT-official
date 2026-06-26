#!/bin/bash
#SBATCH -J nes_baseline_retrain
#SBATCH -A GPU_ACCOUNT
#SBATCH -p ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --mem=24G
#SBATCH -o slurm/logs/nes_baseline_retrain_%j.out
#SBATCH -e slurm/logs/nes_baseline_retrain_%j.err

set -euo pipefail

. /etc/profile.d/modules.sh
module purge
module load rhel8/default-amp
module load python/3.11.0-icl

cd "$SLURM_SUBMIT_DIR"
source venv-nfgt/bin/activate
export PYTHONUNBUFFERED=1

# Train the NES baseline (Marris 2022 reimplementation per Liu 2024 App. B.1)
# on EIS games, saving params.pkl plus a config sidecar.
# Single job, single config — no array. Override DIM, SEED via env to pick
# the cell. Override --time, --mem at sbatch time for the larger T values.
# Example:
#   sbatch --export=ALL,DIM=5,SEED=42 slurm/exp_nes_baseline_retrain.sh
#   sbatch --time=08:00:00 --mem=32G --export=ALL,DIM=64,SEED=42 slurm/exp_nes_baseline_retrain.sh

SEED="${SEED:-42}"
DIM="${DIM:-5}"
MAX_UPDATES="${MAX_UPDATES:-200000}"
BATCH_SIZE="${BATCH_SIZE:-32}"
PEAK_LR="${PEAK_LR:-0.0001}"
WARMUP_STEPS="${WARMUP_STEPS:-1000}"
EVAL_EVERY="${EVAL_EVERY:-1000}"

# NES Default (Liu B.1 spec): 4 P2P × 128ch + 1 P2D × 256ch + 4 D2D × 256ch.
# No BatchNorm, no output Softplus (those are the "+ BN" / "+ Marris combo"
# variants from the baselines audit).
NES_NUM_P2P="${NES_NUM_P2P:-4}"
NES_NUM_D2D="${NES_NUM_D2D:-4}"
NES_P2P_CHANNELS="${NES_P2P_CHANNELS:-128}"
NES_DUAL_CHANNELS="${NES_DUAL_CHANNELS:-256}"
NES_CELL_EMBED="${NES_CELL_EMBED:-128}"

# Training-recipe defaults: AdamW, wd 0.1, peak LR 1e-4, cosine schedule.
OPTIMISER="${OPTIMISER:-adamw}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.1}"

WANDB_PROJECT="${WANDB_PROJECT:-NAR-GT-ood-baselines}"
TEST_SET_PATH="${TEST_SET_PATH:-data/eis/eis_T${DIM}_n10000_s0.npz}"
RESULTS_DIR="${RESULTS_DIR:-results/exp_baseline_retrains}"
RUN_TAG="${RUN_TAG:-nes_baseline_retrain_200k}"

mkdir -p "$RESULTS_DIR"
mkdir -p slurm/logs

echo "Exp NES baseline retrain | seed=$SEED | T=$DIM"
echo "  P2P layers=$NES_NUM_P2P chans=$NES_P2P_CHANNELS"
echo "  D2D layers=$NES_NUM_D2D chans=$NES_DUAL_CHANNELS"
echo "  cell_embed=$NES_CELL_EMBED"
echo "  max_updates=$MAX_UPDATES batch=$BATCH_SIZE peak_lr=$PEAK_LR"
echo "  optimiser=$OPTIMISER weight_decay=$WEIGHT_DECAY"
echo "  test set: $TEST_SET_PATH"
echo "  results dir: $RESULTS_DIR"
echo "  wandb project: $WANDB_PROJECT"
echo "  run tag: $RUN_TAG"
echo "  Node: $(hostname)"
echo "  Started: $(date --iso-8601=seconds)"
nvidia-smi || { echo "FAIL: nvidia-smi reports no GPU on this node."; exit 1; }

check_jax_gpu() {
    python -u -c "
import sys, jax
devs = jax.devices()
print('JAX devices:', devs)
print('platforms:', [d.platform for d in devs])
if not devs or devs[0].platform != 'gpu':
    sys.exit('JAX cannot see a CUDA device')
"
}
GPU_OK=false
for attempt in 1 2 3; do
    if check_jax_gpu; then GPU_OK=true; break; fi
    echo "JAX GPU init failed on attempt $attempt; sleeping 30s before retry..."
    sleep 30
done
if [ "$GPU_OK" != "true" ]; then
    echo "FAIL: JAX CUDA not usable after 3 attempts. Aborting."; exit 1
fi

python -u scripts/train/train_nes_marris.py \
    --game-type marris_eis \
    --dim "$DIM" \
    --seed "$SEED" \
    --max-updates "$MAX_UPDATES" \
    --batch-size "$BATCH_SIZE" \
    --peak-lr "$PEAK_LR" \
    --warmup-steps "$WARMUP_STEPS" \
    --eval-every "$EVAL_EVERY" \
    --num-p2p-layers "$NES_NUM_P2P" \
    --num-d2d-layers "$NES_NUM_D2D" \
    --p2p-channels "$NES_P2P_CHANNELS" \
    --dual-channels "$NES_DUAL_CHANNELS" \
    --cell-embed "$NES_CELL_EMBED" \
    --optimiser "$OPTIMISER" \
    --weight-decay "$WEIGHT_DECAY" \
    --test-set-path "$TEST_SET_PATH" \
    --wandb-project "$WANDB_PROJECT" \
    --results-dir "$RESULTS_DIR" \
    --run-tag "$RUN_TAG"

echo "Exp NES baseline retrain completed | seed $SEED | T $DIM"
echo "Finished: $(date --iso-8601=seconds)"
