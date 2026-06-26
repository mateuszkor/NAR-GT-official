#!/bin/bash
#SBATCH -J nes_3p_baseline
#SBATCH -A GPU_ACCOUNT
#SBATCH -p ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --mem=32G
#SBATCH -o slurm/logs/nes_3p_baseline_%j.out
#SBATCH -e slurm/logs/nes_3p_baseline_%j.err

set -euo pipefail

. /etc/profile.d/modules.sh
module purge
module load rhel8/default-amp
module load python/3.11.0-icl

cd "$SLURM_SUBMIT_DIR"
source venv-nfgt/bin/activate
export PYTHONUNBUFFERED=1

# NES (Marris 2022 / Liu 2024 App. B.1) on 3-player EIS games.
# Same architecture as the 2P baseline (exp_nes_baseline_retrain.sh):
#   4 P2P x 128ch + 1 P2D x 256ch + 4 D2D x 256ch, no BN, no Softplus,
#   AdamW (wd 0.1), peak LR 1e-4, cosine schedule.
# N-player generalisation uses the flat NES path (player_axis=False).
# Payoff-to-payoff layers operate on the joint-action structure, and each
# player gets its own payoff-to-dual + dual-to-dual stack.
# Batch 32 for protocol parity with the other 3P baselines (NARGNN
# triadic, NfgT). Max-updates 80000 to match their step budget.
# Example:
#   sbatch slurm/exp_nes_3p_baseline.sh
#   DIM=16 sbatch --time=12:00:00 --mem=64G slurm/exp_nes_3p_baseline.sh

SEED="${SEED:-42}"
DIM="${DIM:-8}"
NUM_PLAYERS="${NUM_PLAYERS:-3}"
MAX_UPDATES="${MAX_UPDATES:-80000}"
BATCH_SIZE="${BATCH_SIZE:-32}"
PEAK_LR="${PEAK_LR:-0.0001}"
WARMUP_STEPS="${WARMUP_STEPS:-1000}"
EVAL_EVERY="${EVAL_EVERY:-1000}"

# NES Default (Liu B.1 spec), same as 2P baseline.
NES_NUM_P2P="${NES_NUM_P2P:-4}"
NES_NUM_D2D="${NES_NUM_D2D:-4}"
NES_P2P_CHANNELS="${NES_P2P_CHANNELS:-128}"
NES_DUAL_CHANNELS="${NES_DUAL_CHANNELS:-256}"
NES_CELL_EMBED="${NES_CELL_EMBED:-128}"

OPTIMISER="${OPTIMISER:-adamw}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.1}"

WANDB_PROJECT="${WANDB_PROJECT:-NAR-GT-3p}"
SIZE_TAG=$(python -c "print('x'.join(['$DIM'] * $NUM_PLAYERS))")
TEST_SET_PATH="${TEST_SET_PATH:-data/eis/eis_T${SIZE_TAG}_n10000_s0.npz}"
RESULTS_DIR="${RESULTS_DIR:-results/exp_nes_3p_baseline}"
RUN_TAG="${RUN_TAG:-nes_3p_baseline_${MAX_UPDATES}}"

mkdir -p "$RESULTS_DIR"
mkdir -p slurm/logs

echo "Exp NES 3P baseline | num_players=$NUM_PLAYERS seed=$SEED T=$DIM"
echo "  P2P layers=$NES_NUM_P2P chans=$NES_P2P_CHANNELS"
echo "  D2D layers=$NES_NUM_D2D chans=$NES_DUAL_CHANNELS  cell_embed=$NES_CELL_EMBED"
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

if [ ! -f "$TEST_SET_PATH" ]; then
    echo "FAIL: test set $TEST_SET_PATH not found."
    echo "Generate via:"
    echo "  venv-nfgt/bin/python scripts/data/generate_eis_testsets.py \\"
    echo "      --sizes $DIM --num-players $NUM_PLAYERS --n-games 10000 --seed 0"
    exit 1
fi

python -u scripts/train/train_nes_marris.py \
    --game-type marris_eis \
    --num-players "$NUM_PLAYERS" \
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

echo "Exp NES 3P baseline completed | seed $SEED | T $DIM | N $NUM_PLAYERS"
echo "Finished: $(date --iso-8601=seconds)"
