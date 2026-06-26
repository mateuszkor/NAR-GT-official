#!/bin/bash
#SBATCH -J nfgt_3p_baseline
#SBATCH -A GPU_ACCOUNT
#SBATCH -p ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --mem=32G
#SBATCH -o slurm/logs/nfgt_3p_baseline_%j.out
#SBATCH -e slurm/logs/nfgt_3p_baseline_%j.err

set -euo pipefail

. /etc/profile.d/modules.sh
module purge
module load rhel8/default-amp
module load python/3.11.0-icl

cd "$SLURM_SUBMIT_DIR"
source venv-nfgt/bin/activate
export PYTHONUNBUFFERED=1

# NfgT Liu 2024 reference architecture (K=8 D=72 A=1 H=8, ~1.55M params)
# trained on 3-player EIS games.
# Architecturally identical to the 2P run; only the input game changes
# from [B, 2, T, T] to [B, 3, T, T, T]. Liu's NfgTransformer network is
# N-player generic by construction (num_players = payoffs.shape[0]).
# Reduced batch (16 vs 32 at 2P) because 3P games have T^3 cell tokens
# vs T^2 — 8x more tokens at T=8 means halving batch to fit A100-80GB
# at the K=8 D=72 H=8 scale.
# Max updates match the budget used for the 3P NAR-GT runs.
# Example:
#   sbatch slurm/exp_nfgt_3p_baseline.sh
#   DIM=16 sbatch --time=24:00:00 --mem=64G slurm/exp_nfgt_3p_baseline.sh

SEED="${SEED:-42}"
DIM="${DIM:-8}"
NUM_PLAYERS="${NUM_PLAYERS:-3}"
MAX_UPDATES="${MAX_UPDATES:-80000}"
BATCH_SIZE="${BATCH_SIZE:-16}"
PEAK_LR="${PEAK_LR:-0.0001}"
WARMUP_STEPS="${WARMUP_STEPS:-1000}"
EVAL_EVERY="${EVAL_EVERY:-1000}"

# NfgT hyperparameters: Liu 2024 reference (K=8, D=72, A=1, H=8). Unshared
# blocks (no --share-blocks flag). Same architecture as the 2P baseline.
NFGT_NUM_BLOCKS="${NFGT_NUM_BLOCKS:-8}"
NFGT_NUM_ACTION_CHANNELS="${NFGT_NUM_ACTION_CHANNELS:-72}"
NFGT_NUM_SELF_ATTEND="${NFGT_NUM_SELF_ATTEND:-1}"
NFGT_NUM_HEADS="${NFGT_NUM_HEADS:-8}"

WANDB_PROJECT="${WANDB_PROJECT:-NAR-GT-3p}"
# Test-set filename for N>2: data/eis/eis_T{T}x{T}x...x{T}_n10000_s0.npz
SIZE_TAG=$(python -c "print('x'.join(['$DIM'] * $NUM_PLAYERS))")
TEST_SET_PATH="${TEST_SET_PATH:-data/eis/eis_T${SIZE_TAG}_n10000_s0.npz}"
RESULTS_DIR="${RESULTS_DIR:-results/exp_nfgt_3p_baseline}"
RUN_TAG="${RUN_TAG:-nfgt_3p_baseline_${MAX_UPDATES}}"

mkdir -p "$RESULTS_DIR"
mkdir -p slurm/logs

echo "Exp NfgT 3P baseline | num_players=$NUM_PLAYERS seed=$SEED T=$DIM"
echo "  K=$NFGT_NUM_BLOCKS D=$NFGT_NUM_ACTION_CHANNELS A=$NFGT_NUM_SELF_ATTEND H=$NFGT_NUM_HEADS"
echo "  max_updates=$MAX_UPDATES batch=$BATCH_SIZE peak_lr=$PEAK_LR"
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

if [ ! -f "$TEST_SET_PATH" ]; then
    echo "FAIL: test set $TEST_SET_PATH not found."
    echo "Generate via:"
    echo "  venv-nfgt/bin/python scripts/data/generate_eis_testsets.py \\"
    echo "      --sizes $DIM --num-players $NUM_PLAYERS --n-games 10000 --seed 0"
    exit 1
fi

python -u scripts/train/train_nfg_transformer.py \
    --game-type marris_eis \
    --num-players "$NUM_PLAYERS" \
    --dim "$DIM" \
    --seed "$SEED" \
    --max-updates "$MAX_UPDATES" \
    --batch-size "$BATCH_SIZE" \
    --peak-lr "$PEAK_LR" \
    --warmup-steps "$WARMUP_STEPS" \
    --eval-every "$EVAL_EVERY" \
    --num-heads "$NFGT_NUM_HEADS" \
    --num-blocks "$NFGT_NUM_BLOCKS" \
    --num-action-channels "$NFGT_NUM_ACTION_CHANNELS" \
    --num-self-attend-per-block "$NFGT_NUM_SELF_ATTEND" \
    --test-set-path "$TEST_SET_PATH" \
    --wandb-project "$WANDB_PROJECT" \
    --results-dir "$RESULTS_DIR" \
    --run-tag "$RUN_TAG"

echo "Exp NfgT 3P baseline completed | seed $SEED | T $DIM | N $NUM_PLAYERS"
echo "Finished: $(date --iso-8601=seconds)"
