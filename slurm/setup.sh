#!/bin/bash
# ============================================================
# One-time setup on a SLURM GPU cluster. Run this interactively after cloning.
# ============================================================

# 1. Load modules (adjust if your cluster uses different module names)
. /etc/profile.d/modules.sh
module purge
module load rhel8/default-amp
module load python/3.11.0-icl

# 2. Create PyTorch virtual environment
python -m venv venv
source venv/bin/activate

# 3. Install PyTorch-side dependencies
python -m pip install --upgrade pip setuptools wheel
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt

# 4. Create JAX/NfgTransformer virtual environment
deactivate
python -m venv venv-nfgt
source venv-nfgt/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r external/nfg_transformer/requirements.txt
python -m pip install --no-build-isolation -e external/nfg_transformer

# 5. Verify GPU access
deactivate
source venv/bin/activate
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"none\"}')"
deactivate
source venv-nfgt/bin/activate
python -c "import jax; print(f'JAX version: {jax.__version__}'); print('JAX devices:', jax.devices())"

echo "Setup complete."
