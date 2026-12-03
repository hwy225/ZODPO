#!/usr/bin/env bash
set -euo pipefail

SHARED_ROOT="/nobackup/proj/disk/ga_llm_hri/personal"
MY_ROOT="${SHARED_ROOT}/weiyun"
VENV_DIR="${MY_ROOT}/venv"
CODE_DIR="${MY_ROOT}/ZODPO"

# ── Point at the already-populated shared HF cache ────────────────────────────
export HF_HOME="/nobackup/proj/disk/ga_llm_hri/shared/huggingface"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export HF_HUB_CACHE="${HF_HOME}/hub"
export HUGGINGFACE_HUB_CACHE="${HF_HUB_CACHE}"

echo "=== Arrhenius ZO-DPO setup (GH200 / aarch64, cluster PyTorch) ==="

ARCH=$(uname -m)
if [ "$ARCH" != "aarch64" ]; then
    echo "ERROR: arch=$ARCH, not aarch64 (GH200). Run on a GPU node:"
    echo "  srun --partition=gpu --gres=gpu:1 --time=02:00:00 --pty bash"
    exit 1
fi

mkdir -p "${MY_ROOT}/checkpoints" "${MY_ROOT}/runs" "${MY_ROOT}/logs"

# ── Load cluster PyTorch module (already built for GH200) ────────────────────
module purge
module load GPU/buildtool-easybuild/5.2.1-hpca3ef7d197
module load GPU/PyTorch/2.9.1-CUDA-12.9.1-eb

echo "Torch   : $(python3 -c 'import torch; print(torch.__version__, "cuda:", torch.cuda.is_available())')"

# ── venv inherits torch from the module ──────────────────────────────────────
if [ -d "$VENV_DIR" ]; then
    echo "Venv exists at $VENV_DIR — skipping creation."
else
    python3 -m venv --system-site-packages "$VENV_DIR"
    echo "Venv created at $VENV_DIR"
fi

source "$VENV_DIR/bin/activate"
pip install --upgrade pip --quiet

echo "Installing project requirements (torch excluded) ..."
grep -vE "^\s*torch([=<>!~ ]|$)" "${CODE_DIR}/requirements.txt" \
    | grep -v "^#" | grep -v "^$" \
    | pip install -r /dev/stdin --quiet

echo ""
echo "=== Setup complete ==="
echo "In your sbatch script:"
echo "  module load GPU/buildtool-easybuild/5.2.1-hpca3ef7d197"
echo "  module load GPU/PyTorch/2.9.1-CUDA-12.9.1-eb"
echo "  source ${VENV_DIR}/bin/activate"