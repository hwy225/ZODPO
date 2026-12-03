#!/usr/bin/env bash
#SBATCH -A naiss2026-4-1136-gpu
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -t 01:00:00
#SBATCH -J setup_llm_eval
#SBATCH -o setup_llm_eval_%j.out

set -euo pipefail

MY_ROOT=/nobackup/proj/disk/ga_llm_hri/personal/weiyun
VENV_DIR="${EVAL_VENV:-${MY_ROOT}/venv_eval_cu129}"

if [[ "$(uname -m)" != aarch64 ]]; then
    echo "Run on an Arrhenius GH200 GPU node. From the login node, use: sbatch setup_eval.sh" >&2
    exit 1
fi

module purge
module load GPU/buildtool-easybuild/5.2.1-hpca3ef7d197
module load GPU/PyTorch/2.9.1-CUDA-12.9.1-eb

echo "Setup node: $(hostname), architecture: $(uname -m), Slurm job: ${SLURM_JOB_ID:-none}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python3 -c 'import torch; assert torch.version.cuda == "12.9", f"Expected CUDA 12.9 PyTorch, found {torch.version.cuda}"
assert torch.cuda.is_available(), "Run setup inside a GPU allocation"'

# Use the module's Python, and keep the wheel's PyTorch inside the venv.
unset PYTHONPATH
export PYTHONNOUSERSITE=1
python="$VENV_DIR/bin/python"
case "${1:-}" in
    "")
        python3 -m venv "$VENV_DIR"
        "$python" -m pip install --upgrade pip
        "$python" -m pip install --extra-index-url https://download.pytorch.org/whl/cu129 \
            'https://github.com/vllm-project/vllm/releases/download/v0.32.0/vllm-0.32.0%2Bcu129-cp38-abi3-manylinux_2_28_aarch64.whl#sha256=258418994620a9bf904544d20f90e2cf6963788614b88d26d1b429f5d46a5194' \
            'torch==2.13.0+cu129' 'torchvision==0.28.0+cu129' 'torchaudio==2.11.0+cu129' \
            --extra-index-url https://download.pytorch.org/whl/cpu \
            "torchcodec==0.17.0+cpu" datasets aiohttp tqdm matplotlib ninja
        ;;
    --verify-only)
        test -x "$python"
        ;;
    --repair-torchcodec)
        test -x "$python"
        "$python" -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu \
            "torchcodec==0.17.0+cpu"
        ;;
    *)
        echo "Usage: bash setup_eval.sh [--verify-only|--repair-torchcodec]" >&2
        exit 2
        ;;
esac

if check_output=$("$python" -m pip check 2>&1); then
    printf '%s\n' "$check_output"
elif [[ "$check_output" == "nvidia-cusparselt-cu12 0.8.1 is not supported on this platform" ]]; then
    printf '%s\n' "$check_output"
    echo "Checking the installed wheel tag and CUDA runtime before starting vLLM."
    "$python" - <<'PYTHON'
from importlib.metadata import distribution

wheel = distribution("nvidia-cusparselt-cu12").read_text("WHEEL") or ""
print(wheel.rstrip())
if not any(line.startswith("Tag: ") and line.endswith("_sbsa") for line in wheel.splitlines()):
    raise SystemExit("Unexpected cuSPARSELt metadata; investigate the platform error.")
PYTHON
else
    printf '%s\n' "$check_output" >&2
    exit 1
fi

"$python" - <<'PY'
from importlib.metadata import version
import torch
from vllm import LLM
import vllm.entrypoints.openai.api_server

for package in ("torch", "vllm", "transformers", "datasets", "torchcodec"):
    print(f"{package}: {version(package)}")
assert torch.version.cuda == "12.9", f"Expected CUDA 12.9 PyTorch, found {torch.version.cuda}"
assert torch.cuda.is_available(), "PyTorch could not access the allocated GPU"
torch.ones(1, device="cuda").cpu()
print(f"PASS: evaluation environment on {torch.cuda.get_device_name(0)}")
PY
