#!/usr/bin/env bash
#SBATCH -A naiss2026-4-1136-gpu
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -t 06:00:00
#SBATCH -J llm_eval
#SBATCH -o llm_eval_%j.out

set -euo pipefail

MY_ROOT=/nobackup/proj/disk/ga_llm_hri/personal/weiyun
REPO_ROOT="${ZODPO_REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
export HF_HOME="${HF_HOME:-/nobackup/proj/disk/ga_llm_hri/shared/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

eval_python="${EVAL_VENV:-${MY_ROOT}/venv_eval_cu129}/bin/python"
if [[ ! -x "$eval_python" ]]; then
    echo "Evaluation Python is missing at $eval_python. Run sbatch setup_eval.sh from $REPO_ROOT." >&2
    exit 1
fi

module purge
module load GPU/buildtool-easybuild/5.2.1-hpca3ef7d197
module load GPU/PyTorch/2.9.1-CUDA-12.9.1-eb
unset PYTHONPATH
export PYTHONNOUSERSITE=1
# FlashInfer launches build tools such as ninja as subprocesses.
export PATH="${eval_python%/*}:$PATH"

exec "$eval_python" "${REPO_ROOT}/src/LLM-as-a-judge/run_pipeline.py" "$@"
