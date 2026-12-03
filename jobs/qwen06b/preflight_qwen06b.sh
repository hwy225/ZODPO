#!/usr/bin/env bash
#SBATCH -A naiss2026-4-1136-gpu
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -t 00:10:00
#SBATCH -J q06b_preflight
#SBATCH -o /nobackup/proj/disk/ga_llm_hri/personal/weiyun/logs/q06b_preflight_%j.out
#SBATCH -e /nobackup/proj/disk/ga_llm_hri/personal/weiyun/logs/q06b_preflight_%j.err

set -euo pipefail

REMOTE_HOST="wehu2798@usrl-hal.it.uu.se"
REMOTE_RUNS_PATH="/media/tsar_bomba/wehu2798/runs"
REMOTE_CHECKPOINTS_PATH="/media/tsar_bomba/wehu2798/checkpoints"
LOCAL_SFT_PATH="/nobackup/proj/disk/ga_llm_hri/personal/weiyun/runs/qwen0.6b/sft_qwen0.6b-lr5em5/sft/final_model"

source "/nobackup/proj/disk/ga_llm_hri/personal/weiyun/ZODPO/jobs/common_header.sh"

echo "=== Slurm allocation ==="
echo "job=${SLURM_JOB_ID} node=$(hostname) partition=${SLURM_JOB_PARTITION:-unknown}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

echo "=== GPU ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

echo "=== Python environment ==="
command -v python
python --version
python -c 'import torch, transformers, datasets, trl; print("torch", torch.__version__); print("cuda", torch.cuda.is_available()); print("gpu", torch.cuda.get_device_name(0)); print("transformers", transformers.__version__); print("datasets", datasets.__version__); print("trl", trl.__version__)'

echo "=== Local paths ==="
test -d "${HF_HOME}"
test -d "${HF_DATASETS_CACHE}"
test -d "${RUNS_DIR}"
test -d "${CHECKPOINT_DIR}"
test -r "${LOCAL_SFT_PATH}/config.json"

echo "=== Remote SSH and output paths (read-only checks) ==="
ssh -o BatchMode=yes -o ConnectTimeout=15 "${REMOTE_HOST}" \
    "test -d '${REMOTE_RUNS_PATH}' && test -w '${REMOTE_RUNS_PATH}' && test -d '${REMOTE_CHECKPOINTS_PATH}' && test -w '${REMOTE_CHECKPOINTS_PATH}'"

echo "PREFLIGHT_OK"
