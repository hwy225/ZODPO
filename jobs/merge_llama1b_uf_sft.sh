#!/usr/bin/env bash
#SBATCH -A naiss2026-4-1136-gpu
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -t 00:30:00
#SBATCH -J merge_l1b_uf
#SBATCH -o /nobackup/proj/disk/ga_llm_hri/personal/weiyun/logs/merge_l1b_uf_%j.out
#SBATCH -e /nobackup/proj/disk/ga_llm_hri/personal/weiyun/logs/merge_l1b_uf_%j.err

set -euo pipefail

source "/nobackup/proj/disk/ga_llm_hri/personal/weiyun/ZODPO/jobs/common_header.sh"

ADAPTER="/nobackup/proj/disk/ga_llm_hri/personal/apo_other_datasets/ultrafeedback llama1b/sft/checkpoint-157"
OUTPUT="${RUNS_DIR}/merged_sft/llama1b/llama3.2-1b-sft-uf-checkpoint157"

python "${REPO_ROOT}/jobs/merge_peft_adapter.py" \
    --adapter "${ADAPTER}" \
    --output "${OUTPUT}" \
    --cache-dir "${HUGGINGFACE_HUB_CACHE}"

test -f "${OUTPUT}/config.json"
test -n "$(find "${OUTPUT}" -maxdepth 1 -name '*.safetensors' -print -quit)"
test ! -e "${OUTPUT}/adapter_config.json"

echo "Merged model ready: ${OUTPUT}"
