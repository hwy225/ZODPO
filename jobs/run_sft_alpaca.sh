#!/usr/bin/env bash
#SBATCH -A naiss2026-4-1136-gpu
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH --array=0-3
#SBATCH -J sft_alpaca
#SBATCH -o /nobackup/proj/disk/ga_llm_hri/personal/weiyun/logs/sft_alpaca_%A_%a.log

set -eo pipefail
source "/nobackup/proj/disk/ga_llm_hri/personal/weiyun/ZODPO/jobs/common_header.sh"
set -u

model_names=(llama1b llama3b qwen06b gemma4b)
base_models=(
    meta-llama/Llama-3.2-1B
    meta-llama/Llama-3.2-3B
    Qwen/Qwen3-0.6B-Base
    google/gemma-3-4b-pt
)
model_index="${SLURM_ARRAY_TASK_ID:?Submit this script as a Slurm array job}"
model_name="${model_names[model_index]}"
base_model="${base_models[model_index]}"
exp_name="sft_alpaca_${model_name}_${SLURM_ARRAY_JOB_ID}"

# Keep authentication in the user's HF home; common_header sets the shared cache paths.
export HF_HOME="${HOME}/.cache/huggingface"
export HF_TOKEN_PATH="${HF_HOME}/token"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

python train.py \
    loss=sft \
    loss.dataset=alpaca \
    exp_name="${exp_name}" \
    model.name_or_path="${base_model}" \
    model.policy_dtype=bfloat16 \
    batch_size=1 \
    gradient_accumulation_steps=64 \
    max_length=2048 \
    hf_cache_dir="${HF_HUB_CACHE}" \
    hf_dataset_cache_dir="${HF_DATASETS_CACHE}" \
    hydra.run.dir="${TMPDIR}/hydra/${exp_name}"
