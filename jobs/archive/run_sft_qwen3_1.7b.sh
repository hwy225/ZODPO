#!/usr/bin/env bash

#SBATCH -A NAISS2025-22-869
#SBATCH -J sft-qwen3-1.7b
#SBATCH -p alvis
#SBATCH --gpus-per-node=A100:1      # 1x A100
#SBATCH -t 6:00:00
#SBATCH -o /nobackup/proj/disk/ga_llm_hri/personal/weiyun/logs/sft_%j.out
#SBATCH -e /nobackup/proj/disk/ga_llm_hri/personal/weiyun/logs/sft_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=weiyun.huang.2798@student.uu.se

set -euo pipefail

mkdir -p /nobackup/proj/disk/ga_llm_hri/personal/weiyun/logs

source "/nobackup/proj/disk/ga_llm_hri/personal/weiyun/ZODPO/jobs/common_header.sh"

# Give each run a unique, readable name
EXP_NAME="sft_qwen1.7b-lr1em5-bs128"

python train.py \
    loss=sft \
    exp_name="${EXP_NAME}" \
    model.name_or_path=Qwen/Qwen3-1.7B-Base \
    model.policy_dtype=bfloat16 \
    batch_size=4 \
    gradient_accumulation_steps=32 \
    max_length=2048 \
    max_prompt_length=1024 \
    loss.lr=1e-5 \
    loss.lr_scheduler_type=cosine \
    loss.warmup_ratio=0.03 \
    loss.num_train_epochs=1 \
    hf_cache_dir="${HF_HUB_CACHE}" \
    hf_dataset_cache_dir="${HF_DATASETS_CACHE}" \
    checkpoint_dir="${CHECKPOINT_DIR}" \
    runs_dir="${RUNS_DIR}" \
    checkpoint_every=50 \
    wandb.enabled=true \
    wandb.project=zo-dpo-1.7b-base \
    hydra.run.dir="${TMPDIR}/hydra/${EXP_NAME}" \
    hydra.output_subdir=null

echo "SFT job ${SLURM_JOB_ID} done."
echo "Model: ${RUNS_DIR}/${EXP_NAME}/sft/final_model"
echo ""
echo "Before submitting DPO jobs, update SFT_EXP_NAME in each job_dpo_*.sh:"
echo "  SFT_EXP_NAME=\"${EXP_NAME}\""
