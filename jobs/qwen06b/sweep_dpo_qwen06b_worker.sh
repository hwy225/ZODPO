#!/usr/bin/env bash
#SBATCH -A naiss2026-4-1136-gpu
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -t 10:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=weiyun.huang.2798@student.uu.se

set -euo pipefail

source "/nobackup/proj/disk/ga_llm_hri/personal/weiyun/ZODPO/jobs/common_header.sh"

LOCAL_SFT_PATH="${TMPDIR}/models/sft_qwen0.6b-lr5em5"
mkdir -p "${LOCAL_SFT_PATH}"

echo "Staging SFT model from ${REMOTE_SFT_ROOT}/sft/final_model"
rsync -az --info=progress2 \
    "${REMOTE_SFT_ROOT}/sft/final_model/" \
    "${LOCAL_SFT_PATH}/"
test -f "${LOCAL_SFT_PATH}/config.json"

echo "=== Qwen-0.6B true DPO ==="
echo "EXP_NAME=${EXP_NAME} lr=${LR} beta=${BETA} bs=${BS} gc=${GC}"
echo "SFT=${LOCAL_SFT_PATH}"

export WANDB_PROJECT="zo-dpo-0.6b-base"

python train_baseline_trl.py \
    trainer=fo_baseline \
    loss=dpo \
    exp_name="${EXP_NAME}" \
    model.name_or_path="${LOCAL_SFT_PATH}" \
    model.policy_dtype=bfloat16 \
    loss.sft_model_path="${LOCAL_SFT_PATH}" \
    loss.beta="${BETA}" \
    loss.num_epochs=1 \
    trainer.lr="${LR}" \
    batch_size="${BS}" \
    gradient_accumulation_steps="${GC}" \
    checkpoint_every=500 \
    save_total_limit=2 \
    max_length=2048 \
    max_prompt_length=1024 \
    wandb.enabled=true \
    wandb.project="${WANDB_PROJECT}" \
    hydra.run.dir="${TMPDIR}/hydra/${EXP_NAME}" \
    hydra.output_subdir=null

# LOCAL_RUN_DIR="${RUNS_DIR}/${EXP_NAME}"
# REMOTE_RUN_DIR="${REMOTE_RUNS_ROOT}/${EXP_NAME}"
# test -d "${LOCAL_RUN_DIR}"

# echo "Uploading run artifacts to ${REMOTE_RUN_DIR}"
# rsync -az --info=progress2 "${LOCAL_RUN_DIR}/" "${REMOTE_RUN_DIR}/"

echo "Job ${SLURM_JOB_ID} done: ${EXP_NAME}"

