#!/usr/bin/env bash
#SBATCH -A naiss2026-4-1136-gpu
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -t 5:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=weiyun.huang.2798@student.uu.se

set -euo pipefail

source "/nobackup/proj/disk/ga_llm_hri/personal/weiyun/ZODPO/jobs/common_header.sh"

test -f "${SFT_MODEL_PATH}/config.json"

EXTRA_ARGS=()
if [[ "${TRAINER}" == "agzo" ]]; then
    EXTRA_ARGS+=(trainer.power_iter_steps=5 trainer.rank="${RANK}" +trainer.momentum_beta="${MBETA}")
fi

echo "=== Qwen-0.6B ZO-DPO ==="
echo "EXP_NAME=${EXP_NAME} trainer=${TRAINER} lr=${LR} eps=${EPS} beta=${BETA} bs=${BS} gc=${GC}"
echo "momentum_beta=${MBETA} rank=${RANK} SFT=${SFT_MODEL_PATH}"

python train.py \
    trainer="${TRAINER}" \
    loss=dpo \
    compute_logps_fp32=true \
    max_loss_threshold=15.0 \
    max_steps=200 \
    eval_every=10 \
    eval_batches=50 \
    exp_name="${EXP_NAME}" \
    model.name_or_path="${SFT_MODEL_PATH}" \
    model.policy_dtype=bfloat16 \
    loss.sft_model_path="${SFT_MODEL_PATH}" \
    loss.beta="${BETA}" \
    loss.num_epochs=1 \
    trainer.lr="${LR}" \
    trainer.eps="${EPS}" \
    trainer.warmup_ratio=0.1 \
    trainer.lr_scheduler_type=cosine \
    "${EXTRA_ARGS[@]}" \
    batch_size="${BS}" \
    gradient_accumulation_steps="${GC}" \
    max_length=2048 \
    max_prompt_length=1024 \
    checkpoint_every=100 \
    save_total_limit=2 \
    wandb.enabled=true \
    wandb.project=zo-dpo-0.6b-base \
    hydra.run.dir="${TMPDIR}/hydra/${EXP_NAME}" \
    hydra.output_subdir=null

# LOCAL_RUN_DIR="${RUNS_DIR}/${EXP_NAME}"
# LOCAL_CHECKPOINT_DIR="${CHECKPOINT_DIR}/${EXP_NAME}"
# REMOTE_RUN_DIR="${REMOTE_RUNS_ROOT}/${EXP_NAME}"
# REMOTE_CHECKPOINT_DIR="${REMOTE_CHECKPOINTS_ROOT}/${EXP_NAME}"
# test -d "${LOCAL_RUN_DIR}"
# test -d "${LOCAL_CHECKPOINT_DIR}"

# echo "Uploading run artifacts to ${REMOTE_RUN_DIR}"
# rsync -az --info=progress2 "${LOCAL_RUN_DIR}/" "${REMOTE_RUN_DIR}/"

# echo "Uploading checkpoints to ${REMOTE_CHECKPOINT_DIR}"
# rsync -az --info=progress2 \
#     "${LOCAL_CHECKPOINT_DIR}/" \
#     "${REMOTE_CHECKPOINT_DIR}/"

echo "Job ${SLURM_JOB_ID} done: ${EXP_NAME}"

