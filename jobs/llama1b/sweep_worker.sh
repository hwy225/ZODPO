#!/usr/bin/env bash
#SBATCH -A naiss2026-4-1136-gpu
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -t 04:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=weiyun.huang.2798@student.uu.se

set -euo pipefail

# common_header loads the cluster modules and venv.
JOB_REPO_ROOT="${REPO_ROOT:?Submit with sweep_hh.sh or sweep_ultrafeedback.sh}"
source "${JOB_REPO_ROOT}/jobs/common_header.sh"
cd "${JOB_REPO_ROOT}/src"

if [[ "${PREFERENCE_DATASET}" == ultrafeedback ]]; then
    unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE
fi

test -r "${SFT_MODEL_PATH}/config.json"
python - "${SFT_MODEL_PATH}" <<'PYTHON'
import sys

from transformers import AutoTokenizer
from preference_tokenizer import configure_preference_tokenizer

checkpoint = sys.argv[1]
tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
configure_preference_tokenizer(tokenizer, checkpoint)
PYTHON

export WANDB_PROJECT="zo-dpo-${MODEL_TAG:-llama1b}-${PREFERENCE_DATASET}"
N_GPU="${N_GPU:-1}"
LAUNCHER=(python)
if [[ "${N_GPU}" -gt 1 ]]; then
    LAUNCHER=(torchrun --standalone --nnodes=1 --nproc_per_node="${N_GPU}")
    export ACCELERATE_USE_CPU=false
fi

# TRL accumulation is per process. The ZO trainer splits a global window.
WORKER_GC="${GC}"
if [[ "${METHOD}" == dpo ]]; then
    if (( GC % N_GPU != 0 )); then
        echo "GC must be divisible by N_GPU for FO-DPO" >&2
        exit 2
    fi
    WORKER_GC=$((GC / N_GPU))
fi
COMMON_ARGS=(
    preference_dataset="${PREFERENCE_DATASET}"
    hf_cache_dir="${HUGGINGFACE_HUB_CACHE}"
    hf_dataset_cache_dir="${HF_DATASETS_CACHE}"
    loss=dpo
    exp_name="${EXP_NAME}"
    model.name_or_path="${SFT_MODEL_PATH}"
    model.policy_dtype=bfloat16
    loss.sft_model_path="${SFT_MODEL_PATH}"
    loss.beta="${BETA}"
    loss.num_epochs=1
    trainer.lr="${LR}"
    trainer.warmup_ratio=0.1
    trainer.lr_scheduler_type=cosine
    batch_size="${BS}"
    gradient_accumulation_steps="${WORKER_GC}"
    max_steps="${MAX_STEPS}"
    max_length=2048
    max_prompt_length=1024
    save_total_limit="${SAVE_TOTAL_LIMIT:-2}"
    wandb.enabled="${WANDB_ENABLED:-true}"
    wandb.project="${WANDB_PROJECT}"
    hydra.run.dir="${TMPDIR}/hydra/${EXP_NAME}"
    hydra.output_subdir=null
)

echo "job=${SLURM_JOB_ID} dataset=${PREFERENCE_DATASET} method=${METHOD} checkpoint=${SFT_MODEL_PATH} n_gpu=${N_GPU} worker_gc=${WORKER_GC} effective_batch=$((BS * GC))"
case "${METHOD}" in
    dpo)
        export EVAL_EVERY="${DPO_EVAL_EVERY:-${EVAL_EVERY:-100}}"
        "${LAUNCHER[@]}" train_baseline_trl.py trainer=fo_baseline "${COMMON_ARGS[@]}" \
            seed="${SEED:-42}" checkpoint_every="${DPO_CHECKPOINT_EVERY:-${CHECKPOINT_EVERY:-500}}" \
            save_total_limit="${DPO_SAVE_TOTAL_LIMIT:-${SAVE_TOTAL_LIMIT:-2}}" resume_from_checkpoint=true
        ;;
    mezo|cazodpo)
        TRAINER=mezo
        EXTRA_ARGS=(
            seed="${SEED:-42}"
            checkpoint_every="${CHECKPOINT_EVERY:-100}"
            trainer.eps="${EPS}" +trainer.momentum_beta="${MBETA}"
            compute_logps_fp32=true
            eval_every="${EVAL_EVERY:-20}" eval_batches="${EVAL_BATCHES:-50}"
        )
        if [[ "${METHOD}" == cazodpo ]]; then
            # The preference-contrast activation trainer is registered as agzo.
            TRAINER=agzo
            EXTRA_ARGS+=(trainer.rank=1 trainer.power_iter_steps=5)
        fi
        "${LAUNCHER[@]}" train.py trainer="${TRAINER}" "${COMMON_ARGS[@]}" "${EXTRA_ARGS[@]}"
        ;;
    *)
        echo "Unknown method: ${METHOD}" >&2
        exit 2
        ;;
esac
