#!/usr/bin/env bash
#SBATCH -A naiss2026-4-1136-gpu
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -t 5:00:00

set -euo pipefail

# On the Arrhenius login node: bash jobs/qwen06b/sweep_hh_sft_prior.sh [ALPHA_MAGNITUDE]
# Set DRY_RUN=1 to print all training commands without submitting.
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PRIOR_REPO_ROOT="${PRIOR_REPO_ROOT:-$(cd "${script_dir}/../.." && pwd)}"
PRIOR_ROOT="${PRIOR_ROOT:-/nobackup/proj/disk/ga_llm_hri/personal/weiyun}"
SFT_MODEL_PATH="${SFT_MODEL_PATH:-${PRIOR_ROOT}/runs/qwen0.6b/sft_qwen0.6b-lr5em5/sft/final_model}"
BASE_MODEL_PATH="${BASE_MODEL_PATH:-Qwen/Qwen3-0.6B-Base}"

train_arm() {
    local alpha="$1" arm="$2" run_tag="$3"
    local exp_name="qwen06b_hh_cazodpo_prior_${arm}_a${alpha}_seed${SEED:-42}_${run_tag}"
    local prior_args=("+trainer.sft_prior_alpha=${alpha}")
    if [[ "${arm}" != zero ]]; then
        prior_args+=("+base_model_path=${BASE_MODEL_PATH}")
    fi
    local model_cache="${HUGGINGFACE_HUB_CACHE:-/nobackup/proj/disk/ga_llm_hri/shared/huggingface/hub}"
    local dataset_cache="${HF_DATASETS_CACHE:-/nobackup/proj/disk/ga_llm_hri/shared/huggingface/datasets}"
    local cmd=(python train.py
        trainer=agzo loss=dpo preference_dataset=hh
        "exp_name=${exp_name}" "seed=${SEED:-42}" max_steps=200
        "model.name_or_path=${SFT_MODEL_PATH}" "loss.sft_model_path=${SFT_MODEL_PATH}"
        model.policy_dtype=bfloat16 compute_logps_fp32=true
        loss.beta=0.1 loss.num_epochs=1 trainer.lr=5e-6 trainer.eps=5e-5
        trainer.rank=1 trainer.power_iter_steps=5 +trainer.momentum_beta=0.3
        trainer.warmup_ratio=0.1 trainer.lr_scheduler_type=cosine
        batch_size=4 gradient_accumulation_steps=32 max_length=2048 max_prompt_length=1024
        eval_every=10 '+loss.extra_eval_steps=[1,5]' "eval_batches=${EVAL_BATCHES:-50}"
        checkpoint_every=100 save_total_limit=2 resume_from_checkpoint=false
        "checkpoint_dir=${PRIOR_ROOT}/checkpoints" "runs_dir=${PRIOR_ROOT}/runs"
        "hf_cache_dir=${model_cache}" "hf_dataset_cache_dir=${dataset_cache}"
        "wandb.enabled=${WANDB_ENABLED:-true}" wandb.project=zo-dpo-0.6b-base
        "hydra.run.dir=${TMPDIR:-/tmp}/hydra/${exp_name}" hydra.output_subdir=null
        "${prior_args[@]}"
    )
    printf '%q ' "${cmd[@]}"
    printf '\n'
    if [[ "${DRY_RUN:-0}" != 1 ]]; then
        "${cmd[@]}"
    fi
}

if [[ "${1:-}" == --worker ]]; then
    source "${PRIOR_REPO_ROOT}/jobs/common_header.sh"
    cd "${PRIOR_REPO_ROOT}/src"
    train_arm "$2" "$3" "$4"
    exit
fi

# At LR 5e-6 with 20 warmup steps and momentum 0.3, this contributes
# a nominal first-step displacement of 0.0075 times the prior direction.
alpha_magnitude="${1:-1e5}"
if [[ $# -gt 1 || ! "${alpha_magnitude}" =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][+-]?[0-9]+)?$ ]] ||
   ! awk -v a="${alpha_magnitude}" 'BEGIN { exit !(a > 0) }'; then
    echo "Usage: $0 [POSITIVE_ALPHA_MAGNITUDE] (default: 1e5)" >&2
    exit 2
fi

export PRIOR_REPO_ROOT PRIOR_ROOT SFT_MODEL_PATH BASE_MODEL_PATH
run_tag="${RUN_TAG:-$(date +%Y%m%d_%H%M%S)_$$}"
arms=(zero pos neg)
alphas=(0 "${alpha_magnitude}" "-${alpha_magnitude}")
if [[ "${PRIOR_ONLY:-0}" == 1 ]]; then
    arms=(pos neg)
    alphas=("${alpha_magnitude}" "-${alpha_magnitude}")
fi

if [[ "${DRY_RUN:-0}" == 1 ]]; then
    for i in "${!arms[@]}"; do
        train_arm "${alphas[i]}" "${arms[i]}" "${run_tag}"
    done
    exit
fi

if [[ ! -r "${SFT_MODEL_PATH}/config.json" ]]; then
    echo "HH SFT checkpoint missing: ${SFT_MODEL_PATH}" >&2
    echo "Sync it from lab or set SFT_MODEL_PATH to the existing Arrhenius copy." >&2
    exit 1
fi

# Resolve the public base to a local snapshot before spending GPU time.
if [[ "${BASE_MODEL_PATH}" == Qwen/Qwen3-0.6B-Base ]]; then
    cache="${HUGGINGFACE_HUB_CACHE:-/nobackup/proj/disk/ga_llm_hri/shared/huggingface/hub}"
    base_repo="${cache}/models--Qwen--Qwen3-0.6B-Base"
    if [[ ! -r "${base_repo}/refs/main" ]]; then
        echo "Base cache ref missing: ${base_repo}/refs/main. Set BASE_MODEL_PATH to a local snapshot." >&2
        exit 1
    fi
    BASE_MODEL_PATH="${base_repo}/snapshots/$(cat "${base_repo}/refs/main")"
fi
if [[ ! -r "${BASE_MODEL_PATH}/config.json" || ! -s "${BASE_MODEL_PATH}/model.safetensors" ]]; then
    echo "Qwen base is missing config.json or model.safetensors: ${BASE_MODEL_PATH}" >&2
    exit 1
fi
BASE_MODEL_PATH="$(cd "${BASE_MODEL_PATH}" && pwd)"
mkdir -p "${PRIOR_ROOT}/logs"

for i in "${!arms[@]}"; do
    name="q06b_prior_${arms[i]}_${run_tag}"
    job_id=$(sbatch --parsable --export=ALL --job-name="${name}" \
        --output="${PRIOR_ROOT}/logs/${name}_%j.out" \
        --error="${PRIOR_ROOT}/logs/${name}_%j.err" \
        "${BASH_SOURCE[0]}" --worker "${alphas[i]}" "${arms[i]}" "${run_tag}")
    echo "${name} alpha=${alphas[i]} job=${job_id}"
done
