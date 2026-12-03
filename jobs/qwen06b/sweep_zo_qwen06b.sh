#!/usr/bin/env bash
set -euo pipefail

# Zeroth-order DPO sweep for the cached Qwen-0.6B SFT model.
# Run on an Arrhenius login node:
#   bash jobs/qwen06b/sweep_zo_qwen06b.sh mezo
#   bash jobs/qwen06b/sweep_zo_qwen06b.sh agzo

TRAINER="${1:?Usage: bash jobs/qwen06b/sweep_zo_qwen06b.sh <mezo|agzo>}"
case "${TRAINER}" in
    mezo)
        # Each row: lr eps beta bs gc momentum_beta rank
        CONFIGS=(
            "1e-6  5e-5  0.1  4  32  0.0  1"
            "5e-6  5e-5  0.1  4  32  0.0  1"
            "1e-6  1e-4  0.1  4  32  0.0  1"
            "5e-6  1e-4  0.1  4  32  0.0  1"
        )
        ;;
    agzo)
        CONFIGS=(
            "1e-6  5e-5  0.1  4  32  0.0  1"
            "1e-6  5e-5  0.1  4  32  0.3  1"
            "5e-6  5e-5  0.1  4  32  0.0  1"
            "5e-6  5e-5  0.1  4  32  0.3  1"
            "1e-6  1e-4  0.1  4  32  0.0  1"
            "1e-6  1e-4  0.1  4  32  0.3  1"
            "5e-6  1e-4  0.1  4  32  0.0  1"
            "5e-6  1e-4  0.1  4  32  0.3  1"
        )
        ;;
    *)
        echo "ERROR: trainer must be 'mezo' or 'agzo'" >&2
        exit 2
        ;;
esac

MY_ROOT="${MY_ROOT:-/nobackup/proj/disk/ga_llm_hri/personal/weiyun}"
SFT_MODEL_PATH="${SFT_MODEL_PATH:-${MY_ROOT}/runs/qwen0.6b/sft_qwen0.6b-lr5em5/sft/final_model}"
REMOTE_RUNS_ROOT="${REMOTE_RUNS_ROOT:-wehu2798@usrl-hal.it.uu.se:/media/tsar_bomba/wehu2798/runs}"
REMOTE_CHECKPOINTS_ROOT="${REMOTE_CHECKPOINTS_ROOT:-wehu2798@usrl-hal.it.uu.se:/media/tsar_bomba/wehu2798/checkpoints}"
mkdir -p "${MY_ROOT}/logs"

if [[ ! -f "${SFT_MODEL_PATH}/config.json" ]]; then
    echo "ERROR: persistent SFT model not found at ${SFT_MODEL_PATH}" >&2
    echo "Sync it from usrl-hal before submitting the sweep." >&2
    exit 1
fi

for config in "${CONFIGS[@]}"; do
    read -r lr eps beta bs gc momentum_beta rank <<< "${config}"

    lr_tag=$(sed 's/e-/em/;s/\./_/' <<< "${lr}")
    eps_tag=$(sed 's/e-/em/;s/\./_/' <<< "${eps}")
    beta_tag=$(sed 's/0\./b/;s/\.//' <<< "${beta}")
    momentum_tag=$(sed 's/0\./mb/;s/\.//' <<< "${momentum_beta}")
    exp_name="qwen06b_dpo_${TRAINER}_bs${bs}_gc${gc}_lr${lr_tag}_eps${eps_tag}_beta${beta_tag}_rank${rank}_${momentum_tag}_$(date +%Y%m%d)"

    echo "Submitting ${exp_name}"
    sbatch \
        --job-name="q06b_${TRAINER}_${lr_tag}" \
        --output="${MY_ROOT}/logs/${exp_name}_%j.out" \
        --error="${MY_ROOT}/logs/${exp_name}_%j.err" \
        --export=ALL,EXP_NAME="${exp_name}",SFT_MODEL_PATH="${SFT_MODEL_PATH}",REMOTE_RUNS_ROOT="${REMOTE_RUNS_ROOT}",REMOTE_CHECKPOINTS_ROOT="${REMOTE_CHECKPOINTS_ROOT}",TRAINER="${TRAINER}",LR="${lr}",EPS="${eps}",BETA="${beta}",BS="${bs}",GC="${gc}",MBETA="${momentum_beta}",RANK="${rank}" \
        "$(dirname "$0")/sweep_zo_qwen06b_worker.sh"

    sleep 1
done

echo "Submitted ${#CONFIGS[@]} ${TRAINER} jobs."

