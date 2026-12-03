#!/usr/bin/env bash
set -euo pipefail

# True first-order DPO sweep for the cached Qwen-0.6B SFT model.
# Run on an Arrhenius login node:
#   bash jobs/qwen06b/sweep_dpo_qwen06b.sh

MY_ROOT="${MY_ROOT:-/nobackup/proj/disk/ga_llm_hri/personal/weiyun}"
REMOTE_SFT_ROOT="${REMOTE_SFT_ROOT:-wehu2798@usrl-hal.it.uu.se:/media/tsar_bomba/wehu2798/runs/qwen0.6b/sft_qwen0.6b-lr5em5}"
REMOTE_RUNS_ROOT="${REMOTE_RUNS_ROOT:-wehu2798@usrl-hal.it.uu.se:/media/tsar_bomba/wehu2798/runs}"

# Each row: learning_rate dpo_beta per_device_batch gradient_accumulation
CONFIGS=(
    "5e-7  0.1  4  32"
)

mkdir -p "${MY_ROOT}/logs"

for config in "${CONFIGS[@]}"; do
    read -r lr beta bs gc <<< "${config}"

    lr_tag=$(sed 's/e-/em/;s/\./_/' <<< "${lr}")
    beta_tag=$(sed 's/0\./b/;s/\.//' <<< "${beta}")
    exp_name="qwen06b_dpo_true_bs${bs}_gc${gc}_lr${lr_tag}_beta${beta_tag}_$(date +%Y%m%d)"

    echo "Submitting ${exp_name}"
    sbatch \
        --job-name="q06b_dpo_${lr_tag}" \
        --output="${MY_ROOT}/logs/${exp_name}_%j.out" \
        --error="${MY_ROOT}/logs/${exp_name}_%j.err" \
        --export=ALL,EXP_NAME="${exp_name}",REMOTE_SFT_ROOT="${REMOTE_SFT_ROOT}",REMOTE_RUNS_ROOT="${REMOTE_RUNS_ROOT}",LR="${lr}",BETA="${beta}",BS="${bs}",GC="${gc}" \
        "$(dirname "$0")/sweep_dpo_qwen06b_worker.sh"

    sleep 1
done

echo "Submitted ${#CONFIGS[@]} true-DPO jobs."

