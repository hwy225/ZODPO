#!/usr/bin/env bash
# Run from the cluster checkout. Select one group or all four.
# DRY_RUN=1 bash jobs/submit_alpaca_full_epoch.sh all
set -euo pipefail

GROUP="${1:-all}"
case "${GROUP}" in
    all|llama1b_hh|llama1b_ultrafeedback|llama3b_hh|llama3b_ultrafeedback) ;;
    *) echo "Usage: bash $0 [all|llama1b_hh|llama1b_ultrafeedback|llama3b_hh|llama3b_ultrafeedback]" >&2; exit 2 ;;
esac

export MY_ROOT="${MY_ROOT:-/nobackup/proj/disk/ga_llm_hri/personal/weiyun}"
export REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
export MAX_STEPS=-1
export DPO_MAX_STEPS=-1
export SEED="${SEED:-42}"
EVAL_EVERY_OVERRIDE="${EVAL_EVERY:-}"
EVAL_BATCHES_OVERRIDE="${EVAL_BATCHES:-}"
CHECKPOINT_EVERY_OVERRIDE="${CHECKPOINT_EVERY:-}"
# Zero disables checkpoint pruning for both the ZO trainer and TRL.
export SAVE_TOTAL_LIMIT=0
export FO_LR="${FO_LR:-1e-6}"
export RUN_TAG="${RUN_TAG:-$(date +%Y%m%d)}"
SFT_JOB_ID="${SFT_JOB_ID:-5395545}"
SFT_LLAMA1B="${SFT_LLAMA1B:-${MY_ROOT}/runs/sft_alpaca_llama1b_${SFT_JOB_ID}/sft/final_model}"
SFT_LLAMA3B="${SFT_LLAMA3B:-${MY_ROOT}/runs/sft_alpaca_llama3b_${SFT_JOB_ID}/sft/final_model}"

# Check all requested SFT models before submitting any jobs.
for model in llama1b llama3b; do
    if [[ "${GROUP}" != all && "${GROUP}" != "${model}_"* ]]; then
        continue
    fi
    checkpoint="${SFT_LLAMA1B}"
    if [[ "${model}" == llama3b ]]; then
        checkpoint="${SFT_LLAMA3B}"
    fi
    if [[ "${DRY_RUN:-0}" != 1 && ! -r "${checkpoint}/config.json" ]]; then
        echo "Cannot read Alpaca SFT checkpoint at ${checkpoint}" >&2
        exit 1
    fi
done

submit_group() {
    local model="$1" dataset="$2" mezo_lr="$3" mezo_eps="$4"
    local cazo_lr="$5" cazo_eps="$6" cazo_momentum="$7"
    if [[ "${GROUP}" != all && "${GROUP}" != "${model}_${dataset}" ]]; then
        return
    fi

    export CHECKPOINT_EVERY="${CHECKPOINT_EVERY_OVERRIDE:-200}"
    export EVAL_EVERY="${EVAL_EVERY_OVERRIDE:-200}"
    if [[ "${dataset}" == ultrafeedback ]]; then
        export CHECKPOINT_EVERY="${CHECKPOINT_EVERY_OVERRIDE:-100}"
        export EVAL_EVERY="${EVAL_EVERY_OVERRIDE:-100}"
    fi
    export MODEL_TAG="${model}"
    export SFT_MODEL_PATH="${SFT_LLAMA1B}"
    export BS=2 GC=32
    export N_GPU="${LLAMA1B_GPUS:-2}"
    if [[ "${model}" == llama3b ]]; then
        export SFT_MODEL_PATH="${SFT_LLAMA3B}"
        export BS=1 GC=64
        export N_GPU="${LLAMA3B_GPUS:-4}"
    fi
    # Eval batches describe the global dataset size, independent of GPU count.
    export EVAL_BATCHES="${EVAL_BATCHES_OVERRIDE:-$((500 / BS))}"
    # Initial requests allow time for full-dataset reference caches and checkpoints.
    export WALLTIME="${FULL_WALLTIME:-12:00:00}"

    bash "${REPO_ROOT}/jobs/llama1b/submit_sweep.sh" "${dataset}" dpo
    ZO_LRS="${mezo_lr}" ZO_EPS="${mezo_eps}" \
        bash "${REPO_ROOT}/jobs/llama1b/submit_sweep.sh" "${dataset}" mezo
    ZO_LRS="${cazo_lr}" CAZO_EPS="${cazo_eps}" CAZO_MBETA="${cazo_momentum}" \
        bash "${REPO_ROOT}/jobs/llama1b/submit_sweep.sh" "${dataset}" cazodpo
}

submit_group llama1b hh            5e-6 5e-4 1e-6 5e-4 0.0
submit_group llama1b ultrafeedback 1e-7 5e-4 1e-7 1e-4 0.5
submit_group llama3b hh            5e-6 1e-4 1e-6 1e-4 0.5
submit_group llama3b ultrafeedback 1e-6 1e-4 1e-6 1e-4 0.5
