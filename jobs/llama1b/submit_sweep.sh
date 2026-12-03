#!/usr/bin/env bash
set -euo pipefail

PREFERENCE_DATASET="${1:?Specify hh or ultrafeedback}"
METHOD="${2:-all}"
case "${PREFERENCE_DATASET}" in
    hh|ultrafeedback) ;;
    *) echo "Unknown preference dataset: ${PREFERENCE_DATASET}" >&2; exit 2 ;;
esac
case "${METHOD}" in
    all|dpo|mezo|cazodpo) ;;
    *) echo "Usage: bash sweep_<dataset>.sh [all|dpo|mezo|cazodpo]" >&2; exit 2 ;;
esac

MY_ROOT="${MY_ROOT:-/nobackup/proj/disk/ga_llm_hri/personal/weiyun}"
SFT_MODEL_PATH="${SFT_MODEL_PATH:-${MY_ROOT}/runs/merged_sft/llama1b/llama3.2-1b-sft-uf-checkpoint157}"
MODEL_TAG="${MODEL_TAG:-llama1b}"
REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
MAX_STEPS="${MAX_STEPS:-200}"
DPO_MAX_STEPS="${DPO_MAX_STEPS:--1}"
FO_LR="${FO_LR:-1e-6}"
ZO_LRS="${ZO_LRS:-1e-6 5e-6}"
ZO_EPS="${ZO_EPS:-1e-4 5e-4}"
CAZO_EPS="${CAZO_EPS:-1e-4}"
CAZO_MBETA="${CAZO_MBETA:-0.5}"
read -r -a zo_lrs <<< "${ZO_LRS}"
read -r -a zo_eps <<< "${ZO_EPS}"
BS="${BS:-2}"
GC="${GC:-32}"
BETA=0.1
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d)}"

if [[ "${DRY_RUN:-0}" != 1 ]]; then
    if [[ ! -r "${SFT_MODEL_PATH}/config.json" ]]; then
        echo "Cannot read merged SFT checkpoint at ${SFT_MODEL_PATH}" >&2
        exit 1
    fi
    mkdir -p "${MY_ROOT}/logs"
fi

CACHE_LEADER_ID=""

submit() {
    local method="$1" lr="$2" eps="$3" momentum="$4"
    local steps="${MAX_STEPS}"
    local seed_tag=""
    if [[ "${method}" == dpo ]]; then
        steps="${DPO_MAX_STEPS}"
    elif [[ -n "${SEED:-}" ]]; then
        if [[ ! "${SEED}" =~ ^[0-9]+$ ]]; then
            echo "SEED must be a nonnegative integer" >&2
            return 2
        fi
        seed_tag="_seed${SEED}"
    fi
    local exp_name="${MODEL_TAG}_${PREFERENCE_DATASET}_${method}_lr${lr}_eps${eps}_mb${momentum}_bs${BS}_gc${GC}_s${steps}${seed_tag}_${RUN_TAG}"

    local job_id dependency="independent"
    local sbatch_args=(--parsable --nodes=1 --ntasks=1 --gpus="${N_GPU:-1}")
    if [[ -n "${WALLTIME:-}" ]]; then
        sbatch_args+=(--time="${WALLTIME}")
    fi
    if [[ "${method}" != dpo ]]; then
        if [[ -z "${CACHE_LEADER_ID}" ]]; then
            dependency="cache leader"
        else
            dependency="afterok:${CACHE_LEADER_ID}"
            sbatch_args+=(--dependency="${dependency}" --kill-on-invalid-dep=yes)
        fi
    fi

    echo "${exp_name} beta=${BETA} checkpoint=${SFT_MODEL_PATH} [${dependency}] time=${WALLTIME:-worker-default}"
    if [[ "${method}" != dpo ]]; then
        echo "  seed=${SEED:-42} eval_every=${EVAL_EVERY:-20} eval_batches=${EVAL_BATCHES:-50} checkpoint_every=${CHECKPOINT_EVERY:-100} save_total_limit=${SAVE_TOTAL_LIMIT:-2}"
    fi
    if [[ "${DRY_RUN:-0}" == 1 ]]; then
        job_id=DRY_RUN_CACHE_LEADER
    else
        job_id=$(REPO_ROOT="${REPO_ROOT}" SFT_MODEL_PATH="${SFT_MODEL_PATH}" \
            MODEL_TAG="${MODEL_TAG}" PREFERENCE_DATASET="${PREFERENCE_DATASET}" \
            METHOD="${method}" EXP_NAME="${exp_name}" LR="${lr}" EPS="${eps}" \
            MBETA="${momentum}" BETA="${BETA}" BS="${BS}" GC="${GC}" MAX_STEPS="${steps}" \
            sbatch "${sbatch_args[@]}" \
            --job-name="${MODEL_TAG}_${PREFERENCE_DATASET}_${method}" \
            --output="${MY_ROOT}/logs/${exp_name}_%j.out" \
            --error="${MY_ROOT}/logs/${exp_name}_%j.err" \
            --export=ALL \
            "${REPO_ROOT}/jobs/llama1b/sweep_worker.sh")
        # --parsable may return jobid;cluster.
        job_id=${job_id%%;*}
        if [[ ! "${job_id}" =~ ^[0-9]+$ ]]; then
            echo "Could not parse Slurm job ID: ${job_id}" >&2
            return 1
        fi
        echo "Submitted Slurm job ${job_id}"
    fi

    if [[ "${method}" != dpo && -z "${CACHE_LEADER_ID}" ]]; then
        CACHE_LEADER_ID="${job_id}"
    fi
}

if [[ "${METHOD}" == all || "${METHOD}" == dpo ]]; then
    submit dpo "${FO_LR}" na na
fi

# Cross the learning-rate and finite-difference scales on both datasets.
for lr in "${zo_lrs[@]}"; do
    for eps in "${zo_eps[@]}"; do
        if [[ "${METHOD}" == all || "${METHOD}" == mezo ]]; then
            submit mezo "${lr}" "${eps}" 0.0
        fi
    done
    if [[ "${METHOD}" == all || "${METHOD}" == cazodpo ]]; then
        submit cazodpo "${lr}" "${CAZO_EPS}" "${CAZO_MBETA}"
    fi
done
