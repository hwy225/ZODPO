#!/usr/bin/env bash
set -euo pipefail

export REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
export MODEL_TAG=qwen06b_alpaca5395545
export SFT_MODEL_PATH="${SFT_MODEL_PATH:-/nobackup/proj/disk/ga_llm_hri/personal/weiyun/runs/sft_alpaca_qwen06b_5395545/sft/final_model}"
export N_GPU=1
export BS=4 GC=32
export DPO_MAX_STEPS="${DPO_MAX_STEPS:--1}" MAX_STEPS="${MAX_STEPS:-200}"
export FO_LR="${FO_LR:-1e-6}"
export ZO_LRS="${ZO_LRS:-1e-6 5e-6}"
export ZO_EPS="${ZO_EPS:-1e-4 5e-4}"
export CAZO_EPS="${CAZO_EPS:-1e-4}"
export CAZO_MBETA="${CAZO_MBETA:-0.5}"
export WALLTIME="${WALLTIME:-10:00:00}"
export DPO_EVAL_EVERY="$([[ "${1:-}" == hh ]] && echo 200 || echo 100)"
export DPO_CHECKPOINT_EVERY="${DPO_EVAL_EVERY}"
export DPO_EVAL_EXAMPLES=500
export DPO_SAVE_TOTAL_LIMIT=0
export CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-200}"
export SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-1}"

# Reuse the model-parameterized launcher and its common-header resolution.
exec bash "${REPO_ROOT}/jobs/llama1b/submit_sweep.sh" "${1:?Specify hh or ultrafeedback}" "${2:-all}"
