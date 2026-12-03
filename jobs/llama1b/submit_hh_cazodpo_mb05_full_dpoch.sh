#!/usr/bin/env bash
# Run from the Arrhenius checkout. Set DRY_RUN=1 to preview the submission.
set -euo pipefail

export MY_ROOT="${MY_ROOT:-/nobackup/proj/disk/ga_llm_hri/personal/weiyun}"
export MODEL_TAG=llama1b
export SFT_MODEL_PATH="${SFT_MODEL_PATH:-${MY_ROOT}/runs/sft_alpaca_llama1b_5395545/sft/final_model}"
export RUN_TAG="${RUN_TAG:-full_dpoch_$(date +%Y%m%d)}"
export WALLTIME="${WALLTIME:-12:00:00}"

# Match the HH full-epoch run 5424879, changing only optimizer momentum.
export ZO_LRS=1e-6 CAZO_EPS=5e-4 CAZO_MBETA=0.5
export MAX_STEPS=-1 SEED=42 BS=2 GC=32 N_GPU=2
export EVAL_EVERY=200 EVAL_BATCHES=250 CHECKPOINT_EVERY=200 SAVE_TOTAL_LIMIT=0

exec bash "$(dirname "$0")/sweep_hh.sh" cazodpo
