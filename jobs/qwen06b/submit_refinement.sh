#!/usr/bin/env bash
set -euo pipefail

export REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
export RUN_TAG="${RUN_TAG:-$(date +%Y%m%d)_refine}"
export MAX_STEPS=200
export EVAL_EVERY=20
export EVAL_BATCHES=50
export CHECKPOINT_EVERY=100
export SAVE_TOTAL_LIMIT=0
group="${1:-all}"
case "$group" in
    all|hh|ultrafeedback) ;;
    *) echo "Usage: $0 [all|hh|ultrafeedback]" >&2; exit 2 ;;
esac

submit() {
    local dataset=$1 method=$2 lr=$3 eps=$4 momentum=$5 seed=$6
    SEED="$seed" ZO_LRS="$lr" ZO_EPS="$eps" CAZO_EPS="$eps" CAZO_MBETA="$momentum"         bash "$REPO_ROOT/jobs/qwen06b/submit_sweep.sh" "$dataset" "$method"
}

if [[ "$group" == all || "$group" == hh ]]; then
    submit hh mezo 2e-6 1e-4 0 42
    submit hh mezo 3e-6 1e-4 0 42
    submit hh mezo 5e-6 1e-4 0 43
    submit hh cazodpo 3e-6 1e-4 0.5 42
    submit hh cazodpo 5e-6 1e-4 0 42
    submit hh cazodpo 5e-6 5e-4 0.5 42
fi
if [[ "$group" == all || "$group" == ultrafeedback ]]; then
    submit ultrafeedback mezo 5e-7 5e-4 0 42
    submit ultrafeedback mezo 1e-6 5e-4 0 43
    submit ultrafeedback cazodpo 1e-6 5e-4 0.5 42
    submit ultrafeedback cazodpo 1e-6 1e-4 0 42
    submit ultrafeedback cazodpo 1e-6 1e-4 0.5 43
fi
