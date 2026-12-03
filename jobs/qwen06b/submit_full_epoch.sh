#!/usr/bin/env bash
# Submit the four selected ZO runs. DRY_RUN=1 prints the submissions.
set -euo pipefail

DATASET="${1:-all}"
case "${DATASET}" in
    all|hh|ultrafeedback) ;;
    *) echo "Usage: bash $0 [all|hh|ultrafeedback]" >&2; exit 2 ;;
esac

export MAX_STEPS=-1
export SEED=42
export SAVE_TOTAL_LIMIT=0
export EVAL_BATCHES="${EVAL_BATCHES:-500}"
export WALLTIME="${WALLTIME:-12:00:00}"
LAUNCHER="$(cd "$(dirname "$0")" && pwd)/submit_sweep.sh"

if [[ "${DATASET}" == all || "${DATASET}" == hh ]]; then
    EVAL_EVERY=200 CHECKPOINT_EVERY=200 ZO_LRS=5e-6 ZO_EPS=1e-4 \
        bash "${LAUNCHER}" hh mezo
    EVAL_EVERY=200 CHECKPOINT_EVERY=200 ZO_LRS=5e-6 CAZO_EPS=1e-4 CAZO_MBETA=0.5 \
        bash "${LAUNCHER}" hh cazodpo
fi

if [[ "${DATASET}" == all || "${DATASET}" == ultrafeedback ]]; then
    EVAL_EVERY=100 CHECKPOINT_EVERY=100 ZO_LRS=1e-6 ZO_EPS=5e-4 \
        bash "${LAUNCHER}" ultrafeedback mezo
    EVAL_EVERY=100 CHECKPOINT_EVERY=100 ZO_LRS=1e-6 CAZO_EPS=1e-4 CAZO_MBETA=0.5 \
        bash "${LAUNCHER}" ultrafeedback cazodpo
fi
