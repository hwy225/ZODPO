#!/usr/bin/env bash
set -euo pipefail

exec bash "$(dirname "$0")/submit_sweep.sh" ultrafeedback "${1:-all}"
