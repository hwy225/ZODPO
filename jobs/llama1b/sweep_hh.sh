#!/usr/bin/env bash
set -euo pipefail

exec bash "$(dirname "$0")/submit_sweep.sh" hh "${1:-all}"
