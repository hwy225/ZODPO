#!/usr/bin/env bash
set -euo pipefail

root="${MY_ROOT:-/nobackup/proj/disk/ga_llm_hri/personal/weiyun}"
export MODEL_TAG=llama3b
export SFT_MODEL_PATH="${SFT_MODEL_PATH:-${root}/runs/merged_sft/llama3b/llama3.2-3b-sft-uf-checkpoint157}"
export BS="${BS:-1}"
export GC="${GC:-64}"
exec bash "$(dirname "$0")/../llama1b/submit_sweep.sh" ultrafeedback "${1:-all}"
