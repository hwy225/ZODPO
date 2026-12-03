#!/usr/bin/env bash
#SBATCH -A naiss2026-4-1136-gpu
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH --mem=32G
#SBATCH -t 00:30:00
#SBATCH --array=0-2%1
#SBATCH -J merge_uf_sft
#SBATCH -o /nobackup/proj/disk/ga_llm_hri/personal/weiyun/logs/merge_uf_sft_%A_%a.log

set -eo pipefail
source "/nobackup/proj/disk/ga_llm_hri/personal/weiyun/ZODPO/jobs/common_header.sh"
set -u

adapter_names=(llama3b qwen06b gemma4b)
model_names=(llama3.2-3b qwen3-0.6b gemma-3-4b)
adapter="${SHARED_ROOT}/apo_other_datasets/ultrafeedback ${adapter_names[SLURM_ARRAY_TASK_ID]}/sft/checkpoint-157"
output="${RUNS_DIR}/merged_sft/${adapter_names[SLURM_ARRAY_TASK_ID]}/${model_names[SLURM_ARRAY_TASK_ID]}-sft-uf-checkpoint157"
export HF_HUB_OFFLINE=1

if [[ ! -e "${output}" ]]; then
    python "${REPO_ROOT}/jobs/merge_peft_adapter.py" \
        --adapter "${adapter}" --output "${output}" \
        --cache-dir "${HUGGINGFACE_HUB_CACHE}"
fi

python - "${output}" <<'PY'
import sys
from pathlib import Path

from transformers import AutoModelForCausalLM, AutoTokenizer

path = Path(sys.argv[1])
if (path / "adapter_config.json").exists():
    raise RuntimeError(f"Expected a standalone checkpoint: {path}")
model = AutoModelForCausalLM.from_pretrained(
    path, local_files_only=True, device_map="cpu", torch_dtype="auto"
)
tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
print(f"LOAD_OK {path} parameters={sum(p.numel() for p in model.parameters())} vocab={len(tokenizer)}")
PY
