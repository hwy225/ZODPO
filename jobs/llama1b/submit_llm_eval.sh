#!/usr/bin/env bash
# Submit from any directory inside the cluster checkout's parent layout.
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
root="$(dirname "$repo")"
runs="${RUNS_DIR:-$root/runs}"
checkpoints="${CHECKPOINT_DIR:-$root/checkpoints}"
sft="${SFT_LLAMA1B:-$runs/sft_alpaca_llama1b_5395545/sft/final_model}"
output_kind=eval_qwen35
if [[ "${LATE_ONLY:-0}" == 1 ]]; then
    output_kind=late_responses
fi
output="${1:-$root/outputs/llama1b/$output_kind}"
output="$(python3 -c 'import os,sys; print(os.path.abspath(sys.argv[1]))' "$output")"
judge="${JUDGE_MODEL:-Qwen/Qwen3.5-27B}"
judge_gpus="${JUDGE_GPUS:-1}"
samples="${NUM_SAMPLES:-500}"

hh_dpo="$runs/llama1b_hh_dpo_lr1e-6_epsna_mbna_bs2_gc32_s-1_20261118/checkpoint-200"
hh_mezo="$checkpoints/llama1b_hh_mezo_lr5e-6_eps5e-4_mb0.0_bs2_gc32_s-1_seed42_20261118/dpo/checkpoint-600.pt"
hh_cazo="$checkpoints/llama1b_hh_cazodpo_lr1e-6_eps5e-4_mb0.0_bs2_gc32_s-1_seed42_20261118/dpo/checkpoint-400.pt"
uf_dpo="$runs/llama1b_ultrafeedback_dpo_lr1e-6_epsna_mbna_bs2_gc32_s-1_20261118/checkpoint-900"
uf_mezo="$checkpoints/llama1b_ultrafeedback_mezo_lr1e-7_eps5e-4_mb0.0_bs2_gc32_s-1_seed42_20261118/dpo/checkpoint-700.pt"
uf_cazo="$checkpoints/llama1b_ultrafeedback_cazodpo_lr1e-7_eps1e-4_mb0.5_bs2_gc32_s-1_seed42_20261118/dpo/checkpoint-500.pt"

worker="$repo/jobs/run_llm_eval.sh"
export ZODPO_REPO_ROOT="$repo"

submit() {
    if [[ "${DRY_RUN:-0}" == 1 ]]; then
        printf 'sbatch' >&2
        printf ' %q' "$@" >&2
        printf '\n' >&2
        return
    fi
    sbatch "$@"
}

submit_judge() {
    local judge_args=()
    if [[ "${JUDGE_NO_THINKING:-0}" == 1 || "$judge" == Qwen/Qwen3* ]]; then
        judge_args+=(--judge-no-thinking)
    fi
    if [[ "${JUDGE_EAGER:-0}" == 1 ]]; then
        judge_args+=(--judge-eager)
    fi
    submit --parsable --chdir="$repo" --job-name=llama1b_judge --gpus="$judge_gpus" \
        --output="$output/slurm/judge_%j.out" "$@" "$worker" \
        --judge-only "hh=$output/hh" "ultrafeedback=$output/ultrafeedback" \
        --output-dir "$output" --judge-model "$judge" --judge-tp "$judge_gpus" "${judge_args[@]}"
}

if [[ "${JUDGE_ONLY:-0}" == 1 ]]; then
    if [[ "${LATE_ONLY:-0}" == 1 ]]; then
        echo "LATE_ONLY and JUDGE_ONLY are separate modes" >&2
        exit 2
    fi
    if [[ "${DRY_RUN:-0}" != 1 ]]; then
        for data in hh ultrafeedback; do
            for model in sft dpo mezo cazodpo; do
                test -s "$output/$data/responses/${model}_responses.jsonl" || {
                    echo "Missing responses for $data/$model in $output" >&2
                    exit 1
                }
            done
        done
        mkdir -p "$output/slurm"
    fi
    submit_judge
    exit
fi

hh_models=("sft=$sft" "dpo=$hh_dpo" "mezo=$hh_mezo" "cazodpo=$hh_cazo")
uf_models=("sft=$sft" "dpo=$uf_dpo" "mezo=$uf_mezo" "cazodpo=$uf_cazo")
if [[ "${LATE_ONLY:-0}" == 1 ]]; then
    hh_models=(
        "dpo_1200=${hh_dpo%-200}-1200"
        "dpo_2400=${hh_dpo%-200}-2400"
        "cazodpo_1200=${hh_cazo%-400.pt}-1200.pt"
        "cazodpo_2400=${hh_cazo%-400.pt}-2400.pt"
    )
    uf_models=(
        "mezo_900=${uf_mezo%-700.pt}-900.pt"
        "cazodpo_900=${uf_cazo%-500.pt}-900.pt"
    )
fi

if [[ "${DRY_RUN:-0}" != 1 ]]; then
    missing=0
    for entry in "sft=$sft" "${hh_models[@]}" "${uf_models[@]}"; do
        path="${entry#*=}"
        if [[ "$path" != *.pt ]]; then
            path="$path/config.json"
        fi
        if [[ ! -r "$path" ]]; then
            echo "Missing checkpoint input: $path" >&2
            missing=1
        fi
    done
    (( missing == 0 )) || exit 1
    mkdir -p "$(dirname "$output")"
    mkdir "$output"
    mkdir "$output/slurm"
fi

submit_generation() {
    local data="$1" model
    shift
    local model_args=()
    for model in "$@"; do
        model_args+=(--model "$model")
    done
    submit --parsable --chdir="$repo" --job-name="llama1b_${data}_gen" \
        --output="$output/slurm/${data}_%j.out" "$worker" \
        --generate-only --dataset "$data" --output-dir "$output/$data" \
        --checkpoint-template "$sft" --tokenizer-template "$sft" --num-samples "$samples" \
        "${model_args[@]}"
}

hh_job="$(submit_generation hh "${hh_models[@]}")"
uf_job="$(submit_generation ultrafeedback "${uf_models[@]}")"
if [[ "${DRY_RUN:-0}" == 1 ]]; then
    hh_job=HH_JOB
    uf_job=UF_JOB
fi
if [[ "${LATE_ONLY:-0}" == 1 ]]; then
    printf 'HH: %s\nUltraFeedback: %s\nOutput: %s\n' "$hh_job" "$uf_job" "$output"
    exit
fi
judge_job="$(submit_judge --dependency="afterok:${hh_job%%;*}:${uf_job%%;*}" --kill-on-invalid-dep=yes)"
if [[ "${DRY_RUN:-0}" == 1 ]]; then
    judge_job=JUDGE_JOB
fi
printf 'HH: %s\nUltraFeedback: %s\nJudge: %s\nOutput: %s\n' \
    "$hh_job" "$uf_job" "$judge_job" "$output"
