#!/usr/bin/env python3
"""Merge a PEFT adapter into its base model and save a standalone model."""

import argparse
import json
import os
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--cache-dir", required=True)
    args = parser.parse_args()

    adapter = Path(args.adapter).resolve()
    output = Path(args.output).resolve()
    staging = output.with_name(f".{output.name}.tmp-{os.environ.get('SLURM_JOB_ID', os.getpid())}")

    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")
    if staging.exists():
        raise FileExistsError(f"Staging directory already exists: {staging}")
    if not (adapter / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Missing adapter_config.json in {adapter}")

    with (adapter / "adapter_config.json").open() as config_file:
        adapter_config = json.load(config_file)
    base_name = adapter_config["base_model_name_or_path"]
    print(f"Base model: {base_name}", flush=True)
    print(f"Adapter:    {adapter}", flush=True)
    print(f"Output:     {output}", flush=True)

    base = AutoModelForCausalLM.from_pretrained(
        base_name,
        cache_dir=args.cache_dir,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        device_map="cpu",
    )
    peft_model = PeftModel.from_pretrained(base, adapter, is_trainable=False)
    merged = peft_model.merge_and_unload(safe_merge=True)

    staging.mkdir(parents=True)
    merged.save_pretrained(staging, safe_serialization=True, max_shard_size="5GB")

    tokenizer_source = adapter if (adapter / "tokenizer_config.json").is_file() else base_name
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_source,
        cache_dir=args.cache_dir,
        local_files_only=True,
    )
    tokenizer.save_pretrained(staging)

    if not (staging / "config.json").is_file():
        raise RuntimeError("Merged output is missing config.json")
    if not list(staging.glob("*.safetensors")):
        raise RuntimeError("Merged output is missing safetensors weights")
    if (staging / "adapter_config.json").exists():
        raise RuntimeError("Merged output unexpectedly contains adapter_config.json")

    staging.rename(output)
    print("MERGE_OK", flush=True)


if __name__ == "__main__":
    main()
