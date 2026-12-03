"""
Generate responses for a set of prompts using multiple models and save the results in JSONL format.
Support running multiple models (SFT / FODPO / ZODPO) concurrently, with results saved in JSONL format.

Usage:
  python generate_responses.py \
    --model_paths sft_model fodpo_model zodpo_model \
    --model_names sft fodpo zodpo \
    --output_dir outputs/ \
    --num_samples 500 \
    --seed 42
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from preference_datasets_hh import extract_ultrafeedback_messages, load_preference_split
from preference_tokenizer import configure_preference_tokenizer


def parse_to_messages(text):
    parts = re.split(r'\n\n(Human|Assistant):', text)
    msgs = []
    for j in range(1, len(parts), 2):
        role = "user" if parts[j].strip() == "Human" else "assistant"
        content = parts[j+1].strip()
        msgs.append({"role": role, "content": content})
    return msgs

def load_test_prompts(dataset_name, num_samples=500, seed=42, cache_dir=None):
    dataset = load_preference_split(dataset_name, "test", cache_dir).shuffle(seed=seed)
    prompts = []
    for item in dataset:
        if len(prompts) >= num_samples:
            break
        if dataset_name == "ultrafeedback":
            pair = extract_ultrafeedback_messages(item)
            if not pair["prompt"]:
                continue
            prompt_msgs = pair["prompt"]
            reference_msg = pair["chosen"][0]["content"]
        else:
            messages = parse_to_messages(item["chosen"])
            if len(messages) < 2 or messages[-1]["role"] != "assistant":
                continue
            prompt_msgs = messages[:-1]
            reference_msg = messages[-1]["content"]

        # prepare plain prompt for judge
        plain_context = ""
        for m in prompt_msgs:
            role_name = {"user": "Human", "assistant": "Assistant", "system": "System"}[m["role"]]
            plain_context += f"{role_name}: {m['content']}\n\n"
        
        prompts.append({
            "id": len(prompts),
            "messages": prompt_msgs,
            "prompt_plain": plain_context.strip(), 
            "reference": reference_msg,
        })
        
    if len(prompts) != num_samples:
        raise ValueError(f"Requested {num_samples} prompts, found {len(prompts)}")
    return prompts


def generate_with_vllm(
    model_path: str,
    model_name: str,
    tokenizer: AutoTokenizer,
    prompts: list[dict],
    output_path: str,
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    top_p: float = 0.9,
    tensor_parallel_size: int = 1,
    seed: int = 42,
):
    """Generate responses for a list of prompts using vLLM and save to JSONL."""
    print(f"\n[INFO] Loading model: {model_name} from {model_path}")
    
    llm = LLM(
        model=model_path,
        tokenizer=tokenizer.name_or_path,
        tensor_parallel_size=tensor_parallel_size,
        gpu_memory_utilization=0.90,
        dtype="bfloat16",
        max_model_len=8192,
    )
    
    sampling_params = SamplingParams(
        temperature=temperature,
        top_p=1.0 if temperature == 0 else top_p,
        max_tokens=max_new_tokens,
        seed=seed,
    )
    
    prompt_texts = [
        tokenizer.apply_chat_template(p["messages"], tokenize=False, add_generation_prompt=True)
        for p in prompts
    ]
    
    print(f"[INFO] Generating {len(prompt_texts)} responses...")
    token_prompts = [{"prompt_token_ids": tokenizer(text, add_special_tokens=False).input_ids}
                     for text in prompt_texts]
    outputs = llm.generate(token_prompts, sampling_params)
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for prompt_meta, prompt_text, output in zip(prompts, prompt_texts, outputs, strict=True):
            generated_text = output.outputs[0].text.strip()
            record = {
                "id": prompt_meta["id"],
                "prompt_templated": prompt_text,
                "prompt_plain": prompt_meta["prompt_plain"],
                "reference": prompt_meta["reference"],
                "model": model_name,
                "response": generated_text,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    
    print(f"[INFO] Saved {len(prompts)} responses to {output_path}")
    
    # release GPU memory immediately after generation
    del llm
    import torch
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_paths", nargs="+", required=True,
                        help="Model checkpoint paths, e.g., /path/to/sft /path/to/fodpo /path/to/zodpo")
    parser.add_argument("--model_names", nargs="+", required=True,
                        help="Model names, e.g., sft fodpo zodpo")
    parser.add_argument("--output_dir", default="outputs/responses",
                        help="Output directory")
    parser.add_argument("--num_samples", type=int, default=500,
                        help="Number of samples to take from the test set (recommended: 200-1000)")
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--tensor_parallel_size", type=int, default=1,
                        help="TP size for vLLM, adjust based on your GPU memory and model size")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for dataset shuffling and vLLM generation")
    parser.add_argument("--cache_dir", type=str, default=None,
                        help="Cache directory for Hugging Face datasets")
    parser.add_argument("--dataset", choices=("hh", "ultrafeedback"), default="hh")
    parser.add_argument("--tokenizer-template", help="Training tokenizer and prompt format override")
    args = parser.parse_args()
    
    assert len(args.model_paths) == len(args.model_names), \
        "Error: --model_paths and --model_names must have the same length!"
    
    prompts = load_test_prompts(args.dataset, args.num_samples, args.seed, args.cache_dir)
    
    for model_path, model_name in zip(args.model_paths, args.model_names):
        tokenizer_path = args.tokenizer_template or model_path
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        configure_preference_tokenizer(tokenizer, tokenizer_path)
        output_path = os.path.join(args.output_dir, f"{model_name}_responses.jsonl")
        generate_with_vllm(
            model_path=model_path,
            model_name=model_name,
            tokenizer=tokenizer,
            prompts=prompts,
            output_path=output_path,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            tensor_parallel_size=args.tensor_parallel_size,
            seed=args.seed,
        )
    
    print("\n[DONE] All responses generated.")


if __name__ == "__main__":
    main()
