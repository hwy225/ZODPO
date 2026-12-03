import os
import re
import torch
import transformers
import hydra
from omegaconf import OmegaConf, DictConfig
from trl import DPOTrainer, DPOConfig
from preference_datasets_hh import load_preference_split, extract_ultrafeedback_messages, render_dpo_text
from transformers import TrainerCallback
from transformers.trainer_utils import get_last_checkpoint
from preference_tokenizer import configure_preference_tokenizer

def set_seed(seed: int):
    transformers.set_seed(seed)

def extract_dpo_messages(example):
    def parse_to_messages(text):
        parts = re.split(r'\n\n(Human|Assistant):', text)
        msgs = []
        for j in range(1, len(parts), 2):
            role = "user" if parts[j].strip() == "Human" else "assistant"
            content = parts[j+1].strip()
            msgs.append({"role": role, "content": content})
        return msgs

    try:
        chosen_full_msgs = parse_to_messages(example['chosen'])
        rejected_full_msgs = parse_to_messages(example['rejected'])

        # fined the last assistant response in both chosen and rejected
        last_assistant_idx = -1
        for idx in range(len(chosen_full_msgs) - 1, -1, -1):
            if chosen_full_msgs[idx]["role"] == "assistant":
                last_assistant_idx = idx
                break
        
        last_rej_idx = -1
        for idx in range(len(rejected_full_msgs) - 1, -1, -1):
            if rejected_full_msgs[idx]["role"] == "assistant":
                last_rej_idx = idx
                break

        if last_assistant_idx == -1 or last_rej_idx == -1:
            return {"prompt": [], "chosen": [], "rejected": []}

        prompt_msgs = chosen_full_msgs[:last_assistant_idx]
        
        chosen_msg = [chosen_full_msgs[last_assistant_idx]]
        rejected_msg = [rejected_full_msgs[last_rej_idx]]

        return {
            "prompt": prompt_msgs,
            "chosen": chosen_msg,
            "rejected": rejected_msg
        }
    except Exception:
        return {"prompt": [], "chosen": [], "rejected": []}


import os
os.environ.setdefault("WANDB_PROJECT", "zo-dpo-memory-test")

class MemoryResetCallback(TrainerCallback):
    def on_train_begin(self, args, state, control, **kwargs):
        torch.cuda.empty_cache()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        print("\n>>> [Memory Sweep] Peak memory stats reset at train begin... <<<\n")

@hydra.main(version_base=None, config_path="config", config_name="config")
def main(config: DictConfig):
    set_seed(config.seed)
    
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if local_rank == 0:
        print("=" * 72)
        print("Trainer   : TRL DPOTrainer Baseline")
        print(f"Reference : {config.loss.sft_model_path}")
        print("=" * 72)

    cache_dir = os.path.expandvars(config.hf_cache_dir)
    dtype = getattr(torch, config.model.policy_dtype)

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        config.model.name_or_path, cache_dir=cache_dir, trust_remote_code=True
    )
    configure_preference_tokenizer(tokenizer, config.loss.sft_model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = transformers.AutoModelForCausalLM.from_pretrained(
        config.model.name_or_path, cache_dir=cache_dir, dtype=dtype,
    )
    ref_model = transformers.AutoModelForCausalLM.from_pretrained(
        config.loss.sft_model_path, cache_dir=cache_dir, dtype=dtype,
    )
    model.gradient_checkpointing_enable()

    ds_cache = os.path.expandvars(config.get("hf_dataset_cache_dir", ""))
    
    dataset_name = config.preference_dataset
    raw_train = load_preference_split(dataset_name, "train", ds_cache)
    raw_eval = load_preference_split(dataset_name, "test", ds_cache)
    extract_messages = extract_dpo_messages if dataset_name == "hh" else extract_ultrafeedback_messages
    
    train_dataset = raw_train.map(
        extract_messages,
        num_proc=8, 
        remove_columns=raw_train.column_names
    ).filter(lambda x: len(x["prompt"]) > 0).map(
        render_dpo_text,
        fn_kwargs={"tokenizer": tokenizer},
        num_proc=8,
        desc="Rendering train conversations",
    )
    
    eval_dataset = raw_eval.map(
        extract_messages,
        num_proc=8, 
        remove_columns=raw_eval.column_names
    ).filter(lambda x: len(x["prompt"]) > 0).map(
        render_dpo_text,
        fn_kwargs={"tokenizer": tokenizer},
        num_proc=8,
        desc="Rendering eval conversations",
    )

    # Match the fixed global eval sample budget used by the ZO worker.
    eval_batches = os.environ.get("EVAL_BATCHES")
    eval_examples_override = os.environ.get("DPO_EVAL_EXAMPLES")
    if eval_examples_override is not None or eval_batches is not None:
        eval_examples = int(eval_examples_override) if eval_examples_override is not None else int(eval_batches) * int(config.batch_size)
        if eval_examples <= 0:
            raise ValueError("EVAL_BATCHES must be positive")
        eval_dataset = eval_dataset.select(range(min(len(eval_dataset), eval_examples)))

    # DPO config
    training_args = DPOConfig(
        output_dir=os.path.join(os.environ.get("RUNS_DIR", "./runs"), config.exp_name),
        beta=config.loss.beta,
        learning_rate=config.trainer.lr,
        lr_scheduler_type=config.trainer.get("lr_scheduler_type", "linear"),
        warmup_ratio=config.trainer.get("warmup_ratio", 0.1),
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size,
        gradient_accumulation_steps=config.get("gradient_accumulation_steps", 1),
        num_train_epochs=config.loss.get("num_epochs") or 1,
        max_steps=config.get("max_steps", -1),
        max_length=config.max_length,
        max_prompt_length=config.max_prompt_length,
        logging_steps=10,
        eval_steps=int(os.environ.get("EVAL_EVERY", "100")),
        eval_strategy="steps",
        save_strategy="steps",
        save_steps=config.get("checkpoint_every", 500),
        save_total_limit=config.get("save_total_limit", 0),
        bf16=(config.model.policy_dtype == "bfloat16"),
        report_to="wandb" if config.wandb.enabled else "none",
        run_name=f"baseline_trl_{config.exp_name}",
        remove_unused_columns=False,
        gradient_checkpointing=True,
        # optim="adamw_8bit", # for server test with limited GPU memory
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=ref_model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        callbacks=[MemoryResetCallback()]
    )

    checkpoint = os.environ.get("DPO_RESUME_CHECKPOINT") if config.get("resume_from_checkpoint", False) else None
    if checkpoint and not os.path.isdir(checkpoint):
        raise ValueError(f"Resume checkpoint directory does not exist: {checkpoint}")
    if not checkpoint and config.get("resume_from_checkpoint", False) and os.path.isdir(training_args.output_dir):
        checkpoint = get_last_checkpoint(training_args.output_dir)
    if local_rank == 0:
        print(f"Resume checkpoint: {checkpoint or 'none (starting from SFT)'}")
    trainer.train(resume_from_checkpoint=checkpoint)

    if torch.cuda.is_available():
        peak_mem_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        print(f"\n" + "="*45)
        print(f"=== EXACT PEAK MEMORY (TRL Baseline): {peak_mem_gb:.2f} GB ===")
        print("="*45 + "\n")

if __name__ == "__main__":
    main()
