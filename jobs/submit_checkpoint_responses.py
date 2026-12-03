#!/usr/bin/env python3
"""Submit response generation for the listed Llama 1B and Qwen 0.6B runs."""

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import subprocess

REPO = Path(__file__).resolve().parents[1]
RUN_NAMES = """
llama1b_hh_cazodpo_lr1e-6_eps5e-4_mb0.0_bs2_gc32_s-1_seed42_20261118
llama1b_hh_dpo_lr1e-6_epsna_mbna_bs2_gc32_s-1_20261118
llama1b_ultrafeedback_cazodpo_lr1e-7_eps1e-4_mb0.5_bs2_gc32_s-1_seed42_20261118
llama1b_ultrafeedback_dpo_lr1e-6_epsna_mbna_bs2_gc32_s-1_20261118
llama1b_ultrafeedback_mezo_lr1e-7_eps5e-4_mb0.0_bs2_gc32_s-1_seed42_20261118
qwen06b_alpaca5395545_hh_cazodpo_lr5e-6_eps1e-4_mb0.5_bs4_gc32_s-1_seed42_20261120
qwen06b_alpaca5395545_hh_dpo_lr1e-6_epsna_mbna_bs4_gc32_s-1_20261119
qwen06b_alpaca5395545_hh_mezo_lr5e-6_eps1e-4_mb0.0_bs4_gc32_s-1_seed42_20261120
qwen06b_alpaca5395545_ultrafeedback_cazodpo_lr1e-6_eps1e-4_mb0.5_bs4_gc32_s-1_seed42_20261120
qwen06b_alpaca5395545_ultrafeedback_dpo_lr1e-6_epsna_mbna_bs4_gc32_s-1_20261119
qwen06b_alpaca5395545_ultrafeedback_mezo_lr1e-6_eps5e-4_mb0.0_bs4_gc32_s-1_seed42_20261120
""".split()
TRAINING_JOBS = {
    "5642372": "llama1b_hh_cazodpo_lr1e-6_eps5e-4_mb0.5_bs2_gc32_s-1_seed42_full_dpoch_20261123",
}
STEP = re.compile(r"checkpoint-(\d+)(?:\.pt)?")


def checkpoint_name(path):
    match = STEP.fullmatch(path.name)
    return f"step_{int(match[1])}" if match else path.name


def discover_checkpoints(run, runs, checkpoints):
    found = {}
    for directory in (checkpoints / run, runs / run):
        for stage in (directory, directory / "dpo"):
            if not stage.is_dir():
                continue
            for path in sorted(stage.iterdir()):
                if not (STEP.fullmatch(path.name) or path.name == "final_model"):
                    continue
                if path.suffix == ".pt" and path.is_file() and path.stat().st_size:
                    found.setdefault(checkpoint_name(path), path)
                elif path.is_dir() and (path / "config.json").is_file() and (
                    any(path.glob("model*.safetensors")) or any(path.glob("pytorch_model*.bin"))
                ):
                    found[checkpoint_name(path)] = path
    return found


def completed_checkpoints(output_roots, num_samples):
    completed = set()
    known_runs = set(RUN_NAMES).union(TRAINING_JOBS.values())
    for root in output_roots:
        for config_path in root.rglob("config.json"):
            if not (config_path.parent / "responses").is_dir():
                continue
            try:
                config = json.loads(config_path.read_text())
            except json.JSONDecodeError:
                continue
            params = config.get("parameters", {})
            if params.get("num_samples") != num_samples or params.get("seed") != 42:
                continue
            if params.get("temperature") != 0.7 or params.get("max_new_tokens") != 512:
                continue
            for name, source in config.get("models", {}).items():
                path = Path(source)
                run = next((part for part in path.parts if part in known_runs), None)
                if run is None:
                    continue
                responses = config_path.parent / "responses" / f"{name}_responses.jsonl"
                if not responses.is_file():
                    continue
                try:
                    with responses.open() as handle:
                        records = [json.loads(line) for line in handle]
                    ids = [record["id"] for record in records
                           if isinstance(record.get("response"), str)
                           and isinstance(record.get("prompt_plain"), str)]
                except (json.JSONDecodeError, KeyError):
                    continue
                if sorted(ids) == list(range(num_samples)):
                    completed.add((params["dataset"], run, checkpoint_name(path)))
    return completed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?",
                        help="Shared output root (default: ROOT/outputs)")
    parser.add_argument("--root", type=Path, default=REPO.parent, help="Parent of runs and checkpoints")
    parser.add_argument("--existing-output", action="append", type=Path, default=[],
                        help="Additional output directory to scan for completed responses")
    parser.add_argument("--training-job", choices=tuple(TRAINING_JOBS),
                        help="Generate responses only for the selected training job")
    parser.add_argument("--num-samples", type=int, default=500)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.num_samples < 1:
        parser.error("--num-samples must be positive")

    root = args.root.resolve()
    output = (args.output or root / "outputs").resolve()
    runs, checkpoints = root / "runs", root / "checkpoints"
    scan_roots = dict.fromkeys(path.resolve() for path in
                              (output, root / "outputs", REPO / "outputs", *args.existing_output))
    completed = completed_checkpoints(scan_roots, args.num_samples)
    commands = []
    selected_runs = [TRAINING_JOBS[args.training_job]] if args.training_job else RUN_NAMES
    for run in selected_runs:
        family = run.split("_", 1)[0]
        dataset = "ultrafeedback" if "_ultrafeedback_" in run else "hh"
        template = runs / f"sft_alpaca_{family}_5395545/sft/final_model"
        found = discover_checkpoints(run, runs, checkpoints)
        if not found:
            parser.error(f"No loadable checkpoints found for {run}")
        pending = sorted((name, path) for name, path in found.items()
                         if (dataset, run, name) not in completed)
        skipped = sorted(set(found) - {name for name, _ in pending})
        print(f"{run}: {len(pending)} to generate; skipped {', '.join(skipped) or 'none'}", flush=True)
        if pending and not (template / "config.json").is_file():
            parser.error(f"Missing SFT template: {template}")
        model_output = output / family
        run_output = model_output / dataset / run
        if not pending:
            continue
        existing_config = run_output / "config.json"
        if existing_config.is_file():
            params = json.loads(existing_config.read_text())["parameters"]
            if params["num_samples"] != args.num_samples:
                parser.error(f"{run_output} uses a different sample count; use a separate output root")
        command = [
            "sbatch", "--parsable", f"--chdir={REPO}",
            f"--job-name={run}_responses", "--dependency=singleton",
            f"--output={model_output}/slurm/{run}_%j.out",
            str(REPO / "jobs/run_llm_eval.sh"),
            "--generate-only", "--append-responses", "--dataset", dataset,
            "--output-dir", str(run_output),
            "--checkpoint-template", str(template), "--tokenizer-template", str(template),
            "--num-samples", str(args.num_samples),
        ]
        for name, path in pending:
            command.extend(("--model", f"{name}={path}"))
        commands.append((model_output / "slurm", command))

    if not commands:
        print("All discovered checkpoints already have responses.")
        return
    for log_dir, command in commands:
        if args.dry_run:
            print(" ".join(shlex.quote(arg) for arg in command))
        else:
            log_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run(command, check=True, env={**os.environ, "ZODPO_REPO_ROOT": str(REPO)})


if __name__ == "__main__":
    main()
