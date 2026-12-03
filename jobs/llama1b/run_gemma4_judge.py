#!/usr/bin/env python3
"""Rejudge Llama 1B with HH MeZO at step 400 and HH CA-ZODPO at momentum 0.5."""

import argparse
import json
from pathlib import Path
import subprocess

REPO = Path(__file__).resolve().parents[2]
WORKER = REPO / "jobs/run_llm_eval.sh"
JUDGE = "google/gemma-4-31B-it"
HH_CAZO_RUN = "llama1b_hh_cazodpo_lr1e-6_eps5e-4_mb0.5_bs2_gc32_s-1_seed42_full_dpoch_20261123"
SETTINGS = ("dataset", "num_samples", "seed", "temperature", "max_new_tokens", "tokenizer_template")
# Source, original response name, and exact checkpoint step for each evaluation alias.
SOURCES = {
    "hh": {
        "dpo_2400": ("late", "dpo_2400", 2400),
        "mezo_400": ("generated", "mezo_400", 400),
        "cazodpo_1200": ("hh_cazo_mb05", "step_1200", 1200),
    },
    "ultrafeedback": {
        "dpo_900": ("original", "dpo", 900),
        "mezo_700": ("original", "mezo", 700),
        "cazodpo_900": ("late", "cazodpo_900", 900),
    },
}


def run_worker(*arguments):
    subprocess.run(["bash", str(WORKER), *map(str, arguments)], cwd=REPO, check=True)


def read_config(directory):
    return json.loads((directory / "config.json").read_text())


def find_response_batch(root, name, override):
    candidates = (override,) if override else (root / name, root / "llama1b" / name.removeprefix("llama1b_"))
    for directory in candidates:
        if all((directory / dataset / "config.json").is_file() for dataset in SOURCES):
            return directory.resolve()
    raise FileNotFoundError(
        f"No complete {name} response batch. Expected hh/config.json and ultrafeedback/config.json "
        f"under one of: {', '.join(map(str, candidates))}"
    )

def generate(directory, models, params):
    template = params["tokenizer_template"]
    run_worker(
        "--generate-only", "--append-responses", "--dataset", params["dataset"],
        "--output-dir", directory,
        *(argument for name, checkpoint in models.items()
          for argument in ("--model", f"{name}={checkpoint}")),
        "--checkpoint-template", template, "--tokenizer-template", template,
        "--num-samples", params["num_samples"], "--seed", params["seed"],
        "--temperature", params["temperature"], "--max-new-tokens", params["max_new_tokens"],
    )


def prepare_dataset(dataset, original, late, output, greedy=False, hh_mezo_checkpoint=None,
                    uf_mezo_checkpoint=None, responses_root=None):
    original_dir = original / dataset
    original_config = read_config(original_dir)
    params = original_config["parameters"]
    if params["dataset"] != dataset:
        raise ValueError(f"Wrong dataset in {original_dir / 'config.json'}")

    generated_dir = output / "generated_hh_mezo_400"
    directories = {"original": original_dir, "late": late / dataset, "generated": generated_dir}
    configs = {"original": original_config, "late": read_config(late / dataset)}
    if dataset == "hh":
        cazo_dir = (responses_root or original.parent) / "llama1b" / "hh" / HH_CAZO_RUN
        directories["hh_cazo_mb05"] = cazo_dir
        cazo_config = read_config(cazo_dir)
        cazo_checkpoint = Path(cazo_config["models"]["step_1200"])
        if cazo_checkpoint.parts[-3:] != (HH_CAZO_RUN, "dpo", "checkpoint-1200.pt"):
            raise ValueError(f"Unexpected HH CA-ZODPO momentum 0.5 checkpoint: {cazo_checkpoint}")
        configs["hh_cazo_mb05"] = cazo_config
        old_checkpoint = Path(original_config["models"]["mezo"])
        if old_checkpoint.name != "checkpoint-600.pt":
            raise ValueError(f"Unexpected original HH MeZO checkpoint: {old_checkpoint}")
        checkpoint = hh_mezo_checkpoint or old_checkpoint.with_name("checkpoint-400.pt")
        if checkpoint.name != "checkpoint-400.pt" or not checkpoint.is_file():
            raise FileNotFoundError(
                f"HH MeZO step 400 checkpoint is missing or inaccessible: {checkpoint}. "
                "Restore checkpoint-400.pt or pass its current path with --hh-mezo-checkpoint."
            )
        configs["generated"] = {"models": {"mezo_400": str(checkpoint)}, "parameters": params}
        if not greedy:
            generate(generated_dir, configs["generated"]["models"], params)
            configs["generated"] = read_config(generated_dir)

    for config in configs.values():
        if any(config["parameters"].get(key) != params.get(key) for key in SETTINGS):
            raise ValueError(f"Incompatible generation settings for {dataset}")

    directory = output / dataset
    response_dir = directory / "responses"
    models = {}
    response_sources = {}
    sources = {"sft": ("original", "sft", None), **SOURCES[dataset]}
    for alias, (source, name, step) in sources.items():
        checkpoint = configs[source]["models"][name]
        if dataset == "ultrafeedback" and alias == "mezo_700" and uf_mezo_checkpoint:
            checkpoint = str(uf_mezo_checkpoint)
        if step is not None and Path(checkpoint).name not in (
            f"checkpoint-{step}", f"checkpoint-{step}.pt",
        ):
            raise ValueError(f"Unexpected checkpoint for {dataset}/{alias}: {checkpoint}")
        models[alias] = checkpoint
        response_sources[alias] = directories[source] / "responses" / f"{name}_responses.jsonl"

    if greedy:
        params = {**params, "temperature": 0.0}
        generate(directory, models, params)
        response_sources = {name: response_dir / f"{name}_responses.jsonl" for name in models}

    response_dir.mkdir(parents=True, exist_ok=True)
    for alias, path in response_sources.items():
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(f"Missing responses: {path}")
        path = path.resolve()
        link = response_dir / f"{alias}_responses.jsonl"
        if not greedy and (not link.is_symlink() or link.resolve() != path):
            link.symlink_to(path)
        response_sources[alias] = str(path)

    dpo, mezo, cazo = SOURCES[dataset]
    pairs = [("sft", name) for name in (dpo, mezo, cazo)] + [(dpo, mezo), (dpo, cazo)]
    (directory / "config.json").write_text(json.dumps({
        "models": models,
        "parameters": params,
        "judge_pairs": pairs,
        "response_sources": response_sources,
    }, indent=2) + "\n")
    return f"{dataset}={directory}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses-root", type=Path, default=REPO.parent / "outputs")
    parser.add_argument("--original-responses-dir", type=Path, help="Original batch containing hh and ultrafeedback")
    parser.add_argument("--late-responses-dir", type=Path, help="Late batch containing hh and ultrafeedback")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--judge-model", default=JUDGE)
    parser.add_argument("--judge-tp", type=int, default=2)
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--judge-startup-timeout", type=int, default=900)
    parser.add_argument("--judge-eager", action="store_true")
    parser.add_argument("--hh-mezo-checkpoint", type=Path,
                        help="Current path to HH MeZO job 5424878's checkpoint-400.pt")
    parser.add_argument("--uf-mezo-checkpoint", type=Path,
                        help="Current path to the original UltraFeedback MeZO checkpoint-700.pt")
    parser.add_argument("--greedy", action="store_true", help="Regenerate all answers with temperature 0")
    args = parser.parse_args()
    if min(args.judge_tp, args.judge_startup_timeout) < 1:
        parser.error("--judge-tp and --judge-startup-timeout must be positive")
    if args.uf_mezo_checkpoint and not args.greedy:
        parser.error("--uf-mezo-checkpoint requires --greedy")
    root = args.responses_root.resolve()
    original = find_response_batch(root, "llama1b_eval_qwen35", args.original_responses_dir)
    late = find_response_batch(root, "llama1b_late_responses", args.late_responses_dir)
    default_name = "gemma4_judge_hh_mb05_greedy" if args.greedy else "gemma4_judge_hh_mb05"
    output = (args.output_dir or root / "llama1b" / default_name).resolve()
    if (output / "winrate.csv").exists() or any(output.glob("*/judgments/*.jsonl")):
        parser.error("Judgments already exist. Choose a new --output-dir.")

    uf_mezo_checkpoint = None
    if args.greedy:
        uf_config = read_config(original / "ultrafeedback")
        uf_mezo_checkpoint = args.uf_mezo_checkpoint or Path(uf_config["models"]["mezo"])
        if (uf_mezo_checkpoint.name != "checkpoint-700.pt"
                or not uf_mezo_checkpoint.is_file()):
            parser.error(f"Restore the UltraFeedback MeZO checkpoint at {uf_mezo_checkpoint} "
                         "or pass its current path with --uf-mezo-checkpoint.")

    run_worker("--check-cache", "--judge-model", args.judge_model)
    evaluations = [
        prepare_dataset(dataset, original, late, output, greedy=args.greedy,
                        hh_mezo_checkpoint=args.hh_mezo_checkpoint,
                        uf_mezo_checkpoint=uf_mezo_checkpoint, responses_root=root)
        for dataset in SOURCES
    ]
    run_worker(
        "--judge-only", *evaluations, "--output-dir", output,
        "--judge-model", args.judge_model, "--judge-tp", args.judge_tp,
        "--judge-startup-timeout", args.judge_startup_timeout,
        *(["--judge-eager"] if args.judge_eager else []),
        "--judge-no-thinking", "--port", args.port,
    )


if __name__ == "__main__":
    main()
