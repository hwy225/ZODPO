#!/usr/bin/env python3
"""Prepare and submit checkpoint comparisons using existing responses."""

import argparse
import json
from pathlib import Path
import shlex
import subprocess

REPO = Path(__file__).resolve().parents[1]
WORKER = REPO / "jobs/run_llm_eval.sh"
JUDGE = "Qwen/Qwen3.5-27B"
# Each entry is (FO-DPO, MeZO, CA-ZODPO). Slash-separated names are fallbacks.
SELECTIONS = {
    "llama1b": {
        "hh": {
            "late_mid": ("1800/2000/1200/2400", "600", "1800/2000/1200/2400"),
            "late_end": ("2513/final_model/2400", "600", "2200/2400/final_model/1200"),
        },
        "ultrafeedback": {
            "late_mid": ("800/900", "800/900", "800/900"),
            "late_end": ("948/final_model/900", "final_model/948/900", "final_model/948/900"),
        },
    },
    "qwen06b": {
        "hh": {"early": ("200", "200", "600/400"), "late": ("1200", "1200", "1200")},
        "ultrafeedback": {
            "early": ("300", "300", "300"),
            "late": ("474/final_model/400", "474/final_model/400", "474/final_model/400"),
        },
    },
}
METHODS = ("dpo", "mezo", "cazodpo")
SETTINGS = ("dataset", "num_samples", "seed", "temperature", "max_new_tokens", "tokenizer_template")


def response_catalog(root, family, dataset):
    folders = sorted((root / family / dataset).glob("*"))
    if family == "llama1b":
        folders.extend(path / dataset for path in (
            root / "llama1b_eval_qwen35", root / "llama1b_late_responses",
            root / family / "eval_qwen35", root / family / "late_responses",
        ))
    catalog = {}
    for folder in folders:
        config_path = folder / "config.json"
        if not config_path.is_file():
            continue
        config = json.loads(config_path.read_text())
        params = config["parameters"]
        if params["dataset"] != dataset:
            continue
        for name, checkpoint in config["models"].items():
            response = folder / "responses" / f"{name}_responses.jsonl"
            if not response.is_file():
                continue
            try:
                records = [json.loads(line) for line in response.read_text().splitlines()]
                if sorted(record["id"] for record in records) != list(range(params["num_samples"])):
                    continue
            except (ValueError, KeyError, TypeError):
                continue
            path = Path(checkpoint)
            method = next((key for key in METHODS if any(
                f"_{dataset}_{key}_" in part for part in path.parts
            )), None)
            step = path.stem
            if step.startswith("checkpoint-"):
                step = step[len("checkpoint-"):]
            if method:
                alias = f"{method}_{step}"
            elif name == "sft":
                alias = "sft"
            else:
                continue
            catalog.setdefault(alias, (response.resolve(), checkpoint, params))
    return catalog


def select(root, family, dataset):
    catalog = response_catalog(root, family, dataset)
    pairs = []
    phases = []
    skip_cazo = family == "llama1b" and dataset == "hh"
    if skip_cazo:
        print("llama1b/hh: skipping CA-ZODPO pending the mb0.5 run", flush=True)
    for phase, selectors in SELECTIONS[family][dataset].items():
        names = []
        if len(selectors) != len(METHODS):
            raise ValueError(f"{family}/{dataset}/{phase} needs one selector per method")
        for method, selector in zip(METHODS, selectors):
            if skip_cazo and method == "cazodpo":
                continue
            candidates = [f"{method}_{step}" for step in selector.split("/")]
            match = next((name for name in candidates if name in catalog), None)
            if match is None:
                available = sorted(name for name in catalog if name.startswith(f"{method}_"))
                raise ValueError(
                    f"{family}/{dataset}/{phase}: no complete responses for {candidates}; "
                    f"available for {method}: {', '.join(available) or 'none'}"
                )
            names.append(match)
        dpo, *candidates = names
        phases.append(names)
        pairs.append(("sft", dpo))
        for candidate in candidates:
            pairs.extend([("sft", candidate), (dpo, candidate)])
        print(f"{family}/{dataset} {phase}: {', '.join(names)}", flush=True)
    if len(phases) == 2:
        pairs.extend((early, late) for early, late in zip(*phases) if early != late)
    pairs = list(dict.fromkeys(pairs))
    selected = {name: catalog[name] for pair in pairs for name in pair if name in catalog}
    parameters = selected[phases[0][0]][2]
    for name, (_, _, params) in selected.items():
        if any(params.get(key) != parameters.get(key) for key in SETTINGS):
            raise ValueError(f"Incompatible generation settings for {family}/{dataset}/{name}")
    return pairs, selected, parameters


def prepare(root, family, output, plans):
    output.mkdir(parents=True)
    for dataset, (pairs, selected, params) in plans.items():
        if "sft" not in selected:
            template = params.get("tokenizer_template")
            if not template or not (Path(template) / "config.json").is_file():
                raise ValueError(f"No SFT responses or readable SFT template for {family}/{dataset}")
            sft_output = root / family / dataset / "sft_baseline"
            if (sft_output / "config.json").is_file():
                old = json.loads((sft_output / "config.json").read_text())
                if any(old["parameters"].get(key) != params.get(key) for key in SETTINGS):
                    raise ValueError(f"Incompatible SFT baseline settings in {sft_output}")
            subprocess.run([
                "bash", str(WORKER), "--generate-only", "--append-responses", "--dataset", dataset,
                "--output-dir", str(sft_output), "--model", f"sft={template}",
                "--tokenizer-template", template, "--seed", str(params["seed"]),
                "--num-samples", str(params["num_samples"]), "--temperature", str(params["temperature"]),
                "--max-new-tokens", str(params["max_new_tokens"]),
            ], cwd=REPO, check=True)
            selected["sft"] = (sft_output / "responses/sft_responses.jsonl", template, params)
        folder = output / dataset
        responses = folder / "responses"
        responses.mkdir(parents=True)
        for name, (path, _, _) in selected.items():
            (responses / f"{name}_responses.jsonl").symlink_to(path)
        (folder / "config.json").write_text(json.dumps({
            "models": {name: checkpoint for name, (_, checkpoint, _) in selected.items()},
            "parameters": params,
            "judge_pairs": pairs,
            "response_sources": {name: str(path) for name, (path, _, _) in selected.items()},
        }, indent=2) + "\n")
    subprocess.run([
        "bash", str(WORKER), "--judge-only", *(f"{dataset}={output / dataset}" for dataset in plans),
        "--output-dir", str(output), "--judge-model", JUDGE, "--judge-no-thinking",
    ], cwd=REPO, check=True)


def shell_join(arguments):
    return " ".join(shlex.quote(argument) for argument in arguments)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=tuple(SELECTIONS), required=True)
    parser.add_argument("--responses-root", type=Path, default=REPO.parent / "outputs")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.responses_root.resolve()
    output = (args.output_dir or root / args.family / "followup_judge").resolve()
    if output.exists():
        parser.error(f"Output already exists: {output}; select a new --output-dir")
    plans = {dataset: select(root, args.family, dataset) for dataset in SELECTIONS[args.family]}
    for dataset, (pairs, selected, _) in plans.items():
        if "sft" not in selected:
            print(f"{dataset}: generate missing SFT responses before judging", flush=True)
        for baseline, candidate in pairs:
            print(f"{dataset}: {candidate} vs {baseline}", flush=True)
    if args.worker:
        prepare(root, args.family, output, plans)
        return
    command = [
        "sbatch", "--parsable", f"--chdir={REPO}", "-A", "naiss2026-4-1136-gpu",
        "-p", "gpu", "--gpus=1", "--time=06:00:00", f"--job-name={args.family}_followup_judge",
        "--dependency=singleton", f"--output={output.parent}/slurm/followup_judge_%j.out",
        "--wrap", shell_join(["python3", str(Path(__file__).resolve()), "--worker", "--family",
                            args.family, "--responses-root", str(root), "--output-dir", str(output)]),
    ]
    if args.dry_run:
        print(shell_join(command))
    else:
        (output.parent / "slurm").mkdir(parents=True, exist_ok=True)
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
