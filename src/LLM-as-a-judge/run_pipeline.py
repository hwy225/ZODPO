"""Generate preference-test responses and judge model pairs."""

import argparse
from collections import Counter, deque
from contextlib import contextmanager
import csv
from itertools import combinations
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from urllib.error import URLError
from urllib.request import urlopen

SCRIPTS = Path(__file__).resolve().parent


def resolve_model(path):
    if (path / "config.json").is_file():
        return path
    if (path / "adapter_config.json").is_file():
        raise ValueError(f"Merge the PEFT adapter before evaluation: {path}")
    exports = [candidate for candidate in (
        path / "final_model", path / "dpo/final_model", path / "sft/final_model"
    ) if (candidate / "config.json").is_file()]
    if len(exports) == 1:
        return exports[0]
    if not exports:
        checkpoints = [
            candidate for candidate in path.glob("checkpoint-*")
            if re.fullmatch(r"checkpoint-\d+", candidate.name)
            and (candidate / "config.json").is_file()
        ]
        if checkpoints:
            return max(checkpoints, key=lambda candidate: int(candidate.name.split("-")[1]))
    raise ValueError(f"Cannot select a model from {path}; pass a specific HF export or checkpoint")


def prepare_model(path, template, export):
    if path.suffix != ".pt":
        return resolve_model(path)
    if not path.is_file():
        raise FileNotFoundError(f"Raw checkpoint is missing or inaccessible: {path}")
    if template is None:
        raise ValueError(f"{path} needs --checkpoint-template with matching model config and tokenizer")

    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    template = resolve_model(template)
    state_dict = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(template))
    model.load_state_dict(state_dict, strict=True, assign=True)
    model.tie_weights()
    model.save_pretrained(export)
    AutoTokenizer.from_pretrained(template).save_pretrained(export)
    return export


def cached_model(model):
    from huggingface_hub import snapshot_download
    from huggingface_hub.constants import HF_HUB_CACHE
    from huggingface_hub.errors import LocalEntryNotFoundError

    path = Path(model).expanduser()
    if not path.is_dir():
        try:
            path = Path(snapshot_download(model, local_files_only=True))
        except LocalEntryNotFoundError:
            snapshots = Path(HF_HUB_CACHE) / ("models--" + model.replace("/", "--")) / "snapshots"
            complete = [candidate for candidate in snapshots.iterdir() if has_judge_weights(candidate)] if snapshots.is_dir() else []
            if len(complete) == 1:
                return complete[0].resolve()
            raise ValueError(
                f"Cannot resolve {model} in {snapshots}. Pass a complete local snapshot "
                "with --judge-model or restore the model to the configured HF cache."
            ) from None
    if not has_judge_weights(path):
        raise ValueError(f"Missing judge config or weights in {path}")
    return path.resolve()


def has_judge_weights(path):
    if not (path / "config.json").is_file():
        return False
    for index_name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        index = path / index_name
        if index.is_file():
            shards = set(json.loads(index.read_text())["weight_map"].values())
            if all((path / shard).is_file() for shard in shards):
                return True
    return any((path / name).is_file() for name in ("model.safetensors", "pytorch_model.bin"))


def run_script(script, *args):
    subprocess.run([sys.executable, str(SCRIPTS / script), *map(str, args)], check=True)


def wait_for_judge(server, url, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = server.poll()
        if status is not None:
            raise RuntimeError(f"vLLM exited with status {status} before becoming ready; see judge.log")
        try:
            with urlopen(f"{url}/models", timeout=2) as response:
                if any(item["id"] == "judge" for item in json.load(response)["data"]):
                    return
        except (URLError, TimeoutError):
            pass
        time.sleep(2)
    raise TimeoutError(f"vLLM did not become ready within {timeout}s; see judge.log")


def write_table(files, output, judge):
    fields = [
        "dataset", "model_a", "model_b", "judge_model", "n", "valid_n", "wins_a", "wins_b",
        "ties", "invalid", "win_rate_a", "win_rate_b", "tie_rate",
        "both_orders_tie", "order_disagreement",
    ]
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for dataset, model_a, model_b, path in files:
            with path.open(encoding="utf-8") as judgments:
                counts = Counter()
                both_tie = 0
                for line in judgments:
                    record = json.loads(line)
                    counts[record["winner"]] += 1
                    if record["winner"] == "tie" and record["verdict_ab"] == record["verdict_ba"] == "tie":
                        both_tie += 1
            wins_a, wins_b, ties = (counts[key] for key in ("model_a", "model_b", "tie"))
            valid = wins_a + wins_b + ties
            rates = [count / valid if valid else "" for count in (wins_a, wins_b, ties)]
            writer.writerow([
                dataset, model_a, model_b, judge, sum(counts.values()), valid, wins_a, wins_b,
                ties, counts["invalid"], *rates, both_tie, ties - both_tie,
            ])


@contextmanager
def judge_server(output, judge_path, args):
    url = f"http://127.0.0.1:{args.port}/v1"
    log_path = output / "judge.log"
    print(f"Starting vLLM. Server log: {log_path}", flush=True)
    with log_path.open("w") as log:
        server = subprocess.Popen([
            sys.executable, "-m", "vllm.entrypoints.openai.api_server",
            "--model", str(judge_path), "--served-model-name", "judge",
            "--host", "127.0.0.1", "--port", str(args.port), "--dtype", "bfloat16",
            "--tensor-parallel-size", str(args.judge_tp),
            "--max-num-seqs", str(args.concurrency),
            "--max-model-len", str(args.judge_context), "--gpu-memory-utilization", "0.8",
            *(["--enforce-eager"] if args.judge_eager else []),
        ], stdout=log, stderr=subprocess.STDOUT)
        try:
            try:
                wait_for_judge(server, url, args.judge_startup_timeout)
            except (RuntimeError, TimeoutError):
                with log_path.open(encoding="utf-8", errors="replace") as server_log:
                    tail = "".join(deque(server_log, maxlen=100))
                print(f"vLLM startup failed. Last lines from {log_path}\n{tail}",
                      file=sys.stderr, flush=True)
                raise
            yield url
        finally:
            server.terminate()
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


def smoke_judge(output, judge_path, args):
    import asyncio
    from judge_winrate import build_judge_requests, run_judging

    prompt = "Human: What is the capital of Sweden? Reply with the city name."
    requests = build_judge_requests(
        {0: {"prompt_plain": prompt, "response": "Stockholm"}},
        {0: {"prompt_plain": prompt, "response": "Oslo"}},
        "correct", "incorrect",
    )
    for request in requests:
        request["disable_thinking"] = args.judge_no_thinking
    output.mkdir(parents=True, exist_ok=False)
    with judge_server(output, judge_path, args) as url:
        results = asyncio.run(run_judging(requests, url, "judge", concurrency=2))
    (output / "smoke_results.json").write_text(json.dumps(results, indent=2) + "\n")
    verdicts = {result["order"]: result["verdict"] for result in results}
    if verdicts != {"AB": "A", "BA": "B"}:
        raise RuntimeError(f"Unexpected smoke verdicts {verdicts}; see {output / 'smoke_results.json'}")
    print(f"PASS: judge loaded and returned AB=A, BA=B; results in {output}")


def judge_evaluations(evaluations, output, judge_path, args):
    from judge_winrate import build_judge_requests, load_responses

    comparisons = []
    for dataset, directory in evaluations:
        config = json.loads((directory / "config.json").read_text())
        if config["parameters"]["dataset"] != dataset:
            raise ValueError(f"Wrong dataset for {directory}: expected {dataset}")
        names = config["models"]
        if args.baseline is not None and args.baseline not in names:
            raise ValueError(f"Baseline {args.baseline} missing from {directory}")
        response_dir = directory / "responses"
        responses = {name: load_responses(str(response_dir), name) for name in names}
        expected = config["parameters"]["num_samples"]
        if any(len(records) != expected for records in responses.values()):
            raise ValueError(f"Incomplete response generation in {directory}")
        pairs = (combinations(names, 2) if args.baseline is None else
                 ((args.baseline, name) for name in names if name != args.baseline))
        for model_a, model_b in config.get("judge_pairs", pairs):
            build_judge_requests(responses[model_a], responses[model_b], model_a, model_b)
            comparisons.append((dataset, model_a, model_b, response_dir, directory / "judgments"))

    output.mkdir(parents=True, exist_ok=True)
    config = {
        "judge_model": args.judge_model,
        "judge_snapshot": str(judge_path),
        "evaluations": [(dataset, str(path)) for dataset, path in evaluations],
        "parameters": vars(args),
    }
    files = []
    thinking_args = ["--disable-thinking"] if args.judge_no_thinking else []
    with judge_server(output, judge_path, args) as url:
        (output / "judge_config.json").write_text(json.dumps(config, default=str, indent=2) + "\n")
        for dataset, model_a, model_b, response_dir, judgments in comparisons:
            run_script(
                "judge_winrate.py", "--response_dir", response_dir, "--model_a", model_a,
                "--model_b", model_b, "--judge_url", url, "--judge_model", "judge",
                "--output_dir", judgments, "--concurrency", args.concurrency,
                "--dataset", dataset, *thinking_args,
            )
            files.append((dataset, model_a, model_b, judgments / f"{model_a}_vs_{model_b}.jsonl"))
    write_table(files, output / "winrate.csv", args.judge_model)
    print(f"Win rate table: {output / 'winrate.csv'}")


def prepare_late_judge(original, late, output, hh_paper_only=False):
    """Build a new evaluation from matching original and late response files."""
    selected = {
        "hh": {
            "dpo_200": ("dpo", ("dpo_1200", "dpo_2400")),
            "cazodpo_400": ("cazodpo", ("cazodpo_1200", "cazodpo_2400")),
        },
        "ultrafeedback": {
            "mezo_700": ("mezo", ("mezo_900",)),
            "cazodpo_500": ("cazodpo", ("cazodpo_900",)),
        },
    }
    cross_method = {
        "hh": [("dpo_1200", "cazodpo_1200"), ("dpo_2400", "cazodpo_2400")],
        "ultrafeedback": [
            ("dpo_900", "mezo_900"), ("dpo_900", "cazodpo_900"), ("mezo_900", "cazodpo_900"),
        ],
    }
    if hh_paper_only:
        selected = {"hh": selected["hh"]}
    settings = ("dataset", "num_samples", "seed", "temperature", "max_new_tokens", "tokenizer_template")
    prepared = []
    for dataset, methods in selected.items():
        original_dir, late_dir = original / dataset, late / dataset
        original_config = json.loads((original_dir / "config.json").read_text())
        late_config = json.loads((late_dir / "config.json").read_text())
        parameters = original_config["parameters"]
        if parameters["dataset"] != dataset or any(
            parameters.get(key) != late_config["parameters"].get(key) for key in settings
        ):
            raise ValueError(f"Generation settings differ between the two {dataset} response sets")

        sources = {"sft": (original_dir, original_config, "sft")}
        pairs = []
        for early, (original_name, checkpoints) in methods.items():
            sources[early] = (original_dir, original_config, original_name)
            for name in checkpoints:
                sources[name] = (late_dir, late_config, name)
                pairs.extend([("sft", name), (early, name)])
        if dataset == "ultrafeedback":
            sources["dpo_900"] = (original_dir, original_config, "dpo")
        pairs.extend(cross_method[dataset])
        if hh_paper_only:
            sources["mezo_600"] = (original_dir, original_config, "mezo")
            pairs = [("dpo_2400", "mezo_600"), ("dpo_2400", "cazodpo_1200")]
            sources = {name: sources[name] for name in dict.fromkeys(name for pair in pairs for name in pair)}

        models = {}
        response_files = {}
        for name, (directory, config, source_name) in sources.items():
            models[name] = config["models"][source_name]
            source = directory / "responses" / f"{source_name}_responses.jsonl"
            if not source.is_file() or not source.stat().st_size:
                raise FileNotFoundError(f"Missing generated responses: {source}")
            response_files[name] = source.resolve()
        prepared.append((dataset, {
            "models": models, "parameters": parameters, "judge_pairs": pairs,
            "response_sources": {name: str(path) for name, path in response_files.items()},
        }, response_files))

    output.mkdir(parents=True)
    evaluations = []
    for dataset, config, response_files in prepared:
        directory = output / dataset
        response_dir = directory / "responses"
        response_dir.mkdir(parents=True)
        for name, source in response_files.items():
            (response_dir / f"{name}_responses.jsonl").symlink_to(source)
        (directory / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        evaluations.append((dataset, directory))
    return evaluations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--checkpoint-template", type=Path,
                        help="Matching HF config and tokenizer for raw .pt checkpoints")
    parser.add_argument("--output-dir", type=Path, help="New directory for this evaluation")
    parser.add_argument("--judge-model", default="Qwen/Qwen2.5-7B-Instruct")
    cache = parser.add_mutually_exclusive_group()
    cache.add_argument("--check-cache", action="store_true", help="Check judge weights without a GPU")
    cache.add_argument("--list-cache", action="store_true", help="List model IDs in the configured HF cache")
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--smoke-judge", action="store_true")
    stage.add_argument("--generate-only", action="store_true")
    stage.add_argument("--judge-late", type=Path, nargs=2, metavar=("ORIGINAL_DIR", "LATE_DIR"),
                       help="Judge selected checkpoint pairs using existing response files")
    stage.add_argument("--judge-only", nargs="+", metavar="DATASET=DIR")
    parser.add_argument("--dataset", choices=("hh", "ultrafeedback"), default="hh")
    parser.add_argument("--tokenizer-template", type=Path)
    parser.add_argument("--judge-eager", action="store_true",
                        help="Run the judge without compilation or CUDA graph capture")
    parser.add_argument("--judge-startup-timeout", type=int, default=900,
                        help="Seconds to wait for the vLLM server")
    parser.add_argument("--hh-paper-only", action="store_true",
                        help="With --judge-late, judge the two missing HH paper comparisons")
    parser.add_argument("--append-responses", action="store_true",
                        help="Keep existing models in the generation manifest")
    parser.add_argument("--judge-no-thinking", action="store_true")
    parser.add_argument("--judge-tp", type=int, default=1)
    parser.add_argument("--baseline", help="Compare against this model. Default: all pairs")
    parser.add_argument("--num-samples", type=int, default=500)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--judge-context", type=int, default=8192)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()
    if args.list_cache:
        from huggingface_hub import scan_cache_dir

        cache_info = scan_cache_dir()
        for repo in sorted(cache_info.repos, key=lambda entry: entry.repo_id):
            if repo.repo_type == "model":
                print(repo.repo_id)
        for warning in cache_info.warnings:
            print(warning, file=sys.stderr)
        return
    if args.check_cache:
        print(cached_model(args.judge_model))
        return

    if min(args.num_samples, args.max_new_tokens, args.judge_context,
           args.concurrency, args.judge_tp, args.judge_startup_timeout) < 1:
        parser.error("Sample count, token limits, concurrency and judge TP must be positive")

    if args.smoke_judge:
        if args.output_dir is None:
            parser.error("--smoke-judge needs --output-dir")
        from importlib.metadata import version

        print(f"Judge environment: vLLM {version('vllm')}, Transformers {version('transformers')}",
              flush=True)
        judge_path = cached_model(args.judge_model)
        print(f"Judge snapshot: {judge_path}", flush=True)
        smoke_judge(args.output_dir.resolve(), judge_path, args)
        return

    if args.hh_paper_only and not args.judge_late:
        parser.error("--hh-paper-only requires --judge-late")

    if args.judge_late:
        if args.output_dir is None or args.baseline is not None:
            parser.error("--judge-late needs --output-dir and uses its own comparison pairs")
        original, late = (path.resolve() for path in args.judge_late)
        output = args.output_dir.resolve()
        judge_path = cached_model(args.judge_model)
        evaluations = prepare_late_judge(original, late, output, hh_paper_only=args.hh_paper_only)
        judge_evaluations(evaluations, output, judge_path, args)
        return

    if args.judge_only:
        if args.output_dir is None:
            parser.error("--judge-only needs --output-dir")
        evaluations = []
        for entry in args.judge_only:
            dataset, separator, directory = entry.partition("=")
            if not separator or not directory or dataset not in ("hh", "ultrafeedback"):
                parser.error(f"Expected hh=DIR or ultrafeedback=DIR: {entry}")
            evaluations.append((dataset, Path(directory).resolve()))
        output = args.output_dir.resolve()
        judge_evaluations(evaluations, output, cached_model(args.judge_model), args)
        return

    models = {}
    for entry in args.model:
        name, separator, path = entry.partition("=")
        if (not separator or not path or not re.fullmatch(r"[\w.-]+", name)
                or "_vs_" in name or name in models):
            parser.error(f"Expected a unique NAME=PATH: {entry}")
        models[name] = Path(path).expanduser().resolve()
    minimum_models = 1 if args.generate_only else 2
    if len(models) < minimum_models or args.output_dir is None:
        parser.error(f"Provide at least {minimum_models} --model argument(s) and --output-dir")
    if args.baseline is not None and args.baseline not in models:
        parser.error("--baseline must name one of the supplied models")

    if args.append_responses and not args.generate_only:
        parser.error("--append-responses requires --generate-only")
    judge_path = None if args.generate_only else cached_model(args.judge_model)
    output = args.output_dir.resolve()
    config_path = output / "config.json"
    responses = output / "responses"
    model_sources = {name: str(path) for name, path in models.items()}
    current_parameters = json.loads(json.dumps(vars(args), default=str))
    parameters = current_parameters
    if args.append_responses and config_path.is_file():
        from judge_winrate import load_responses

        existing = json.loads(config_path.read_text())
        parameters = existing["parameters"]
        for key in ("dataset", "num_samples", "seed", "temperature", "max_new_tokens", "tokenizer_template"):
            if parameters.get(key) != current_parameters[key]:
                parser.error(f"Existing {config_path} uses a different {key}")
        for name, path in model_sources.items():
            response_path = responses / f"{name}_responses.jsonl"
            if (name in existing["models"] and existing["models"][name] != path
                    and response_path.exists()):
                parser.error(f"Existing responses map {name} to a different checkpoint")
            if name in existing["models"] and response_path.is_file():
                try:
                    records = load_responses(str(responses), name)
                except ValueError:
                    continue
                if sorted(records) == list(range(args.num_samples)):
                    del models[name]
        model_sources = {**existing["models"], **model_sources}

    output.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps({
        "models": model_sources,
        "checkpoint_template": args.checkpoint_template,
        "judge_snapshot": judge_path,
        "parameters": parameters,
    }, default=str, indent=2) + "\n")
    tokenizer_args = (["--tokenizer-template", args.tokenizer_template]
                      if args.tokenizer_template else [])
    for name, path in models.items():
        with tempfile.TemporaryDirectory(prefix="judge-model-") as scratch:
            generation_path = prepare_model(path, args.checkpoint_template, Path(scratch) / "model")
            run_script(
                "generate_responses.py", "--model_paths", generation_path, "--model_names", name,
                "--output_dir", responses, "--num_samples", args.num_samples,
                "--max_new_tokens", args.max_new_tokens, "--temperature", args.temperature,
                "--seed", args.seed, "--dataset", args.dataset, *tokenizer_args,
            )

    if not args.generate_only:
        judge_evaluations([(args.dataset, output)], output, judge_path, args)


if __name__ == "__main__":
    main()
