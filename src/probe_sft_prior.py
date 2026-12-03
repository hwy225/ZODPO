"""Paired forward-only SFT direction probe on HH. Writes one JSON record per arm."""
import argparse
import json
import os
from itertools import islice
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from preference_datasets_hh import get_chat_template_iterator
from preference_tokenizer import configure_preference_tokenizer
from trainer import AGZOEngine, ZOTrainerBase, get_batch_logps


def forward(model, batch):
    ids, mask = ZOTrainerBase._concat_cr(batch)
    return model(ids, attention_mask=mask, use_cache=False)


def logps(model, batches):
    results = []
    for batch in batches:
        logits = forward(model, batch).logits
        chosen, rejected = logits.chunk(2)
        c = get_batch_logps(chosen, batch["chosen_labels"], True)
        r = get_batch_logps(rejected, batch["rejected_labels"], True)
        results.append(torch.stack([c, r], dim=1).cpu())
        del logits, chosen, rejected
    return torch.cat(results)


def get_batches(tokenizer, split, count, args):
    batches = get_chat_template_iterator(
        tokenizer, split=split, dataset_name="hh", batch_size=2,
        seed=args.seed, shuffle=True, n_epochs=1, max_length=2048,
        max_prompt_length=1024, cache_dir=args.dataset_cache, silent=True,
    )
    result = [{k: v.cuda() for k, v in b.items()} for b in islice(batches, count)]
    if len(result) != count:
        raise ValueError(f"Insufficient {split} data")
    return result


def set_arm(model, original, delta, bases, scale):
    energy = dict(linear_raw=0., linear_projected=0., fallback=0., actual=0.)
    changed = 0
    for name, param in model.named_parameters():
        w = original[name].to(param.device)
        d = delta[name].to(param.device)
        basis = bases.get(name)
        raw = d.float().square().sum().item()
        if basis is not None:
            energy["linear_raw"] += raw
            d = (d @ basis.T) @ basis
            energy["linear_projected"] += d.float().square().sum().item()
        else:
            energy["fallback"] += raw
        param.copy_(torch.add(w, d, alpha=scale))
        actual = param.float() - w.float()
        energy["actual"] += actual.square().sum().item()
        changed += actual.count_nonzero().item()
    return dict(energy=energy, changed=changed)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sft", required=True)
    p.add_argument("--base", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--dataset-cache", default=os.getenv("HF_DATASETS_CACHE"))
    p.add_argument("--scales", nargs="+", type=float, default=[0.1, 0.5])
    p.add_argument("--basis-batches", type=int, default=3)
    p.add_argument("--eval-batches", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if min(args.scales) <= 0 or min(args.basis_batches, args.eval_batches) < 1:
        p.error("Scales and batch counts must be positive")
    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.sft)
    configure_preference_tokenizer(tok, args.sft)
    tok.pad_token = tok.eos_token
    opts = dict(torch_dtype=torch.bfloat16, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.sft, device_map={"": "cuda"}, **opts).eval()
    base = AutoModelForCausalLM.from_pretrained(args.base, **opts)
    original = {n: w.cpu() for n, w in model.named_parameters()}
    delta = {n: w - base.get_parameter(n) for n, w in original.items()}
    del base
    if not any(d.count_nonzero().item() for d in delta.values()):
        raise ValueError("Base and SFT weights are identical in BF16")
    train = get_batches(tok, "train", args.basis_batches, args)
    test = get_batches(tok, "test", args.eval_batches, args)
    ref = logps(model, test)
    engine = AGZOEngine(model, power_iter_steps=5, rank=1)

    with args.output.open("x") as out:
        def record(**data):
            out.write(json.dumps(data, allow_nan=False) + "\n")
            out.flush()

        record(settings={**vars(args), "output": str(args.output)}, beta=0.1,
               n_pairs=len(ref), baseline_loss=F.softplus(torch.tensor(0.)).item(),
               reference_logps=ref.tolist())
        # Full checkpoint delta is independent of basis batch, so evaluate it once.
        for idx in range(-1, len(train)):
            for name, w in model.named_parameters():
                w.copy_(original[name])
            bases = {}
            if idx >= 0:
                batch = train[idx]
                engine.collect_dpo(lambda: forward(model, batch), B=len(batch["chosen_labels"]))
                bases = engine.basis
                if not bases:
                    raise RuntimeError("No CAZODPO basis collected")
            for size in args.scales:
                for scale in (size, -size):
                    stats = set_arm(model, original, delta, bases, scale)
                    rewards = 0.1 * (logps(model, test) - ref)
                    margins = rewards[:, 0] - rewards[:, 1]
                    loss = F.softplus(-margins)
                    record(direction="full" if idx < 0 else "projected",
                           basis_batch=idx, scale=scale, **stats,
                           margin=margins.mean().item(), loss=loss.mean().item(),
                           pair_margins=margins.tolist())
                    print(idx, scale, stats["changed"], loss.mean().item(), flush=True)
    engine.remove_hooks()


if __name__ == "__main__":
    main()
