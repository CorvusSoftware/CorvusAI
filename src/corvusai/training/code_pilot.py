"""Reproducible from-scratch Python expression completion research pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from corvusai.evaluation.restricted import check_expression
from corvusai.inference.brain import BrainSession
from corvusai.models.modern import ModernConfig, ModernCorvusTransformer
from corvusai.tokenization.bpe import ByteBPE
from corvusai.training.bpe_trainer import train_bpe
from corvusai.training.manifest import load_manifest

FAMILIES = ("add", "subtract", "multiply", "divide", "remainder", "lower_bound",
            "upper_bound", "distance")


@dataclass(frozen=True)
class Task:
    identifier: str
    family: str
    prompt: str
    reference: str
    cases: list[tuple[int, int]]


def _operation(family: str, n: int, x: int) -> int:
    match family:
        case "add":
            return x + n
        case "subtract":
            return x - n
        case "multiply":
            return x * n
        case "divide":
            return x // n
        case "remainder":
            return x % n
        case "lower_bound":
            return max(x, n)
        case "upper_bound":
            return min(x, n)
        case "distance":
            return abs(x - n)
        case _:
            raise ValueError("Unknown task family")


def _task(family: str, n: int, split: str) -> Task:
    descriptions = {
        "add": (f"Add {n} to the input integer x.", f"x + {n}"),
        "subtract": (f"Subtract {n} from the input integer x.", f"x - {n}"),
        "multiply": (f"Multiply the input integer x by {n}.", f"x * {n}"),
        "divide": (f"Floor divide the input integer x by {n}.", f"x // {n}"),
        "remainder": (f"Return the remainder of x divided by {n}.", f"x % {n}"),
        "lower_bound": (f"Return x with a minimum allowed value of {n}.",
                        f"x if x >= {n} else {n}"),
        "upper_bound": (f"Return x with a maximum allowed value of {n}.",
                        f"x if x <= {n} else {n}"),
        "distance": (f"Return the absolute distance of integer x from {n}.",
                     f"x - {n} if x >= {n} else {n} - x"),
    }
    description, reference = descriptions[family]
    identifier = f"{split}_{family}_{n}"
    # Names and constants are disjoint between splits; templates are shared.
    prompt = f'def {identifier}(x):\n    """{description}"""\n    return '
    inputs = (-2 * n, -1, 0, 1, n - 1, n, n + 1, 2 * n + 3)
    return Task(identifier, family, prompt, reference,
                [(x, _operation(family, n, x)) for x in inputs])


def build_tasks(seed: int = 42) -> dict[str, list[Task]]:
    """Create distinct constant ranges, not a random split of duplicate rows."""
    splits = {}
    for split, constants in (("train", range(2, 18)), ("validation", range(18, 22)),
                             ("test", range(22, 26))):
        tasks = [_task(family, n, split) for family in FAMILIES for n in constants]
        random.Random(seed).shuffle(tasks)
        splits[split] = tasks
    return splits


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def build_dataset(output: Path, seed: int = 42) -> tuple[Path, Path, list[Task]]:
    """Materialize original synthetic examples; test data stays outside the corpus."""
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("Output must be a new or empty directory")
    output.mkdir(parents=True, exist_ok=True)
    corpus = output / "corpus"
    corpus.mkdir()
    splits = build_tasks(seed)
    manifest = {"format": "corvus-dataset-manifest-v2", "root": str(corpus.resolve()),
                "train": [], "validation": [], "rejected_counts": {},
                "notes": "Original synthetic AGPL-3.0-only pilot; fixed split by constants."}
    for split in ("train", "validation"):
        folder = corpus / split
        folder.mkdir()
        for task in splits[split]:
            relative = f"{split}/{task.identifier}.py"
            data = (task.prompt + task.reference + "\n").encode("utf-8")
            (corpus / relative).write_bytes(data)
            manifest[split].append({"path": relative, "sha256": hashlib.sha256(data).hexdigest(),
                                    "bytes": len(data), "license": "AGPL-3.0-only"})
    path = output / "manifest.json"
    _write_json(path, manifest)
    _write_json(output / "test_tasks.json", [asdict(task) for task in splits["test"]])
    return corpus, path, splits["test"]


def evaluate(session: BrainSession, tasks: list[Task], *, seed: int,
             max_new_tokens: int = 48) -> dict[str, object]:
    if not tasks or max_new_tokens < 1:
        raise ValueError("Tasks and positive generation length are required")
    results = []
    for index, task in enumerate(tasks):
        full = session.complete(task.prompt, max_new_tokens=max_new_tokens,
                                temperature=0.1, seed=seed + index)
        # Score the first return-expression line, not arbitrary trailing code.
        suffix = full[len(task.prompt):].partition("\n")[0] if full.startswith(task.prompt) else ""
        score = check_expression(suffix, task.cases)
        results.append({"id": task.identifier, "family": task.family,
                        "completion": suffix, "exact_match": suffix.strip() == task.reference,
                        **score})
    per_family = {}
    for family in FAMILIES:
        rows = [row for row in results if row["family"] == family]
        if rows:
            per_family[family] = {"correct": sum(row["correct"] for row in rows),
                                  "tasks": len(rows)}
    return {"tasks": len(results), "correct": sum(row["correct"] for row in results),
            "supported": sum(row["supported"] for row in results),
            "exact_matches": sum(row["exact_match"] for row in results),
            "per_family": per_family, "results": results}


def run_pilot(output: Path, *, steps: int = 300, seed: int = 42,
              device: str = "cpu", max_new_tokens: int = 48) -> dict[str, object]:
    if steps < 1 or max_new_tokens < 1:
        raise ValueError("Steps and generation length must be positive")
    corpus, manifest, test = build_dataset(output, seed)
    verified = load_manifest(corpus, manifest)
    tokenizer = output / "tokenizer.json"
    # Raw bytes keep this small experiment transparent and avoid unknown tokens.
    ByteBPE.train([data for _, data in verified.train], merges=0).save(tokenizer)
    config = ModernConfig(vocab_size=256, context_length=64, width=48,
                          heads=4, kv_heads=2, layers=2)
    torch.manual_seed(seed)
    initial = ModernCorvusTransformer(config)
    parameters = sum(parameter.numel() for parameter in initial.parameters())
    baseline = output / "baseline.pt"
    torch.save({"format": "corvus-modern-bpe-checkpoint-v1", "config": vars(config),
                "model": initial.state_dict(),
                "tokenizer_sha256": hashlib.sha256(tokenizer.read_bytes()).hexdigest()}, baseline)
    del initial
    baseline_report = evaluate(BrainSession(baseline, tokenizer_path=tokenizer, device=device),
                               test, seed=seed, max_new_tokens=max_new_tokens)
    model = output / "model"
    train_bpe(corpus, tokenizer, model, manifest=manifest, architecture="modern",
              width=config.width, heads=config.heads, kv_heads=config.kv_heads,
              layers=config.layers, context_length=config.context_length, batch_size=4,
              steps=steps, seed=seed, device=device, eval_every=min(25, steps),
              checkpoint_every=25)
    best = model / "best.pt"
    trained_report = evaluate(BrainSession(best, tokenizer_path=tokenizer, device=device),
                              test, seed=seed, max_new_tokens=max_new_tokens)
    report = {
        "format": "corvus-code-pilot-v1", "seed": seed, "steps": steps, "device": device,
        "torch_version": str(torch.__version__), "max_new_tokens": max_new_tokens,
        "parameters": parameters, "train_tasks": len(verified.train),
        "validation_tasks": len(verified.validation), "test_tasks": len(test),
        "manifest_sha256": verified.sha256,
        "benchmark_sha256": hashlib.sha256((output / "test_tasks.json").read_bytes()).hexdigest(),
        "tokenizer_sha256": hashlib.sha256(tokenizer.read_bytes()).hexdigest(),
        "baseline_sha256": hashlib.sha256(baseline.read_bytes()).hexdigest(),
        "best_sha256": hashlib.sha256(best.read_bytes()).hexdigest(),
        "baseline": baseline_report, "trained": trained_report,
        "notes": "Shared templates, held-out constants; first-line restricted integer "
                 "expression tests only. Not general Python correctness or HumanEval pass@k.",
    }
    _write_json(output / "report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--max-new-tokens", type=int, default=48)
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(1)
    report = run_pilot(args.output, steps=args.steps, seed=args.seed, device=args.device,
                       max_new_tokens=args.max_new_tokens)
    print(json.dumps({key: report[key] for key in
                      ("parameters", "train_tasks", "validation_tasks", "test_tasks")}))
    for key in ("baseline", "trained"):
        print(json.dumps({"phase": key, "correct": report[key]["correct"],
                          "tasks": report[key]["tasks"]}))


if __name__ == "__main__":
    main()
