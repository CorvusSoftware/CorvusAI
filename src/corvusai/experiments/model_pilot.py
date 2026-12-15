"""Train and measure a small contextual CorvusBrain model from scratch."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from corvusai.corvuscode import ask_project, context_instruction
from corvusai.evaluation.restricted import check_expression
from corvusai.inference.brain import BrainSession
from corvusai.models.modern import ModernConfig, ModernCorvusTransformer
from corvusai.tokenization.bpe import ByteBPE
from corvusai.training.bpe_trainer import train_bpe
from corvusai.training.instruction import (
    check_disjoint,
    encode_example,
    format_prompt,
    read_examples,
    train_instructions,
)
from corvusai.training.manifest import load_manifest

GOAL = "Return only the Python expression returned by the function, using x."
FAMILIES = ("add", "subtract", "multiply", "remainder")
SPLITS = {"train": range(2, 34), "validation": range(34, 42), "test": range(42, 46)}


@dataclass(frozen=True)
class Task:
    identifier: str
    family: str
    source: str
    reference: str
    cases: list[tuple[int, int]]


def _task(family: str, n: int, index: int) -> Task:
    symbol = {"add": "+", "subtract": "-", "multiply": "*", "remainder": "%"}[family]
    reference = f"x {symbol} {n}"
    # Function names carry no constant; the answer must be read from the body.
    source = f"def transform_{index}(x: int) -> int:\n    return {reference}\n"
    cases = []
    for x in (-2 * n, -1, 0, 1, n - 1, n, n + 1, 2 * n + 3):
        match family:
            case "add":
                result = x + n
            case "subtract":
                result = x - n
            case "multiply":
                result = x * n
            case _:
                result = x % n
        cases.append((x, result))
    return Task(f"{family}_{n}", family, source, reference, cases)


def build_tasks() -> dict[str, list[Task]]:
    return {
        split: [_task(family, n, index) for index, (n, family) in enumerate(
            (n, family) for n in numbers for family in FAMILIES)]
        for split, numbers in SPLITS.items()
    }


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def build_dataset(output: Path) -> tuple[Path, Path, dict[str, Path], list[Task]]:
    """Create original synthetic data; held-out test snippets never enter training files."""
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("Output must be a new or empty directory")
    output.mkdir(parents=True, exist_ok=True)
    corpus = output / "corpus"
    corpus.mkdir()
    splits = build_tasks()
    manifest = {"format": "corvus-dataset-manifest-v2", "root": str(corpus.resolve()),
                "train": [], "validation": [], "notes": "Original synthetic AGPL-3.0-only code."}
    instruction_paths = {}
    for split in ("train", "validation"):
        tasks = splits[split]
        for offset in range(0, len(tasks), 32):
            # Real multi-function modules, not repeated padding or concatenation across splits.
            relative = f"{split}_{offset // 32}.py"
            data = "\n\n".join(task.source.rstrip() for task in tasks[offset:offset + 32])
            content = (data + "\n").encode("utf-8")
            (corpus / relative).write_bytes(content)
            manifest[split].append({
                "path": relative, "sha256": hashlib.sha256(content).hexdigest(),
                "bytes": len(content), "license": "AGPL-3.0-only",
            })
        path = output / f"{split}.jsonl"
        rows = [{"id": task.identifier, "instruction": context_instruction(
            GOAL, {"snippet.py": task.source}, None), "response": task.reference}
                for task in tasks]
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        instruction_paths[split] = path
    manifest_path = output / "manifest.json"
    _write_json(manifest_path, manifest)
    _write_json(output / "test_tasks.json", [asdict(task) for task in splits["test"]])
    for task in splits["test"]:
        folder = output / "benchmark" / task.identifier
        folder.mkdir(parents=True)
        (folder / "snippet.py").write_bytes(task.source.encode("utf-8"))
    return corpus, manifest_path, instruction_paths, splits["test"]


def evaluate(checkpoint: Path, tokenizer: Path, output: Path, tasks: list[Task], *,
             seed: int, device: str, max_new_tokens: int) -> dict:
    session = BrainSession(checkpoint, tokenizer_path=tokenizer, device=device)
    rows = []
    for index, task in enumerate(tasks):
        root = output / "benchmark" / task.identifier
        if (root / "snippet.py").read_bytes() != task.source.encode("utf-8"):
            raise ValueError("Benchmark source changed")
        advice = ask_project(session, root, ["snippet.py"], GOAL,
                             max_new_tokens=max_new_tokens, seed=seed + index)
        response = advice["response"]
        # Score the entire answer, not a successful fragment extracted from it.
        score = check_expression(response, task.cases)
        rows.append({"id": task.identifier, "family": task.family, "response": response,
                     "exact_match": response == task.reference, **score})
    per_family = {}
    for family in FAMILIES:
        members = [row for row in rows if row["family"] == family]
        per_family[family] = {"tasks": len(members), "correct": sum(r["correct"] for r in members)}
    return {"checkpoint_sha256": _sha(checkpoint), "tasks": len(rows),
            "correct": sum(row["correct"] for row in rows),
            "exact_matches": sum(row["exact_match"] for row in rows),
            "supported": sum(row["supported"] for row in rows),
            "per_family": per_family, "results": rows}


def run_pilot(output: Path, *, pretrain_steps: int = 100, sft_steps: int = 300,
              context_length: int = 512, seed: int = 42, device: str = "cpu",
              max_new_tokens: int = 32, width: int = 48, batch_size: int = 2) -> dict:
    if min(pretrain_steps, sft_steps, batch_size) < 1:
        raise ValueError("Training steps and batch size must be positive")
    if context_length not in (512, 1024) or not 1 <= max_new_tokens <= 128:
        raise ValueError("Use context 512 or 1024 and 1 to 128 generation tokens")
    config = ModernConfig(vocab_size=256, context_length=context_length, width=width,
                          heads=4, kv_heads=2, layers=2)
    corpus, manifest, paths, test = build_dataset(output)
    verified = load_manifest(corpus, manifest)
    tokenizer = ByteBPE()
    tokenizer_path = output / "tokenizer.json"
    tokenizer.save(tokenizer_path)
    for _, data in verified.train + verified.validation:
        if len(tokenizer.encode_bytes(data)) <= context_length:
            raise ValueError("Pretraining document is too short for the context")
    train, validation = (read_examples(paths[key]) for key in ("train", "validation"))
    check_disjoint(train, validation)
    for example in train + validation:
        encode_example(example, tokenizer, context_length)
    for task in test:
        prompt = format_prompt(context_instruction(GOAL, {"snippet.py": task.source}, None))
        if len(tokenizer.encode(prompt)) + max_new_tokens > context_length:
            raise ValueError("Benchmark exceeds the context budget")

    torch.manual_seed(seed)
    initial = ModernCorvusTransformer(config)
    parameters = sum(p.numel() for p in initial.parameters())
    baseline = output / "random.pt"
    torch.save({"format": "corvus-modern-bpe-checkpoint-v1", "config": vars(config),
                "model": initial.state_dict(), "tokenizer_sha256": _sha(tokenizer_path)}, baseline)
    del initial
    pretrain = output / "pretrain"
    # Evaluate at the final step even for short smoke runs.
    train_bpe(corpus, tokenizer_path, pretrain, manifest=manifest, architecture="modern",
              steps=pretrain_steps, context_length=context_length, width=width, heads=4,
              kv_heads=2, layers=2, batch_size=batch_size, seed=seed, device=device,
              eval_every=pretrain_steps, checkpoint_every=pretrain_steps)
    pretrained = pretrain / "best.pt"
    sft = output / "sft"
    training = train_instructions(paths["train"], paths["validation"], tokenizer_path, sft,
                                  steps=sft_steps, seed=seed, batch_size=batch_size, device=device,
                                  init_checkpoint=pretrained, eval_every=min(25, sft_steps))
    phases = {}
    for name, checkpoint in (("random", baseline), ("pretrained", pretrained),
                             ("instruction", sft / "best.pt")):
        phases[name] = evaluate(checkpoint, tokenizer_path, output, test, seed=seed,
                                device=device, max_new_tokens=max_new_tokens)
    pretraining_metrics = [json.loads(line) for line in
                           (pretrain / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    report = {
        "format": "corvus-contextual-model-pilot-v1", "config": vars(config),
        "parameters": parameters, "seed": seed, "device": device,
        "torch_version": str(torch.__version__), "pretrain_steps": pretrain_steps,
        "sft_steps": sft_steps, "batch_size": batch_size, "max_new_tokens": max_new_tokens,
        "pretrain_documents": {"train": len(verified.train), "validation": len(verified.validation)},
        "instruction_examples": {"train": len(train), "validation": len(validation), "test": len(test)},
        "manifest_sha256": verified.sha256, "tokenizer_sha256": _sha(tokenizer_path),
        "train_sha256": _sha(paths["train"]), "validation_sha256": _sha(paths["validation"]),
        "benchmark_sha256": _sha(output / "test_tasks.json"),
        "pretraining_final_validation_loss": pretraining_metrics[-1]["validation_loss"],
        "sft_training": training, **phases,
        "notes": "Synthetic shared templates, held-out constants; full-answer restricted integer "
                 "expression tests only. Not general coding competence.",
    }
    _write_json(output / "report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pretrain-steps", type=int, default=100)
    parser.add_argument("--sft-steps", type=int, default=300)
    parser.add_argument("--context-length", type=int, choices=[512, 1024], default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--width", type=int, default=48)
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(1)
    report = run_pilot(args.output, pretrain_steps=args.pretrain_steps, sft_steps=args.sft_steps,
                       context_length=args.context_length, seed=args.seed, device=args.device,
                       max_new_tokens=args.max_new_tokens, width=args.width, batch_size=args.batch_size)
    print(json.dumps({key: {metric: report[key][metric] for metric in
                           ("correct", "exact_matches", "tasks")}
                      for key in ("random", "pretrained", "instruction")}))


if __name__ == "__main__":
    main()
