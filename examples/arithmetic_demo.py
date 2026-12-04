"""Train a small from-scratch CorvusBrain model to complete arithmetic functions."""

import argparse
import ast
import json
import random
import time
from pathlib import Path

import torch

from corvusai.inference.brain import BrainSession
from corvusai.tokenization.bpe import ByteBPE
from corvusai.training.bpe_trainer import train_bpe

OPERATIONS = (
    ("+", ast.Add, ("add the two arguments", "compute the sum", "add b to a")),
    ("-", ast.Sub, ("subtract the second argument", "compute a minus b", "subtract b from a")),
    ("*", ast.Mult, ("multiply the two arguments", "compute the product", "multiply a by b")),
)


def tasks():
    numbers = list(range(100, 1000))
    random.Random(42).shuffle(numbers)
    groups = []
    offset = 0
    for per_operator in (24, 6, 8):
        group = []
        for symbol, node_type, phrases in OPERATIONS:
            for i in range(per_operator):
                index = numbers[offset]
                offset += 1
                prompt = (
                    f"def example_{index}(a, b):\n"
                    f"    \"\"\"{phrases[i % len(phrases)].capitalize()}.\"\"\"\n"
                    "    return a "
                )
                group.append((prompt, symbol, node_type))
        groups.append(group)
    return groups


def chat_prompt(prompt):
    """Match FoxLLM's single-turn ChatML fallback with no system message."""
    return f"<|im_start|>user\n{prompt.rstrip()}<|im_end|>\n<|im_start|>assistant\n"


def matches_operation(source, expected):
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return False

    match tree.body:
        case [
            ast.FunctionDef(body=[
                ast.Expr(value=ast.Constant(value=str())),
                ast.Return(value=ast.BinOp(
                    left=ast.Name(id="a"), op=op, right=ast.Name(id="b"),
                )),
            ])
        ]:
            return isinstance(op, expected)
        case _:
            return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("checkpoints/arithmetic-demo"))
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--byte-tokenizer", action="store_true",
                        help="Use 256 raw byte tokens without BPE merges for GGUF export")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("--output must be a new or empty directory")

    torch.set_num_threads(1)
    started = time.perf_counter()
    train, validation, test = tasks()
    args.output.mkdir(parents=True, exist_ok=True)
    split_paths = {}
    train_sources = None
    for name, split in (("train", train), ("validation", validation)):
        folder = args.output / name
        folder.mkdir()
        sources = []
        for i, (prompt, symbol, _) in enumerate(split):
            raw = f"{prompt}{symbol} b\n"
            if args.byte_tokenizer:
                chat = f"{chat_prompt(prompt)}{symbol} b\n"
                raw = (raw + chat) * 2
            source = raw.encode()
            (folder / f"task_{i:03}.py").write_bytes(source)
            sources.append(source)
        if name == "train":
            train_sources = sources
        split_paths[name] = folder

    tokenizer = args.output / "tokenizer.json"
    assert train_sources is not None
    ByteBPE.train(train_sources, merges=0 if args.byte_tokenizer else 8).save(tokenizer)
    checkpoints = args.output / "model"
    train_bpe(
        split_paths["train"], tokenizer, checkpoints, steps=args.steps,
        validation_corpus=split_paths["validation"], eval_every=min(25, args.steps),
        context_length=160 if args.byte_tokenizer else 43, batch_size=12, architecture="modern", width=64,
        heads=4, kv_heads=2, layers=2, seed=42, device="cpu",
    )

    brain = BrainSession(checkpoints / "best.pt", tokenizer_path=tokenizer)
    results = []
    for i, (prompt, symbol, op) in enumerate(test):
        completion = brain.complete(prompt, max_new_tokens=12, temperature=0.1, seed=42 + i)
        suffix = completion[len(prompt):].partition("\n")[0]
        results.append({
            "prompt": prompt,
            "completion": suffix,
            "expected_operator": symbol,
            "correct": completion.startswith(prompt) and matches_operation(prompt + suffix, op),
        })
    chat_correct = None
    if args.byte_tokenizer:
        chat_correct = 0
        for i, (prompt, _, op) in enumerate(test):
            wrapped = chat_prompt(prompt)
            completion = brain.complete(wrapped, max_new_tokens=12, temperature=0.1, seed=42 + i)
            suffix = completion[len(wrapped):].partition("\n")[0]
            chat_correct += completion.startswith(wrapped) and matches_operation(prompt + suffix, op)
    report = {
        "train_tasks": len(train), "validation_tasks": len(validation), "test_tasks": len(test),
        "correct": sum(result["correct"] for result in results),
        "per_operator": {
            op: sum(r["correct"] for r in results if r["expected_operator"] == op)
            for op, _, _ in OPERATIONS
        },
        "parameters": sum(parameter.numel() for parameter in brain.model.parameters()),
        "steps": args.steps, "seed": 42, "torch": torch.__version__,
        "wall_seconds": round(time.perf_counter() - started, 2),
        "results": results,
    }
    if chat_correct is not None:
        report["single_turn_chat_correct"] = chat_correct
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "results"}))


if __name__ == "__main__":
    main()
