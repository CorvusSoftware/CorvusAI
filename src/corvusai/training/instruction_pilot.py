"""Original synthetic single-turn instruction benchmark and SFT pilot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from corvusai.tokenization.bpe import ByteBPE
from corvusai.training.instruction import (
    check_disjoint,
    evaluate_instructions,
    read_examples,
    train_instructions,
)


def build_dataset(output: Path) -> dict[str, Path]:
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("Output must be a new or empty directory")
    output.mkdir(parents=True, exist_ok=True)
    paths = {}
    for split, numbers in (("train", range(2, 18)), ("validation", range(18, 22)),
                           ("test", range(22, 26))):
        rows = []
        for n in numbers:
            tasks = (
                ("code_add", f"Write a Python expression adding {n} to x.", f"x + {n}"),
                ("code_multiply", f"Write a Python expression multiplying x by {n}.", f"x * {n}"),
                ("answer_double", f"What is twice {n}? Answer with the number.", str(2 * n)),
                ("answer_next", f"What integer follows {n}? Answer with the number.", str(n + 1)),
            )
            for family, instruction, response in tasks:
                rows.append({"id": f"{family}_{n}", "instruction": instruction, "response": response})
        path = output / f"{split}.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        paths[split] = path
    return paths


def run_pilot(output: Path, *, steps: int = 300, seed: int = 42,
              max_new_tokens: int = 32, device: str = "cpu") -> dict:
    if steps < 1 or max_new_tokens < 1:
        raise ValueError("Steps and generation length must be positive")
    paths = build_dataset(output)
    train, validation, test = (read_examples(paths[key]) for key in ("train", "validation", "test"))
    check_disjoint(train, test)
    check_disjoint(validation, test)
    tokenizer = output / "tokenizer.json"
    # Byte vocabulary, no external tokenizer or learned merges.
    ByteBPE().save(tokenizer)
    model = output / "model"
    training = train_instructions(paths["train"], paths["validation"], tokenizer, model,
                                  steps=steps, seed=seed, device=device, eval_every=min(25, steps))
    evaluations = {}
    for phase, name in (("baseline", "baseline.pt"), ("trained", "best.pt")):
        evaluations[phase] = evaluate_instructions(
            model / name, tokenizer, paths["test"], seed=seed,
            max_new_tokens=max_new_tokens, device=device,
        )
    report = {"format": "corvus-instruction-pilot-v1", "training": training,
              "seed": seed, "device": device, "torch_version": str(torch.__version__),
              **evaluations,
              "notes": "Synthetic shared templates, disjoint constants; exact match only."}
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(1)
    report = run_pilot(args.output, steps=args.steps, seed=args.seed,
                       device=args.device, max_new_tokens=args.max_new_tokens)
    print(json.dumps({key: report[key]["exact_matches"] for key in ("baseline", "trained")}))


if __name__ == "__main__":
    main()
