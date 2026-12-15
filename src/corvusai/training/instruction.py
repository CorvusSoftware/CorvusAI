"""Response-only supervised training for local CorvusBrain checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.nn import functional as F

from corvusai.inference.brain import BrainSession
from corvusai.models.modern import ModernConfig, ModernCorvusTransformer
from corvusai.tokenization.bpe import ByteBPE

USER = "### Instruction:\n"
ASSISTANT = "\n### Response:\n"
END = "\n### End\n"
IGNORE = -100
FORMAT = "corvus-modern-bpe-checkpoint-v1"
MARKERS = ("### Instruction:", "### Response:", "### End")


@dataclass(frozen=True)
class Example:
    identifier: str
    instruction: str
    response: str


def format_prompt(instruction: str) -> str:
    if not instruction.strip() or any(marker in instruction for marker in MARKERS):
        raise ValueError("Invalid instruction or reserved marker")
    return USER + instruction + ASSISTANT


def read_examples(path: Path) -> list[Example]:
    examples = []
    identifiers = set()
    prompts = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise TypeError("Instruction records must be objects")
        identifier, instruction, response = (row.get(k) for k in ("id", "instruction", "response"))
        if any(not isinstance(value, str) or not value.strip()
               for value in (identifier, instruction, response)):
            raise ValueError("Instruction records require nonempty id, instruction and response")
        format_prompt(instruction)
        if any(marker in response for marker in MARKERS):
            raise ValueError("Response contains a reserved marker")
        normalized = " ".join(instruction.split()).casefold()
        if identifier in identifiers or normalized in prompts:
            raise ValueError("Duplicate instruction or id")
        identifiers.add(identifier)
        prompts.add(normalized)
        examples.append(Example(identifier, instruction, response))
    if not examples:
        raise ValueError("Instruction dataset is empty")
    return examples


def check_disjoint(first: list[Example], second: list[Example]) -> None:
    if ({e.identifier for e in first} & {e.identifier for e in second}
            or {" ".join(e.instruction.split()).casefold() for e in first}
            & {" ".join(e.instruction.split()).casefold() for e in second}):
        raise ValueError("Instruction splits overlap")


def encode_example(example: Example, tokenizer: ByteBPE,
                   context_length: int) -> tuple[list[int], list[int]]:
    # Tokenize the boundary separately so that no merge straddles the loss mask.
    prefix = tokenizer.encode(format_prompt(example.instruction))
    answer = tokenizer.encode(example.response + END)
    tokens = prefix + answer
    if len(tokens) - 1 > context_length:
        raise ValueError(f"Example exceeds context length: {example.identifier}")
    return tokens[:-1], [IGNORE] * (len(prefix) - 1) + answer


def collate(examples: list[tuple[list[int], list[int]]],
            device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    length = max(len(inputs) for inputs, _ in examples)
    inputs = [x + [0] * (length - len(x)) for x, _ in examples]
    labels = [y + [IGNORE] * (length - len(y)) for _, y in examples]
    return (torch.tensor(inputs, dtype=torch.long, device=device),
            torch.tensor(labels, dtype=torch.long, device=device))


def response_loss(model: ModernCorvusTransformer, inputs: torch.Tensor,
                  labels: torch.Tensor) -> torch.Tensor:
    logits = model(inputs)
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1),
                           ignore_index=IGNORE)


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _save(state: dict, path: Path) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def train_instructions(
    train_path: Path, validation_path: Path, tokenizer_path: Path, output: Path, *,
    steps: int = 100, seed: int = 42, batch_size: int = 4,
    learning_rate: float = 3e-4, context_length: int = 128,
    width: int = 48, heads: int = 4, kv_heads: int = 2, layers: int = 2,
    device: str = "cpu", init_checkpoint: Path | None = None,
    eval_every: int = 10,
) -> dict:
    """Start a new SFT run from random or trusted modern weights (not a resume)."""
    if min(steps, batch_size, eval_every) < 1:
        raise ValueError("Steps, batch size and evaluation cadence must be positive")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Learning rate must be finite and positive")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("Output must be a new or empty directory")
    train, validation = read_examples(train_path), read_examples(validation_path)
    check_disjoint(train, validation)
    tokenizer = ByteBPE.load(tokenizer_path)
    tokenizer_sha = _sha(tokenizer_path)
    target = torch.device(device)
    if target.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    torch.manual_seed(seed)
    source_sha = None
    if init_checkpoint is not None:
        source_sha = _sha(init_checkpoint)
        source = torch.load(init_checkpoint, map_location="cpu", weights_only=True)
        if source.get("format") != FORMAT or source.get("tokenizer_sha256") != tokenizer_sha:
            raise ValueError("Initial checkpoint format or tokenizer mismatch")
        config = ModernConfig(**source["config"])
        if config.vocab_size != tokenizer.vocab_size:
            raise ValueError("Initial checkpoint vocabulary mismatch")
        model = ModernCorvusTransformer(config)
        model.load_state_dict(source["model"])
        del source
    else:
        config = ModernConfig(vocab_size=tokenizer.vocab_size, context_length=context_length,
                              width=width, heads=heads, kv_heads=kv_heads, layers=layers)
        model = ModernCorvusTransformer(config)
    encoded_train = [encode_example(e, tokenizer, config.context_length) for e in train]
    encoded_validation = [encode_example(e, tokenizer, config.context_length) for e in validation]
    model.to(target)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    random = torch.Generator().manual_seed(seed)
    output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "format": FORMAT, "training_mode": "instruction-sft-v1", "config": vars(config),
        "tokenizer_sha256": tokenizer_sha, "train_sha256": _sha(train_path),
        "validation_sha256": _sha(validation_path), "init_checkpoint_sha256": source_sha,
        "seed": seed, "learning_rate": learning_rate, "batch_size": batch_size,
    }
    # Keep an inference-compatible initial checkpoint for evaluation.
    _save({**metadata, "step": 0, "model": model.state_dict()}, output / "baseline.pt")
    best_loss = float("inf")
    history = []
    for step in range(1, steps + 1):
        model.train()
        indices = torch.randint(len(encoded_train), (batch_size,), generator=random).tolist()
        inputs, labels = collate([encoded_train[i] for i in indices], target)
        optimizer.zero_grad(set_to_none=True)
        loss = response_loss(model, inputs, labels)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite instruction loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        row = {"step": step, "train_loss": float(loss.detach())}
        if step % eval_every == 0 or step == steps:
            model.eval()
            total = 0.0
            count = 0
            with torch.inference_mode():
                for index in range(0, len(encoded_validation), batch_size):
                    x, y = collate(encoded_validation[index:index + batch_size], target)
                    n = int((y != IGNORE).sum())
                    total += float(response_loss(model, x, y)) * n
                    count += n
            validation_loss = total / count
            if not math.isfinite(validation_loss):
                raise FloatingPointError("Nonfinite instruction validation loss")
            row["validation_loss"] = validation_loss
            if validation_loss < best_loss:
                best_loss = validation_loss
                _save({**metadata, "step": step, "model": model.state_dict()},
                      output / "best.pt")
        history.append(row)
        with (output / "metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")
    _save({**metadata, "step": steps, "model": model.state_dict()}, output / "latest.pt")
    report = {"format": "corvus-instruction-training-v1", "steps": steps,
              "train_examples": len(train), "validation_examples": len(validation),
              "best_validation_loss": best_loss, "last_train_loss": history[-1]["train_loss"],
              "parameters": sum(p.numel() for p in model.parameters())}
    (output / "training_report.json").write_text(json.dumps(report, indent=2) + "\n",
                                                 encoding="utf-8")
    return report


def answer(session: BrainSession, instruction: str, *, seed: int = 42,
           max_new_tokens: int = 80, temperature: float = 0.1) -> str:
    prompt = format_prompt(instruction)
    full = session.complete(prompt, seed=seed, max_new_tokens=max_new_tokens,
                            temperature=temperature)
    if not full.startswith(prompt):
        raise ValueError("Generated output does not preserve instruction prompt")
    return full[len(prompt):].partition(END)[0].strip()


def evaluate_instructions(checkpoint: Path, tokenizer_path: Path, test_path: Path,
                          *, seed: int = 42, max_new_tokens: int = 80,
                          device: str = "cpu") -> dict:
    examples = read_examples(test_path)
    session = BrainSession(checkpoint, tokenizer_path=tokenizer_path, device=device)
    results = []
    for index, example in enumerate(examples):
        response = answer(session, example.instruction, seed=seed + index,
                          max_new_tokens=max_new_tokens)
        results.append({"id": example.identifier, "response": response,
                        "exact_match": response == example.response.strip()})
    return {"format": "corvus-instruction-evaluation-v1", "examples": len(results),
            "exact_matches": sum(row["exact_match"] for row in results),
            "checkpoint_sha256": _sha(checkpoint), "test_sha256": _sha(test_path),
            "tokenizer_sha256": _sha(tokenizer_path), "seed": seed,
            "max_new_tokens": max_new_tokens, "results": results}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    for name in ("train", "validation", "tokenizer", "output"):
        train.add_argument(f"--{name}", type=Path, required=True)
    train.add_argument("--init-checkpoint", type=Path)
    train.add_argument("--steps", type=int, default=100)
    train.add_argument("--context-length", type=int, default=128)
    train.add_argument("--batch-size", type=int, default=4)
    train.add_argument("--learning-rate", type=float, default=3e-4)
    train.add_argument("--eval-every", type=int, default=10)
    for name in ("evaluate", "answer"):
        command = commands.add_parser(name)
        command.add_argument("--checkpoint", type=Path, required=True)
        command.add_argument("--tokenizer", type=Path, required=True)
        command.add_argument("--max-new-tokens", type=int, default=80)
        if name == "evaluate":
            command.add_argument("--test", type=Path, required=True)
        else:
            command.add_argument("--instruction", required=True)
    for command in commands.choices.values():
        command.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
        command.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.device == "cpu":
        torch.set_num_threads(1)
    if args.command == "train":
        result = train_instructions(
            args.train, args.validation, args.tokenizer, args.output, steps=args.steps,
            seed=args.seed, batch_size=args.batch_size, learning_rate=args.learning_rate,
            context_length=args.context_length, device=args.device,
            init_checkpoint=args.init_checkpoint, eval_every=args.eval_every,
        )
        print(json.dumps(result, indent=2))
    elif args.command == "evaluate":
        print(json.dumps(evaluate_instructions(
            args.checkpoint, args.tokenizer, args.test, seed=args.seed,
            max_new_tokens=args.max_new_tokens, device=args.device,
        ), indent=2))
    else:
        session = BrainSession(args.checkpoint, tokenizer_path=args.tokenizer, device=args.device)
        print(answer(session, args.instruction, seed=args.seed, max_new_tokens=args.max_new_tokens))


if __name__ == "__main__":
    main()
