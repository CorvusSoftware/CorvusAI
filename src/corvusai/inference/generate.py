"""One-shot generation from a trusted local checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from corvusai.inference.brain import BrainSession


def generate(
    checkpoint: Path,
    prompt: str,
    *,
    max_new_tokens: int = 80,
    temperature: float = 0.8,
    seed: int = 42,
    device: str | None = None,
    tokenizer_path: Path | None = None,
) -> str:
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be nonnegative")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    target = device or ("cuda" if torch.cuda.is_available() else "cpu")
    session = BrainSession(checkpoint, tokenizer_path=tokenizer_path, device=target)
    return session.complete(
        prompt, max_new_tokens=max_new_tokens, temperature=temperature, seed=seed,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate text from a CorvusAI checkpoint")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/tiny/latest.pt"))
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["cpu", "cuda"])
    args = parser.parse_args(argv)
    print(generate(args.checkpoint, args.prompt, max_new_tokens=args.max_new_tokens,
                   temperature=args.temperature, seed=args.seed, device=args.device,
                   tokenizer_path=args.tokenizer))


if __name__ == "__main__":
    main()
