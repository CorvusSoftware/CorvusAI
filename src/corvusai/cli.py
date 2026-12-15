"""Primary CLI for creating and using locally trained models."""

from __future__ import annotations

import argparse
import sys
from importlib import import_module

COMMANDS = {
    "project": ("corvusai.project", "Validate and train a model from a TOML recipe"),
    "prepare": ("corvusai.training.prepare", "Prepare a reviewed Python corpus manifest"),
    "tokenizer": ("corvusai.tokenization.bpe", "Learn a byte BPE tokenizer"),
    "train": ("corvusai.training.bpe_trainer", "Train or resume a BPE model"),
    "train-byte": ("corvusai.training.trainer", "Train or resume a raw byte model"),
    "instruction": ("corvusai.training.instruction", "Train, evaluate or answer instructions"),
    "generate": ("corvusai.inference.generate", "Generate text from a local checkpoint"),
    "shell": ("corvusai.inference.brain", "Keep a local model loaded for multiple prompts"),
}


def main(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        prog="corvusai", description=__doc__,
        epilog="\n".join(f"{name}: {description}" for name, (_, description) in COMMANDS.items()),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("command", choices=COMMANDS, help="Core model operation")
    if not args:
        parser.print_help()
        return
    command = parser.parse_args(args[:1]).command
    module = import_module(COMMANDS[command][0])
    module.main(args[1:])


if __name__ == "__main__":
    main()

