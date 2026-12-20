"""Command line entry point."""

import argparse
import sys
from collections.abc import Sequence

from corvusai.cli.data_commands import prepare_data_command, train_tokenizer_command
from corvusai.cli.inference_commands import generate_command
from corvusai.cli.model_commands import model_info_command
from corvusai.cli.training_commands import evaluate_command, resume_command, train_command
from corvusai.core.configuration import load_runtime_config
from corvusai.core.errors import CorvusAIError
from corvusai.runtime.device import device_backend, resolve_device
from corvusai.runtime.diagnostics import diagnose_runtime
from corvusai.runtime.precision import resolve_precision


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="corvusai", description="CorvusAI framework tools")
    subcommands = parser.add_subparsers(dest="command", required=True)
    subcommands.add_parser("doctor", help="Inspect the environment and test CPU calculation")
    validate = subcommands.add_parser("validate", help="Validate a runtime TOML configuration")
    validate.add_argument("path")
    prepare = subcommands.add_parser("prepare-data", help="Prepare local corpus splits")
    prepare.add_argument("config")
    prepare.add_argument("--output", required=True)
    train = subcommands.add_parser(
        "train-tokenizer", help="Train a tokenizer on the training split"
    )
    train.add_argument("config")
    train.add_argument("--corpus", required=True)
    train.add_argument("--output", required=True)
    info = subcommands.add_parser("model-info", help="Inspect and test a fresh CPU model")
    info.add_argument("config")
    info.add_argument(
        "--tokenizer", help="Verify actual vocabulary size against tokenizer artifact"
    )
    training = subcommands.add_parser("train", help="Train a fresh CPU reference model")
    training.add_argument("config")
    training.add_argument("--model", required=True)
    training.add_argument("--corpus", required=True)
    training.add_argument("--tokenizer", required=True)
    training.add_argument("--output", required=True)
    training.add_argument("--until-step", type=int)
    resume = subcommands.add_parser("resume", help="Resume a verified checkpoint")
    resume.add_argument("checkpoint")
    resume.add_argument("--corpus", required=True)
    resume.add_argument("--tokenizer", required=True)
    resume.add_argument("--output", required=True)
    resume.add_argument("--until-step", type=int)
    evaluate = subcommands.add_parser("evaluate", help="Evaluate a verified checkpoint")
    evaluate.add_argument("checkpoint")
    evaluate.add_argument("--corpus", required=True)
    evaluate.add_argument("--tokenizer", required=True)
    generate = subcommands.add_parser("generate", help="Generate text from a local model")
    generate.add_argument("config")
    generate.add_argument("--checkpoint", required=True)
    generate.add_argument("--tokenizer", required=True)
    generate.add_argument("--prompt", required=True)
    generate.add_argument("--stream", action="store_true")
    args = parser.parse_args(argv)

    try:
        if args.command == "doctor":
            report = diagnose_runtime()
            print(f"Python: {report.python_version}")
            print(f"Platform: {report.platform} ({report.architecture})")
            print(f"PyTorch: {report.torch_version}")
            print(f"Available devices: {', '.join(report.available_devices)}")
            print(f"Reference device: {report.selected_device} ({report.backend})")
            print(f"Reference precision: {report.precision}")
            print("CPU tensor probe: PASS")
        elif args.command == "validate":
            config = load_runtime_config(args.path)
            device = resolve_device(config.device)
            dtype = resolve_precision(config.precision, device)
            print(f"Device: {device} ({device_backend(device)})")
            print(f"Precision: {str(dtype).removeprefix('torch.')}")
            print(f"Seed: {config.seed}")
            print("Runtime configuration: valid")
        elif args.command == "prepare-data":
            prepare_data_command(args.config, args.output)
        elif args.command == "train-tokenizer":
            train_tokenizer_command(args.config, args.corpus, args.output)
        elif args.command == "model-info":
            model_info_command(args.config, args.tokenizer)
        elif args.command == "train":
            train_command(
                args.config,
                args.model,
                args.corpus,
                args.tokenizer,
                args.output,
                until_step=args.until_step,
            )
        elif args.command == "resume":
            resume_command(
                args.checkpoint,
                args.corpus,
                args.tokenizer,
                args.output,
                until_step=args.until_step,
            )
        elif args.command == "evaluate":
            evaluate_command(args.checkpoint, args.corpus, args.tokenizer)
        else:
            generate_command(
                args.config, args.checkpoint, args.tokenizer, args.prompt, stream=args.stream
            )
    except (CorvusAIError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
