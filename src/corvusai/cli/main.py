"""Command line entry point."""

import argparse
import sys
from collections.abc import Sequence

from corvusai.core.configuration import load_runtime_config
from corvusai.core.errors import CorvusAIError
from corvusai.runtime.device import device_backend, resolve_device
from corvusai.runtime.diagnostics import diagnose_runtime
from corvusai.runtime.precision import resolve_precision


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="corvusai", description="CorvusAI runtime tools")
    subcommands = parser.add_subparsers(dest="command", required=True)
    subcommands.add_parser("doctor", help="Inspect the environment and test CPU calculation")
    validate = subcommands.add_parser("validate", help="Validate a runtime TOML configuration")
    validate.add_argument("path")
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
        else:
            config = load_runtime_config(args.path)
            device = resolve_device(config.device)
            dtype = resolve_precision(config.precision, device)
            print(f"Device: {device} ({device_backend(device)})")
            print(f"Precision: {str(dtype).removeprefix('torch.')}")
            print(f"Seed: {config.seed}")
            print("Runtime configuration: valid")
    except (CorvusAIError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
