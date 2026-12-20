"""Strict, typed runtime configuration loaded from TOML."""

import tomllib
from dataclasses import dataclass
from pathlib import Path

from corvusai.core.errors import ConfigurationError


@dataclass(frozen=True, slots=True)
class RuntimeConfig:
    """Runtime settings; the seed is recorded, not applied as a global side effect."""

    device: str = "cpu"
    precision: str = "float32"
    seed: int = 42

    def __post_init__(self) -> None:
        if not isinstance(self.device, str) or self.device not in (
            "cpu",
            "auto",
            "cuda",
            "mps",
            "xpu",
        ):
            raise ConfigurationError("device must be cpu, auto, cuda, mps or xpu")
        if not isinstance(self.precision, str) or self.precision not in (
            "auto",
            "float32",
            "float16",
            "bfloat16",
        ):
            raise ConfigurationError("precision must be auto, float32, float16 or bfloat16")
        if type(self.seed) is not int or not 0 <= self.seed <= 2**64 - 1:
            raise ConfigurationError("seed must be an unsigned 64-bit integer")


def load_runtime_config(path: str | Path) -> RuntimeConfig:
    """Read exactly one runtime table and reject unknown keys."""
    try:
        with Path(path).open("rb") as file:
            document = tomllib.load(file)
    except (OSError, ValueError) as exc:
        raise ConfigurationError(f"Cannot read runtime configuration: {exc}") from exc

    if set(document) != {"runtime"} or not isinstance(document["runtime"], dict):
        raise ConfigurationError("Expected exactly one [runtime] table")
    values = document["runtime"]
    unknown = set(values) - {"device", "precision", "seed"}
    if unknown:
        raise ConfigurationError(f"Unknown runtime settings: {', '.join(sorted(unknown))}")
    return RuntimeConfig(**values)
