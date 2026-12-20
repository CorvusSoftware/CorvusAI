"""Strict generation configuration for the CPU FP32 reference engine."""

import math
import tomllib
from dataclasses import dataclass
from pathlib import Path

from corvusai.core.errors import ConfigurationError


@dataclass(frozen=True, slots=True)
class InferenceConfig:
    device: str = "cpu"
    precision: str = "float32"
    use_kv_cache: bool = True
    strategy: str = "greedy"
    temperature: float = 0.8
    top_k: int = 40
    top_p: float = 0.95
    max_new_tokens: int = 128
    seed: int = 42
    max_output_bytes: int = 16 * 1024 * 1024

    def __post_init__(self) -> None:
        if self.device != "cpu" or self.precision != "float32":
            raise ConfigurationError("Inference supports CPU float32 only")
        if type(self.use_kv_cache) is not bool:
            raise ConfigurationError("use_kv_cache must be boolean")
        if self.strategy not in ("greedy", "sample"):
            raise ConfigurationError("strategy must be greedy or sample")
        for name in ("temperature", "top_p"):
            value = getattr(self, name)
            try:
                valid = type(value) in (float, int) and math.isfinite(value) and value > 0
            except OverflowError:
                valid = False
            if not valid:
                raise ConfigurationError(f"{name} must be finite and positive")
        if not 1e-6 <= self.temperature <= 1e6:
            raise ConfigurationError("temperature must be between 1e-6 and 1e6")
        if not 0 < self.top_p <= 1:
            raise ConfigurationError("top_p must be in (0, 1]")
        for name, minimum in (("top_k", 0), ("max_new_tokens", 1), ("max_output_bytes", 0)):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ConfigurationError(f"{name} must be an integer >= {minimum}")
        if type(self.seed) is not int or not 0 <= self.seed < 2**64:
            raise ConfigurationError("seed must be an unsigned 64-bit integer")


def load_inference_config(path: str | Path) -> InferenceConfig:
    try:
        with Path(path).open("rb") as file:
            document = tomllib.load(file)
    except (OSError, ValueError) as exc:
        raise ConfigurationError(f"Cannot read inference configuration: {exc}") from exc
    tables = {
        "inference": {"device", "precision", "use_kv_cache"},
        "generation": {
            "strategy",
            "temperature",
            "top_k",
            "top_p",
            "max_new_tokens",
            "seed",
            "max_output_bytes",
        },
    }
    if set(document) != set(tables):
        raise ConfigurationError("Expected inference and generation tables")
    for name, allowed in tables.items():
        if not isinstance(document[name], dict) or set(document[name]) - allowed:
            raise ConfigurationError(f"Invalid or unknown settings in [{name}]")
    return InferenceConfig(**document["inference"], **document["generation"])
