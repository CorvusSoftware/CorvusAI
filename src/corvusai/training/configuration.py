"""Strict configuration for the CPU reference training loop."""

import math
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from corvusai.core.errors import ConfigurationError


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    seed: int = 42
    device: str = "cpu"
    precision: str = "float32"
    sequence_length: int = 128
    batch_size: int = 2
    gradient_accumulation_steps: int = 4
    max_steps: int = 1000
    max_gradient_norm: float = 1.0
    learning_rate: float = 0.0003
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    epsilon: float = 1e-8
    warmup_steps: int = 100
    min_learning_rate: float = 0.00003
    evaluation_interval: int = 100
    evaluation_batch_size: int = 2
    checkpoint_interval: int = 100
    log_interval: int = 10

    def __post_init__(self) -> None:
        if self.device != "cpu" or self.precision != "float32":
            raise ConfigurationError("Training supports CPU float32 only")
        if type(self.seed) is not int or not 0 <= self.seed < 2**64:
            raise ConfigurationError("seed must be an unsigned 64-bit integer")
        for name in (
            "sequence_length",
            "batch_size",
            "gradient_accumulation_steps",
            "max_steps",
            "evaluation_interval",
            "evaluation_batch_size",
            "checkpoint_interval",
            "log_interval",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ConfigurationError(f"{name} must be a positive integer")
        if type(self.warmup_steps) is not int or not 0 <= self.warmup_steps < self.max_steps:
            raise ConfigurationError("warmup_steps must be in [0, max_steps)")
        for name in (
            "max_gradient_norm",
            "learning_rate",
            "weight_decay",
            "beta1",
            "beta2",
            "epsilon",
            "min_learning_rate",
        ):
            value = getattr(self, name)
            try:
                valid = type(value) in (float, int) and math.isfinite(value) and 0 <= value <= 1e38
            except OverflowError:
                valid = False
            if not valid:
                raise ConfigurationError(f"{name} must be a finite nonnegative FP32 number")
        if not all(
            1.175494351e-38 <= value
            for value in (
                self.max_gradient_norm,
                self.learning_rate,
                self.epsilon,
            )
        ):
            raise ConfigurationError("Gradient bound, learning rate and epsilon must be positive")
        if not 0 <= self.beta1 < 1 or not 0 <= self.beta2 < 1:
            raise ConfigurationError("AdamW betas must be in [0, 1)")
        if not 0 <= self.min_learning_rate <= self.learning_rate:
            raise ConfigurationError("min_learning_rate must not exceed learning_rate")
        if self.learning_rate * self.weight_decay > 1:
            raise ConfigurationError("learning_rate * weight_decay must not exceed 1")


_TABLES = {
    "training": {
        key: key
        for key in (
            "seed",
            "device",
            "precision",
            "sequence_length",
            "batch_size",
            "gradient_accumulation_steps",
            "max_steps",
            "max_gradient_norm",
        )
    },
    "optimizer": {
        key: key
        for key in (
            "learning_rate",
            "weight_decay",
            "beta1",
            "beta2",
            "epsilon",
        )
    },
    "scheduler": {"warmup_steps": "warmup_steps", "min_learning_rate": "min_learning_rate"},
    "evaluation": {"interval_steps": "evaluation_interval", "batch_size": "evaluation_batch_size"},
    "checkpoint": {"interval_steps": "checkpoint_interval"},
    "logging": {"interval_steps": "log_interval"},
}


def load_training_config(path: str | Path) -> TrainingConfig:
    try:
        with Path(path).open("rb") as file:
            document = tomllib.load(file)
    except (OSError, ValueError) as exc:
        raise ConfigurationError(f"Cannot read training configuration: {exc}") from exc
    if set(document) != set(_TABLES):
        raise ConfigurationError(
            "Expected training, optimizer, scheduler, evaluation, checkpoint and logging tables"
        )
    values: dict[str, Any] = {}
    for table, mapping in _TABLES.items():
        settings = document[table]
        if not isinstance(settings, dict) or set(settings) - set(mapping):
            raise ConfigurationError(f"Invalid or unknown settings in [{table}]")
        values.update({mapping[key]: value for key, value in settings.items()})
    return TrainingConfig(**values)
