"""Strict, typed configuration for the causal Transformer."""

import math
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path

from corvusai.core.errors import ConfigurationError


@dataclass(frozen=True, slots=True)
class ModelConfig:
    architecture: str = "causal_transformer"
    vocab_size: int = 32768
    num_layers: int = 4
    hidden_size: int = 256
    num_attention_heads: int = 8
    num_key_value_heads: int = 2
    intermediate_size: int = 768
    max_sequence_length: int = 512
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-5
    attention_dropout: float = 0.0
    initializer_range: float = 0.02
    tie_word_embeddings: bool = True
    seed: int = 42

    def __post_init__(self) -> None:
        if self.architecture != "causal_transformer":
            raise ConfigurationError("Only causal_transformer is supported")
        for name in (
            "vocab_size",
            "num_layers",
            "hidden_size",
            "num_attention_heads",
            "num_key_value_heads",
            "intermediate_size",
            "max_sequence_length",
        ):
            value = getattr(self, name)
            minimum = 260 if name == "vocab_size" else 1
            if type(value) is not int or value < minimum:
                raise ConfigurationError(f"{name} must be an integer >= {minimum}")
        if self.hidden_size % self.num_attention_heads:
            raise ConfigurationError("hidden_size must be divisible by num_attention_heads")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ConfigurationError("num_attention_heads must be divisible by num_key_value_heads")
        if self.head_dim % 2:
            raise ConfigurationError("RoPE requires an even head dimension")
        for name in ("rope_theta", "rms_norm_eps", "initializer_range", "attention_dropout"):
            value = getattr(self, name)
            try:
                finite = type(value) in (float, int) and math.isfinite(value)
            except OverflowError:
                finite = False
            if not finite:
                raise ConfigurationError(f"{name} must be a finite number")
            if name == "attention_dropout":
                if not 0 <= value < 1:
                    raise ConfigurationError("attention_dropout must be in [0, 1)")
            elif not 0 < value <= 3.402823466e38:
                raise ConfigurationError(f"{name} must be positive and within FP32 range")
            elif value < 1.175494351e-38:
                raise ConfigurationError(f"{name} must be at least the minimum normal FP32 value")
        if self.initializer_range > 1.0:
            raise ConfigurationError("initializer_range must be at most 1 for the reference model")
        if self.rope_theta < 1.0:
            raise ConfigurationError("rope_theta must be at least 1 for the reference model")
        if type(self.tie_word_embeddings) is not bool:
            raise ConfigurationError("tie_word_embeddings must be boolean")
        if type(self.seed) is not int or not 0 <= self.seed < 2**64:
            raise ConfigurationError("seed must be an unsigned 64-bit integer")

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    def expected_parameter_count(self) -> int:
        d = self.hidden_size
        attention = 2 * d * d + 2 * d * self.num_key_value_heads * self.head_dim
        feed_forward = 3 * d * self.intermediate_size
        embeddings = self.vocab_size * d * (1 if self.tie_word_embeddings else 2)
        return embeddings + self.num_layers * (attention + feed_forward + 2 * d) + d


def load_model_config(path: str | Path) -> ModelConfig:
    """Load exactly one model table and reject unknown settings."""
    try:
        with Path(path).open("rb") as file:
            document = tomllib.load(file)
    except (OSError, ValueError) as exc:
        raise ConfigurationError(f"Cannot read model configuration: {exc}") from exc
    if set(document) != {"model"} or not isinstance(document["model"], dict):
        raise ConfigurationError("Expected exactly one [model] table")
    values = document["model"]
    unknown = set(values) - {field.name for field in fields(ModelConfig)}
    if unknown:
        raise ConfigurationError(f"Unknown model settings: {', '.join(sorted(unknown))}")
    return ModelConfig(**values)
