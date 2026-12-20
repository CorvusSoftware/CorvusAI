"""Strict configuration for the local data pipeline."""

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from corvusai.core.errors import ConfigurationError


def _integer(value: int, name: str, minimum: int, maximum: int | None = None) -> None:
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        raise ConfigurationError(f"Invalid {name}: expected integer in the supported range")


@dataclass(frozen=True, slots=True)
class SplitConfig:
    train: int = 90
    validation: int = 5
    test: int = 5

    def __post_init__(self) -> None:
        for name in ("train", "validation", "test"):
            _integer(getattr(self, name), name, 1, 98)
        if self.train + self.validation + self.test != 100:
            raise ConfigurationError("Split percentages must sum to 100")


@dataclass(frozen=True, slots=True)
class TokenizerConfig:
    algorithm: str = "byte_level_bpe"
    vocab_size: int = 32768
    min_frequency: int = 2

    def __post_init__(self) -> None:
        if self.algorithm != "byte_level_bpe":
            raise ConfigurationError("Only byte_level_bpe is supported")
        _integer(self.vocab_size, "vocab_size", 260)
        _integer(self.min_frequency, "min_frequency", 1)


@dataclass(frozen=True, slots=True)
class DatasetConfig:
    sequence_length: int = 512
    batch_size: int = 8

    def __post_init__(self) -> None:
        _integer(self.sequence_length, "sequence_length", 1)
        _integer(self.batch_size, "batch_size", 1)


@dataclass(frozen=True, slots=True)
class SourceConfig:
    id: str
    path: Path
    format: str
    license: str

    def __post_init__(self) -> None:
        for name in ("id", "license"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ConfigurationError(f"Source {name} must be a nonempty string")
            try:
                value.encode("utf-8")
            except UnicodeError as exc:
                raise ConfigurationError(f"Invalid source {name}") from exc
        if not isinstance(self.path, Path) or str(self.path).startswith(("//", "\\\\")):
            raise ConfigurationError("Source path must be a local file")
        if self.format not in ("jsonl", "txt"):
            raise ConfigurationError("Source format must be jsonl or txt")


@dataclass(frozen=True, slots=True)
class DataConfig:
    sources: tuple[SourceConfig, ...]
    seed: int = 42
    split: SplitConfig = SplitConfig()
    tokenizer: TokenizerConfig = TokenizerConfig()
    dataset: DatasetConfig = DatasetConfig()

    def __post_init__(self) -> None:
        _integer(self.seed, "seed", 0, 2**64 - 1)
        if not self.sources or not all(isinstance(item, SourceConfig) for item in self.sources):
            raise ConfigurationError("At least one local source is required")
        if len({item.id for item in self.sources}) != len(self.sources):
            raise ConfigurationError("Source IDs must be unique")
        if (
            not isinstance(self.split, SplitConfig)
            or not isinstance(self.tokenizer, TokenizerConfig)
            or not isinstance(self.dataset, DatasetConfig)
        ):
            raise ConfigurationError("Invalid nested data configuration")


def _table(value: Any, keys: set[str], name: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) - keys:
        raise ConfigurationError(f"Invalid or unknown keys in {name}")
    return value


def load_data_config(path: str | Path) -> DataConfig:
    """Load TOML; resolve explicitly declared local paths relative to its directory."""
    path = Path(path)
    try:
        with path.open("rb") as file:
            document = tomllib.load(file)
        root = _table(document, {"data", "tokenizer", "dataset", "sources"}, "configuration")
        data = _table(root.get("data", {}), {"seed", "split"}, "data")
        split = SplitConfig(
            **_table(data.get("split", {}), {"train", "validation", "test"}, "split")
        )
        tokenizer = TokenizerConfig(
            **_table(
                root.get("tokenizer", {}), {"algorithm", "vocab_size", "min_frequency"}, "tokenizer"
            )
        )
        dataset = DatasetConfig(
            **_table(root.get("dataset", {}), {"sequence_length", "batch_size"}, "dataset")
        )
        sources = root.get("sources")
        if not isinstance(sources, list):
            raise ConfigurationError("Expected [[sources]] entries")
        parsed = []
        for item in sources:
            values = _table(item, {"id", "path", "format", "license"}, "source")
            value = values.get("path")
            if (
                not isinstance(value, str)
                or not value.strip()
                or "://" in value
                or value.startswith(("//", "\\\\"))
                or "\x00" in value
            ):
                raise ConfigurationError("Source path must be a local file")
            parsed.append(
                SourceConfig(
                    id=values["id"],
                    path=(path.parent / value).resolve(),
                    format=values["format"],
                    license=values["license"],
                )
            )
        return DataConfig(tuple(parsed), data.get("seed", 42), split, tokenizer, dataset)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ConfigurationError(f"Cannot load data configuration: {exc}") from exc
