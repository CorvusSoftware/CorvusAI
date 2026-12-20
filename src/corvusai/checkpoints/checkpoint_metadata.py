"""Strict manifest, environment and JSON contracts for checkpoint schema version 1."""

import hashlib
import json
import platform
import re
from collections.abc import Mapping
from dataclasses import fields
from pathlib import Path
from typing import Any

import torch

from corvusai.core.errors import CheckpointError
from corvusai.core.json_document import decode_json
from corvusai.training.configuration import TrainingConfig
from corvusai.training.training_state import TrainingState

SCHEMA_VERSION = 1
PAYLOADS = (
    "model.safetensors",
    "optimizer.safetensors",
    "rng.safetensors",
    "training_state.json",
    "model_config.json",
    "training_config.json",
)
MANIFEST = "manifest.json"
_JSON_LIMIT = 256 * 1024
_FINGERPRINT_KEYS = {"train", "validation", "tokenizer"}


def require_fields(value: Any, keys: set[str], context: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != keys:
        raise CheckpointError(f"Invalid {context} fields")
    return value


def exact_dataclass(cls: type, value: Any) -> Any:
    return cls(**require_fields(value, {field.name for field in fields(cls)}, cls.__name__))


def _digest_valid(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def validate_fingerprints(value: Mapping[str, str]) -> dict[str, str]:
    if not isinstance(value, Mapping):
        raise CheckpointError("Invalid checkpoint fingerprint mapping")
    result = require_fields(dict(value), _FINGERPRINT_KEYS, "fingerprint")
    if not all(_digest_valid(digest) for digest in result.values()):
        raise CheckpointError("Invalid data or tokenizer SHA256 fingerprint")
    return result


def environment() -> dict[str, str | int]:
    return {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "system": platform.system(),
        "machine": platform.machine(),
        "threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
    }


def write_json(path: Path, value: Any) -> None:
    encoded = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))
    raw = (encoded + "\n").encode("utf-8")
    if len(raw) > _JSON_LIMIT:
        raise CheckpointError("Checkpoint JSON exceeds the schema size limit")
    path.write_bytes(raw)


def _regular_file(path: Path) -> None:
    if path.is_symlink() or not path.is_file():
        raise CheckpointError(f"Expected regular checkpoint file: {path.name}")


def _read_json(raw: bytes) -> Any:
    if len(raw) > _JSON_LIMIT:
        raise CheckpointError("Checkpoint JSON exceeds the schema size limit")
    return decode_json(raw)


def file_info(path: Path) -> dict[str, str | int]:
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    return {"size": path.stat().st_size, "sha256": digest}


def write_manifest(path: Path, fingerprints: Mapping[str, str]) -> None:
    write_json(
        path / MANIFEST,
        {
            "schema_version": SCHEMA_VERSION,
            "environment": environment(),
            "fingerprints": validate_fingerprints(fingerprints),
            "files": {name: file_info(path / name) for name in PAYLOADS},
        },
    )


def load_manifest(
    path: Path,
    fingerprints: Mapping[str, str] | None,
    *,
    model_only: bool = False,
) -> dict[str, Any]:
    if path.is_symlink() or not path.is_dir():
        raise CheckpointError("Expected a regular checkpoint directory")
    names = {entry.name for entry in path.iterdir()}
    required = {"model.safetensors", "model_config.json"} if model_only else set(PAYLOADS)
    if not required | {MANIFEST} <= names <= {*PAYLOADS, MANIFEST}:
        raise CheckpointError("Checkpoint contains missing or unexpected files")
    manifest_path = path / MANIFEST
    _regular_file(manifest_path)
    if manifest_path.stat().st_size > _JSON_LIMIT:
        raise CheckpointError("Checkpoint manifest exceeds the schema size limit")
    manifest = require_fields(
        _read_json(manifest_path.read_bytes()),
        {"schema_version", "environment", "fingerprints", "files"},
        "manifest",
    )
    if type(manifest["schema_version"]) is not int or manifest["schema_version"] != SCHEMA_VERSION:
        raise CheckpointError("Unsupported checkpoint schema version")
    actual_environment = environment()
    recorded = require_fields(manifest["environment"], set(actual_environment), "environment")
    if any(
        type(recorded[k]) is not type(v) or (not model_only and recorded[k] != v)
        for k, v in actual_environment.items()
    ):
        raise CheckpointError("Checkpoint requires the recorded software and CPU environment")
    actual = validate_fingerprints(manifest["fingerprints"])
    if fingerprints is not None and actual != validate_fingerprints(fingerprints):
        raise CheckpointError("Checkpoint data or tokenizer fingerprint mismatch")
    entries = require_fields(manifest["files"], set(PAYLOADS), "manifest files")
    for name, info in entries.items():
        entry = require_fields(info, {"size", "sha256"}, f"manifest entry {name}")
        if (
            type(entry["size"]) is not int
            or entry["size"] < 1
            or not _digest_valid(entry["sha256"])
        ):
            raise CheckpointError(f"Invalid file size or SHA256 for {name}")
        if name not in required:
            continue
        _regular_file(path / name)
        if (path / name).stat().st_size != entry["size"]:
            raise CheckpointError(f"Invalid checkpoint file size: {name}")
    return manifest


def read_payload(path: Path, manifest: dict[str, Any], name: str) -> bytes:
    if name not in PAYLOADS:
        raise CheckpointError("Invalid checkpoint payload name")
    expected = manifest["files"][name]
    if name.endswith(".json") and expected["size"] > _JSON_LIMIT:
        raise CheckpointError("Checkpoint JSON exceeds the schema size limit")
    source = path / name
    _regular_file(source)
    raw = source.read_bytes()
    if len(raw) != expected["size"] or hashlib.sha256(raw).hexdigest() != expected["sha256"]:
        raise CheckpointError(f"Checkpoint integrity check failed for {name}")
    return raw


def read_json(path: Path, manifest: dict[str, Any], name: str) -> Any:
    return _read_json(read_payload(path, manifest, name))


def validate_boundary(config: TrainingConfig, state: TrainingState) -> None:
    if (
        state.step > config.max_steps
        or state.micro_batches != state.step * config.gradient_accumulation_steps
        or state.tokens_seen > state.micro_batches * config.batch_size * config.sequence_length
        or (not state.step and (state.epoch or state.offset or state.tokens_seen))
    ):
        raise CheckpointError("Inconsistent checkpoint update boundary counters")
