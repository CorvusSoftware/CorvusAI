"""Validated, local from-scratch model recipes using Python's TOML reader."""

from __future__ import annotations

import argparse
import hashlib
import json
import tomllib
from pathlib import Path

from corvusai.models.modern import ModernConfig
from corvusai.tokenization.bpe import ByteBPE
from corvusai.training.bpe_trainer import train_bpe
from corvusai.training.manifest import load_manifest

MODEL_DEFAULTS = {
    "architecture": "modern", "width": 128, "heads": 4, "kv_heads": 2,
    "layers": 2, "context_length": 64,
}
TRAINING_DEFAULTS = {
    "steps": 20, "batch_size": 4, "seed": 42, "device": "cpu",
    "eval_every": 1, "checkpoint_every": 1, "gradient_accumulation": 1,
    "warmup_steps": 0, "decay_steps": 0, "mixed_precision": False,
    "amp_dtype": "fp16", "activation_checkpointing": False,
}


def _table(recipe: dict, name: str, defaults: dict) -> dict:
    if name not in recipe:
        raise ValueError(f"Missing [{name}] table")
    table = recipe.get(name)
    if not isinstance(table, dict):
        raise TypeError(f"Invalid [{name}] table")
    unknown = table.keys() - defaults.keys()
    if unknown:
        raise ValueError(f"Unknown [{name}] fields: {', '.join(sorted(unknown))}")
    values = defaults | table
    for key, default in defaults.items():
        # bool is an int subclass; never accept it for a numeric setting.
        if type(values[key]) is not type(default):
            raise ValueError(f"[{name}].{key} must be {type(default).__name__}")
    return values


def _read_corpus(path: Path) -> bytes:
    if not path.is_file():
        raise ValueError(f"Corpus must be a regular file: {path}")
    data = path.read_bytes()
    if not data:
        raise ValueError(f"Empty corpus: {path}")
    try:
        data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Corpus must be UTF-8: {path}") from exc
    return data


def prepare_project(config_path: Path) -> tuple[dict, ByteBPE]:
    """Validate a versioned recipe and learn BPE from its training split only.

    Returns the resolved run metadata and the in-memory tokenizer. No files
    are written and no neural model is allocated during validation.
    """
    config_path = config_path.resolve(strict=True)
    config_bytes = config_path.read_bytes()
    recipe = tomllib.loads(config_bytes.decode("utf-8"))
    unknown = recipe.keys() - {"version", "data", "tokenizer", "model", "training"}
    if unknown:
        raise ValueError(f"Unknown recipe fields: {', '.join(sorted(unknown))}")
    if type(recipe.get("version")) is not int or recipe["version"] != 1:
        raise ValueError("Recipe version must be 1")
    data = _table(recipe, "data", {"train": "", "validation": "", "root": "", "manifest": ""})
    tokenizer_settings = _table(recipe, "tokenizer", {"merges": 256})
    model = _table(recipe, "model", MODEL_DEFAULTS)
    training = _table(recipe, "training", TRAINING_DEFAULTS)
    manifest_mode = "root" in recipe["data"] or "manifest" in recipe["data"]
    if manifest_mode:
        if "train" in recipe["data"] or "validation" in recipe["data"]:
            raise ValueError("Manifest and explicit training/validation paths are mutually exclusive")
        if not data["root"].strip() or not data["manifest"].strip():
            raise ValueError("Both manifest root and manifest file paths are required")
    elif not data["train"].strip() or not data["validation"].strip():
        raise ValueError("Both training and validation file paths are required")
    if tokenizer_settings["merges"] < 0:
        raise ValueError("[tokenizer].merges must be nonnegative")
    if model["context_length"] < 2:
        raise ValueError("[model].context_length must be at least 2")
    architecture = model["architecture"]
    if architecture == "modern":
        ModernConfig(**{key: value for key, value in model.items() if key != "architecture"})
    elif architecture == "legacy":
        dimensions = {"width", "heads", "kv_heads", "layers"}
        if dimensions & recipe["model"].keys():
            raise ValueError("Legacy BPE architecture has fixed width, heads and layers")
        model = {key: value for key, value in model.items() if key not in dimensions}
        if training["activation_checkpointing"]:
            raise ValueError("Activation checkpointing requires the modern architecture")
    else:
        raise ValueError("[model].architecture must be modern or legacy")
    for key in ("steps", "batch_size", "gradient_accumulation", "checkpoint_every", "eval_every"):
        if training[key] < 1:
            raise ValueError(f"[training].{key} must be positive")
    if training["eval_every"] > training["steps"]:
        raise ValueError("[training].eval_every cannot exceed steps")
    if not 0 <= training["seed"] < 2**63:
        raise ValueError("[training].seed must be between 0 and 2**63 - 1")
    if not 0 <= training["warmup_steps"] <= training["decay_steps"]:
        raise ValueError("Invalid learning rate schedule")
    if training["device"] not in ("cpu", "cuda"):
        raise ValueError("[training].device must be cpu or cuda")
    if training["amp_dtype"] not in ("fp16", "bf16"):
        raise ValueError("[training].amp_dtype must be fp16 or bf16")
    use_amp = training["mixed_precision"]
    if use_amp and training["device"] != "cuda":
        raise ValueError("Mixed precision requires CUDA")
    if training["amp_dtype"] == "bf16" and not use_amp:
        raise ValueError("BF16 requires CUDA and mixed precision")

    if manifest_mode:
        root = (config_path.parent / data["root"]).resolve()
        manifest = (config_path.parent / data["manifest"]).resolve()
        verified = load_manifest(root, manifest)
        tokenizer = ByteBPE.train([content for _, content in verified.train],
                                  merges=tokenizer_settings["merges"])
        inputs = {"root": str(root), "manifest": {"path": str(manifest), "sha256": verified.sha256}}
        for name, documents in (("train", verified.train), ("validation", verified.validation)):
            lengths = [len(tokenizer.encode_bytes(content)) for _, content in documents]
            eligible = sum(length > model["context_length"] for length in lengths)
            if eligible == 0:
                raise ValueError(f"{name} corpus has too few BPE tokens for context length")
            inputs[name] = {
                "documents": len(documents), "eligible_documents": eligible,
                "bytes": sum(len(content) for _, content in documents),
                "tokens": sum(lengths),
            }
    else:
        train_path = (config_path.parent / data["train"]).resolve()
        validation_path = (config_path.parent / data["validation"]).resolve()
        if train_path == validation_path:
            raise ValueError("Training and validation paths must differ")
        train_bytes = _read_corpus(train_path)
        validation_bytes = _read_corpus(validation_path)
        if train_bytes == validation_bytes:
            raise ValueError("Training and validation files have identical content")
        tokenizer = ByteBPE.train([train_bytes], merges=tokenizer_settings["merges"])
        inputs = {}
        for name, path, content in (
            ("train", train_path, train_bytes), ("validation", validation_path, validation_bytes),
        ):
            tokens = len(tokenizer.encode_bytes(content))
            if tokens <= model["context_length"]:
                raise ValueError(f"{name} corpus has too few BPE tokens for context length")
            inputs[name] = {
                "path": str(path), "sha256": hashlib.sha256(content).hexdigest(),
                "bytes": len(content), "tokens": tokens,
            }
    return {
        "format": "corvus-project-run-v1", "recipe_version": 1,
        "recipe_path": str(config_path),
        "recipe_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "data": inputs,
        "tokenizer": {
            **tokenizer_settings, "learned_merges": len(tokenizer.merges),
            "vocab_size": tokenizer.vocab_size,
        },
        "model": model, "training": training,
    }, tokenizer


def train_project(config_path: Path, output: Path) -> None:
    """Run a fresh project without overwriting an existing output directory."""
    if output.exists() or output.is_symlink():
        raise ValueError("Project output must be a new directory")
    metadata, tokenizer = prepare_project(config_path)
    # Recheck atomically at creation, rather than allowing reuse of an old run.
    output.mkdir(parents=True, exist_ok=False)
    tokenizer_path = output / "tokenizer.json"
    tokenizer.save(tokenizer_path)
    metadata["tokenizer"]["sha256"] = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    inputs = metadata["data"]
    if "manifest" in inputs:
        corpus = Path(inputs["root"])
        source_options = {"manifest": Path(inputs["manifest"]["path"])}
    else:
        corpus = Path(inputs["train"]["path"])
        source_options = {"validation_corpus": Path(inputs["validation"]["path"])}
    train_bpe(corpus, tokenizer_path, output / "model",
              **source_options, **metadata["model"], **metadata["training"])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate", help="Validate recipe and corpus without writing")
    validate.add_argument("--config", type=Path, required=True)
    train = commands.add_parser("train", help="Train a tokenizer and model from scratch")
    train.add_argument("--config", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "validate":
            metadata, _ = prepare_project(args.config)
            print(json.dumps(metadata, indent=2))
        else:
            train_project(args.config, args.output)
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

