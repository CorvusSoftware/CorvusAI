"""Write complete, immutable checkpoints through a sibling staging directory."""

import os
import random
import tempfile
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path

import torch
from safetensors import SafetensorError
from safetensors.torch import save_file

from corvusai.checkpoints.checkpoint_metadata import (
    validate_boundary,
    validate_fingerprints,
    write_json,
    write_manifest,
)
from corvusai.checkpoints.optimizer_state import export_optimizer
from corvusai.core.errors import CheckpointError, CorvusAIError
from corvusai.models.transformer.causal_transformer import CausalTransformer
from corvusai.training.configuration import TrainingConfig
from corvusai.training.optimizer import create_optimizer
from corvusai.training.scheduler import learning_rate_at
from corvusai.training.training_state import TrainingState


def _model_tensors(model: CausalTransformer) -> dict[str, torch.Tensor]:
    if (
        model.config.tie_word_embeddings
        and model.token_embedding.weight is not model.lm_head.weight
    ):
        raise CheckpointError("Tied weight identity has been lost")
    if model.parameter_count() != model.config.expected_parameter_count():
        raise CheckpointError("Model parameters do not match its configuration")
    tensors = {}
    for name, parameter in model.named_parameters():
        if (
            parameter.device.type != "cpu"
            or parameter.dtype != torch.float32
            or not parameter.requires_grad
            or not torch.isfinite(parameter).all().item()
        ):
            raise CheckpointError(f"Invalid trainable model parameter {name}")
        if parameter.grad is not None:
            raise CheckpointError("Checkpoints require cleared gradients at an update boundary")
        tensors[name] = parameter.detach().contiguous()
    return tensors


def save_checkpoint(
    path: str | Path,
    *,
    model: CausalTransformer,
    optimizer: torch.optim.AdamW,
    config: TrainingConfig,
    state: TrainingState,
    fingerprints: Mapping[str, str],
) -> None:
    """Save schema v1; refuse overwrites and concurrent writers for the same destination."""
    destination = Path(path)
    try:
        validate_boundary(config, state)
        if config.sequence_length > model.config.max_sequence_length:
            raise CheckpointError("Training sequence length exceeds model context")
        validate_fingerprints(fingerprints)
        tensors = _model_tensors(model)
        reference = create_optimizer(model, config)
        rate = learning_rate_at(config, state.step) if state.step else config.learning_rate
        moments, groups = export_optimizer(model, optimizer, reference, state.step, rate)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if os.path.lexists(destination):
            raise CheckpointError("Checkpoint destination already exists")
        lock = destination.with_name(f".{destination.name}.lock")
        # Cooperating writers reserve the destination without truncating an existing lock.
        with lock.open("xb"):
            pass
        try:
            if os.path.lexists(destination):
                raise CheckpointError("Checkpoint destination already exists")
            with tempfile.TemporaryDirectory(
                dir=destination.parent, prefix=f".{destination.name}.staging-"
            ) as directory:
                staging = Path(directory)
                save_file(tensors, staging / "model.safetensors")
                save_file(moments, staging / "optimizer.safetensors")
                save_file({"torch_cpu": torch.get_rng_state()}, staging / "rng.safetensors")
                write_json(
                    staging / "training_state.json",
                    {
                        "state": asdict(state),
                        "python_rng": random.getstate(),
                        "optimizer_groups": groups,
                    },
                )
                write_json(staging / "model_config.json", asdict(model.config))
                write_json(staging / "training_config.json", asdict(config))
                write_manifest(staging, fingerprints)
                if os.path.lexists(destination):
                    raise CheckpointError("Checkpoint destination already exists")
                staging.rename(destination)
        finally:
            lock.unlink()
    except CheckpointError:
        raise
    except (OSError, ValueError, TypeError, RuntimeError, CorvusAIError, SafetensorError) as exc:
        raise CheckpointError(f"Cannot save checkpoint: {exc}") from exc
