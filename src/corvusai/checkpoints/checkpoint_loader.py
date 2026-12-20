"""Verify checkpoint contents before reconstructing model, optimizer and RNG state."""

import math
import random
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors import SafetensorError
from safetensors.torch import load

from corvusai.checkpoints.checkpoint_metadata import (
    exact_dataclass,
    load_manifest,
    read_json,
    read_payload,
    require_fields,
    validate_boundary,
)
from corvusai.checkpoints.optimizer_state import import_optimizer
from corvusai.core.errors import CheckpointError, CorvusAIError
from corvusai.models.configuration import ModelConfig
from corvusai.models.transformer.causal_transformer import CausalTransformer
from corvusai.training.configuration import TrainingConfig
from corvusai.training.optimizer import create_optimizer
from corvusai.training.scheduler import learning_rate_at
from corvusai.training.training_state import TrainingState

PythonRngState = tuple[int, tuple[int, ...], float | None]


@dataclass(frozen=True, slots=True)
class LoadedCheckpoint:
    model: CausalTransformer
    optimizer: torch.optim.AdamW
    config: TrainingConfig
    state: TrainingState
    fingerprints: dict[str, str]
    torch_rng_state: torch.Tensor
    python_rng_state: PythonRngState

    def restore_rng(self) -> None:
        """Explicitly restore the saved process-wide CPU and Python generators."""
        torch.set_rng_state(self.torch_rng_state)
        random.setstate(self.python_rng_state)


def _python_rng(value: Any) -> PythonRngState:
    if (
        not isinstance(value, list)
        or len(value) != 3
        or type(value[0]) is not int
        or value[0] != 3
        or not isinstance(value[1], list)
        or len(value[1]) != 625
        or not all(type(word) is int and 0 <= word < 2**32 for word in value[1][:-1])
        or type(value[1][-1]) is not int
        or not 0 <= value[1][-1] <= 624
        or (
            value[2] is not None
            and (type(value[2]) not in (float, int) or not math.isfinite(value[2]))
        )
    ):
        raise CheckpointError("Invalid Python random state")
    state = (3, tuple(value[1]), value[2])
    random.Random().setstate(state)
    return state


def _torch_rng(tensors: dict[str, torch.Tensor]) -> torch.Tensor:
    if set(tensors) != {"torch_cpu"}:
        raise CheckpointError("Unexpected RNG tensor names")
    value = tensors["torch_cpu"]
    generator = torch.Generator(device="cpu")
    if value.dtype != torch.uint8 or value.shape != generator.get_state().shape:
        raise CheckpointError("Invalid CPU random state tensor")
    generator.set_state(value)
    return value.clone()


def _load_model(config: ModelConfig, tensors: dict[str, torch.Tensor]) -> CausalTransformer:
    # Validate tensor count before constructing potentially large model configurations.
    if sum(value.numel() for value in tensors.values()) != config.expected_parameter_count():
        raise CheckpointError("Checkpoint model parameter count mismatch")
    model = CausalTransformer(config)
    parameters = dict(model.named_parameters())
    if set(tensors) != set(parameters):
        raise CheckpointError("Unexpected model parameter names")
    with torch.no_grad():
        for name, parameter in parameters.items():
            value = tensors[name]
            if (
                value.shape != parameter.shape
                or value.dtype != torch.float32
                or value.device.type != "cpu"
                or not torch.isfinite(value).all().item()
            ):
                raise CheckpointError(f"Invalid model parameter {name}")
            parameter.copy_(value)
    return model


def load_checkpoint(
    path: str | Path,
    *,
    fingerprints: Mapping[str, str] | None = None,
) -> LoadedCheckpoint:
    """Load verified checkpoint data without changing caller RNG state."""
    directory = Path(path)
    try:
        manifest = load_manifest(directory, fingerprints)
        model_config: ModelConfig = exact_dataclass(
            ModelConfig, read_json(directory, manifest, "model_config.json")
        )
        training_config: TrainingConfig = exact_dataclass(
            TrainingConfig, read_json(directory, manifest, "training_config.json")
        )
        metadata = require_fields(
            read_json(directory, manifest, "training_state.json"),
            {"state", "python_rng", "optimizer_groups"},
            "training state",
        )
        state: TrainingState = exact_dataclass(TrainingState, metadata["state"])
        validate_boundary(training_config, state)
        if training_config.sequence_length > model_config.max_sequence_length:
            raise CheckpointError("Training context exceeds model context")
        python_rng = _python_rng(metadata["python_rng"])
        torch_rng = _torch_rng(load(read_payload(directory, manifest, "rng.safetensors")))
        model = _load_model(
            model_config, load(read_payload(directory, manifest, "model.safetensors"))
        )
        optimizer = create_optimizer(model, training_config)
        rate = (
            learning_rate_at(training_config, state.step)
            if state.step
            else training_config.learning_rate
        )
        import_optimizer(
            model,
            optimizer,
            load(read_payload(directory, manifest, "optimizer.safetensors")),
            metadata["optimizer_groups"],
            state.step,
            rate,
        )
        return LoadedCheckpoint(
            model,
            optimizer,
            training_config,
            state,
            manifest["fingerprints"],
            torch_rng,
            python_rng,
        )
    except CheckpointError:
        raise
    except (
        OSError,
        TypeError,
        ValueError,
        OverflowError,
        RuntimeError,
        RecursionError,
        CorvusAIError,
        SafetensorError,
    ) as exc:
        raise CheckpointError(f"Cannot load checkpoint: {exc}") from exc
