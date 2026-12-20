"""Restore verified model weights without optimizer or corpus dependencies."""

import hashlib
from pathlib import Path

import torch
from safetensors import SafetensorError
from safetensors.torch import load

from corvusai.checkpoints.checkpoint_metadata import (
    exact_dataclass,
    load_manifest,
    read_json,
    read_payload,
)
from corvusai.core.errors import CheckpointError, CorvusAIError
from corvusai.models.configuration import ModelConfig
from corvusai.models.transformer.causal_transformer import CausalTransformer
from corvusai.tokenization.bpe_tokenizer import BPETokenizer
from corvusai.tokenization.tokenizer_storage import parse_tokenizer


def restore_model_parameters(
    config: ModelConfig, tensors: dict[str, torch.Tensor]
) -> CausalTransformer:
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


def load_inference_model(
    checkpoint: str | Path,
    tokenizer_path: str | Path,
) -> tuple[CausalTransformer, BPETokenizer]:
    """Check selected model payloads and tokenizer bytes, not optimizer or RNG data."""
    directory = Path(checkpoint)
    try:
        manifest = load_manifest(directory, None, model_only=True)
        config: ModelConfig = exact_dataclass(
            ModelConfig,
            read_json(directory, manifest, "model_config.json"),
        )
        raw = Path(tokenizer_path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != manifest["fingerprints"]["tokenizer"]:
            raise CheckpointError("Checkpoint tokenizer fingerprint mismatch")
        tokenizer = parse_tokenizer(raw)
        if tokenizer.vocabulary.size != config.vocab_size:
            raise CheckpointError("Tokenizer vocabulary size must match model configuration")
        model = restore_model_parameters(
            config,
            load(read_payload(directory, manifest, "model.safetensors")),
        )
        model.eval()
        return model, tokenizer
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
        raise CheckpointError(f"Cannot load inference model: {exc}") from exc
