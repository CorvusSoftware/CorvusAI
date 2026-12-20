import hashlib
from pathlib import Path

import pytest
import torch

from corvusai.checkpoints.checkpoint_loader import load_checkpoint
from corvusai.checkpoints.checkpoint_writer import save_checkpoint
from corvusai.checkpoints.model_loader import load_inference_model
from corvusai.core.errors import CheckpointError
from corvusai.models.configuration import ModelConfig
from corvusai.models.transformer.causal_transformer import CausalTransformer
from corvusai.tokenization.bpe_tokenizer import BPETokenizer
from corvusai.tokenization.tokenizer_storage import save_tokenizer
from corvusai.training.configuration import TrainingConfig
from corvusai.training.optimizer import create_optimizer
from corvusai.training.training_state import TrainingState


def fixture(tmp_path: Path, tied: bool = True) -> tuple[Path, Path, CausalTransformer]:
    tokenizer = tmp_path / "tokenizer.json"
    save_tokenizer(BPETokenizer(), tokenizer)
    model = CausalTransformer(
        ModelConfig(
            vocab_size=260,
            num_layers=1,
            hidden_size=8,
            num_attention_heads=2,
            num_key_value_heads=1,
            intermediate_size=16,
            max_sequence_length=8,
            tie_word_embeddings=tied,
        )
    )
    config = TrainingConfig(sequence_length=8)
    path = tmp_path / "checkpoint"
    save_checkpoint(
        path,
        model=model,
        optimizer=create_optimizer(model, config),
        config=config,
        state=TrainingState(),
        fingerprints={
            "train": "a" * 64,
            "validation": "b" * 64,
            "tokenizer": hashlib.sha256(tokenizer.read_bytes()).hexdigest(),
        },
    )
    return path, tokenizer, model


@pytest.mark.parametrize("tied", [True, False])
def test_model_only_load_without_training_files(tmp_path: Path, tied: bool) -> None:
    path, tokenizer, original = fixture(tmp_path, tied)
    for name in (
        "optimizer.safetensors",
        "rng.safetensors",
        "training_state.json",
        "training_config.json",
    ):
        (path / name).unlink()
    state = torch.get_rng_state().clone()
    model, encoder = load_inference_model(path, tokenizer)
    assert torch.equal(state, torch.get_rng_state())
    assert not model.training and encoder.vocabulary.size == 260
    assert (model.lm_head.weight is model.token_embedding.weight) == tied
    for p, q in zip(model.parameters(), original.parameters(), strict=True):
        assert torch.equal(p, q)
    with pytest.raises(CheckpointError):
        load_checkpoint(path)


def test_wrong_tokenizer_and_corrupted_weights(tmp_path: Path) -> None:
    path, tokenizer, _ = fixture(tmp_path)
    raw = tokenizer.read_bytes()
    tokenizer.write_bytes(raw + b"\n")
    with pytest.raises(CheckpointError, match="fingerprint"):
        load_inference_model(path, tokenizer)
    tokenizer.write_bytes(raw)
    weights = path / "model.safetensors"
    raw = weights.read_bytes()
    weights.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    with pytest.raises(CheckpointError, match="integrity"):
        load_inference_model(path, tokenizer)
