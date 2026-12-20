"""Inspect a fresh model and exercise its reference CPU forward path."""

import torch

from corvusai.core.errors import ModelError
from corvusai.models.configuration import load_model_config
from corvusai.models.transformer.causal_transformer import CausalTransformer
from corvusai.tokenization.tokenizer_storage import load_tokenizer


def model_info_command(config_path: str, tokenizer_path: str | None = None) -> None:
    config = load_model_config(config_path)
    if tokenizer_path is not None:
        tokenizer = load_tokenizer(tokenizer_path)
        if config.vocab_size != tokenizer.vocabulary.size:
            raise ModelError("Model vocabulary size must match the tokenizer's actual vocabulary")
    model = CausalTransformer(config).eval()
    count = model.parameter_count()
    if count != config.expected_parameter_count():
        raise ModelError("Model parameter count differs from configuration")
    ids = torch.tensor([[1, 2][: config.max_sequence_length]], dtype=torch.long, device="cpu")
    with torch.no_grad():
        logits = model(ids)
    if (
        logits.shape != (1, ids.shape[1], config.vocab_size)
        or logits.device.type != "cpu"
        or logits.dtype != torch.float32
        or not bool(torch.isfinite(logits).all())
    ):
        raise ModelError("Reference forward probe produced invalid logits")
    print(f"Architecture: {config.architecture}")
    print(f"Vocabulary size: {config.vocab_size}")
    print(f"Layers: {config.num_layers}")
    print(f"Hidden size: {config.hidden_size}")
    print(f"Attention heads: {config.num_attention_heads}")
    print(f"Key/value heads: {config.num_key_value_heads}")
    print(f"Intermediate size: {config.intermediate_size}")
    print(f"Context length: {config.max_sequence_length}")
    print(f"Tied embeddings: {config.tie_word_embeddings}")
    print(f"Seed: {config.seed}")
    print(f"Parameters: {count}")
    print(f"Logits shape: {tuple(logits.shape)}")
    print("CPU FP32 forward probe: PASS")
