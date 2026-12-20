"""Autoregressive token generation using the full reference forward path."""

from collections.abc import Iterator

import torch

from corvusai.core.errors import InferenceError
from corvusai.inference.configuration import InferenceConfig
from corvusai.inference.generation_state import StopReason
from corvusai.models.transformer.causal_transformer import CausalTransformer
from corvusai.tokenization.vocabulary import BOS_ID, EOS_ID, PAD_ID, UNK_ID


def greedy_token(logits: torch.Tensor) -> int:
    if (
        logits.ndim != 1
        or logits.dtype != torch.float32
        or logits.device.type != "cpu"
        or logits.numel() <= UNK_ID
        or not bool(torch.isfinite(logits).all())
    ):
        raise InferenceError("Expected finite CPU FP32 vocabulary logits")
    scores = logits.clone()
    scores[[PAD_ID, BOS_ID, UNK_ID]] = -torch.inf
    return int(torch.argmax(scores).item())


def generate_tokens(
    model: CausalTransformer,
    prompt_ids: list[int],
    config: InferenceConfig,
) -> Iterator[tuple[int | None, StopReason | None]]:
    """Yield token IDs and one terminal event, never holding inference mode across a yield."""
    context = model.config.max_sequence_length
    if (
        not prompt_ids
        or len(prompt_ids) > context
        or any(
            type(token) is not int or not 0 < token < model.config.vocab_size
            for token in prompt_ids
        )
        or model.training
    ):
        raise InferenceError("Invalid prompt token sequence or model is not in evaluation mode")
    tokens = list(prompt_ids)
    for _ in range(config.max_new_tokens):
        if len(tokens) == context:
            yield None, "context_limit"
            return
        with torch.inference_mode():
            logits = model(torch.tensor([tokens], dtype=torch.long, device="cpu"))[0, -1]
            token = greedy_token(logits)
        tokens.append(token)
        yield token, None
        if token == EOS_ID:
            yield None, "eos"
            return
    yield None, "context_limit" if len(tokens) == context else "max_new_tokens"
