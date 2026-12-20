"""Stable deterministic and seed-local probabilistic token selection."""

import torch

from corvusai.core.errors import InferenceError
from corvusai.inference.configuration import InferenceConfig
from corvusai.tokenization.vocabulary import BOS_ID, PAD_ID, UNK_ID


def _scores(logits: torch.Tensor) -> torch.Tensor:
    if (
        logits.ndim != 1
        or logits.dtype != torch.float32
        or logits.device.type != "cpu"
        or logits.numel() <= UNK_ID
        or not bool(torch.isfinite(logits).all())
    ):
        raise InferenceError("Expected finite CPU FP32 vocabulary logits")
    scores = logits.to(torch.float64)
    scores[[PAD_ID, BOS_ID, UNK_ID]] = -torch.inf
    return scores


def greedy_token(logits: torch.Tensor) -> int:
    return int(torch.argmax(_scores(logits)).item())


def sampling_distribution(logits: torch.Tensor, config: InferenceConfig) -> torch.Tensor:
    scores = _scores(logits)
    # Center before scaling and rank equal logits by ascending token ID.
    scores = (scores - scores.max()) / config.temperature
    ids = torch.argsort(scores, descending=True, stable=True)[: scores.numel() - 3]
    if config.top_k:
        ids = ids[: config.top_k]
    probabilities = torch.softmax(scores[ids], dim=0)
    if config.top_p < 1:
        previous = torch.cat((probabilities.new_zeros(1), probabilities.cumsum(0)[:-1]))
        probabilities = probabilities.masked_fill(previous >= config.top_p, 0)
    probabilities = probabilities / probabilities.sum()
    if not bool(torch.isfinite(probabilities).all()):
        raise InferenceError("Invalid sampling distribution")
    full = torch.zeros_like(scores)
    full[ids] = probabilities
    return full


def select_token(
    logits: torch.Tensor,
    config: InferenceConfig,
    rng: torch.Generator,
) -> int:
    if config.strategy == "greedy":
        return greedy_token(logits)
    return int(torch.multinomial(sampling_distribution(logits, config), 1, generator=rng).item())
