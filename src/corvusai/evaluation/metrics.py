"""Token-weighted loss and perplexity."""

import math
from dataclasses import dataclass

from corvusai.core.errors import TrainingError


@dataclass(frozen=True, slots=True)
class EvaluationMetrics:
    loss: float
    perplexity: float
    tokens: int


def summarize_loss(total: float, tokens: int) -> EvaluationMetrics:
    if type(tokens) is not int or tokens < 1 or not math.isfinite(total) or total < 0:
        raise TrainingError("Invalid aggregate loss or token count")
    loss = total / tokens
    try:
        perplexity = math.exp(loss)
    except OverflowError as exc:
        raise TrainingError("Perplexity exceeds finite range") from exc
    return EvaluationMetrics(loss, perplexity, tokens)
