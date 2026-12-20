"""Stateless schedule indexed by the next one-based optimizer update."""

import math

from corvusai.core.errors import TrainingError
from corvusai.training.configuration import TrainingConfig


def learning_rate_at(config: TrainingConfig, step: int) -> float:
    if type(step) is not int or not 1 <= step <= config.max_steps:
        raise TrainingError("Scheduler step is outside the configured horizon")
    if step <= config.warmup_steps:
        return config.learning_rate * step / config.warmup_steps
    if config.max_steps == 1:
        return config.learning_rate
    start = max(1, config.warmup_steps)
    progress = (step - start) / (config.max_steps - start)
    return (
        config.min_learning_rate
        + (config.learning_rate - config.min_learning_rate) * (1 + math.cos(math.pi * progress)) / 2
    )
