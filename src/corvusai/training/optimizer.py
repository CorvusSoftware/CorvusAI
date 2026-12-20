"""AdamW groups with one occurrence of each trainable parameter."""

import torch
from torch import nn

from corvusai.core.errors import TrainingError
from corvusai.training.configuration import TrainingConfig


def create_optimizer(model: nn.Module, config: TrainingConfig) -> torch.optim.AdamW:
    decay = []
    no_decay = []
    for parameter in model.parameters():
        if not parameter.requires_grad:
            continue
        if parameter.dtype != torch.float32 or parameter.device.type != "cpu":
            raise TrainingError("AdamW expects CPU FP32 parameters")
        (decay if parameter.ndim >= 2 else no_decay).append(parameter)
    if not decay and not no_decay:
        raise TrainingError("No trainable parameters")
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": config.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=config.learning_rate,
        betas=(config.beta1, config.beta2),
        eps=config.epsilon,
        foreach=False,
        fused=False,
    )
