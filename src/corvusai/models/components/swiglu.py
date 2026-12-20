"""Gated feed-forward component with three bias-free projections."""

import torch
from torch import nn
from torch.nn import functional as F

from corvusai.core.errors import ModelError
from corvusai.models.configuration import ModelConfig


class SwiGLU(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        d, intermediate = config.hidden_size, config.intermediate_size
        self.gate_proj = nn.Linear(d, intermediate, bias=False, device="cpu", dtype=torch.float32)
        self.up_proj = nn.Linear(d, intermediate, bias=False, device="cpu", dtype=torch.float32)
        self.down_proj = nn.Linear(intermediate, d, bias=False, device="cpu", dtype=torch.float32)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        if (
            value.ndim < 1
            or value.shape[-1] != self.gate_proj.in_features
            or value.dtype != torch.float32
            or value.device != self.gate_proj.weight.device
            or self.gate_proj.weight.dtype != torch.float32
        ):
            raise ModelError("Invalid SwiGLU FP32 input shape, dtype or device")
        return self.down_proj(F.silu(self.gate_proj(value)) * self.up_proj(value))
