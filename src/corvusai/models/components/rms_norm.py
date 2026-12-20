"""Root mean square normalization without a bias."""

import math

import torch
from torch import nn

from corvusai.core.errors import ModelError


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        if type(hidden_size) is not int or hidden_size < 1:
            raise ModelError("Invalid RMSNorm dimension")
        if not math.isfinite(eps) or not 1.175494351e-38 <= eps <= 3.402823466e38:
            raise ModelError("Invalid RMSNorm epsilon")
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32, device="cpu"))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        if (
            value.ndim < 1
            or value.shape[-1] != self.weight.numel()
            or value.dtype != torch.float32
            or self.weight.dtype != torch.float32
            or value.device != self.weight.device
        ):
            raise ModelError("Invalid RMSNorm FP32 input shape, dtype or device")
        return (
            value * torch.rsqrt(value.square().mean(dim=-1, keepdim=True) + self.eps) * self.weight
        )
