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
        if type(eps) not in (int, float) or not 1.175494351e-38 <= eps <= 3.402823466e38:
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
        # Rescale before squaring to avoid overflow for large finite FP32 inputs.
        # The scale cancels algebraically, so detaching preserves the derivative.
        epsilon_root = math.sqrt(self.eps)
        scale = value.abs().amax(dim=-1, keepdim=True).clamp_min(epsilon_root).detach()
        scaled = value / scale
        inverse_rms = torch.rsqrt(
            scaled.square().mean(dim=-1, keepdim=True) + (epsilon_root / scale).square()
        )
        return scaled * inverse_rms * self.weight
