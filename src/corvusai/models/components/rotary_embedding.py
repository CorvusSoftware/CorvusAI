"""FP32 rotary positions for adjacent pairs of query and key components."""

import torch
from torch import nn

from corvusai.core.errors import ModelError


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        if type(head_dim) is not int or head_dim < 2 or head_dim % 2:
            raise ModelError("RoPE requires a positive even head dimension")
        if type(theta) not in (int, float) or not 1 <= theta <= 3.402823466e38:
            raise ModelError("Invalid RoPE base")
        self.head_dim = head_dim
        self.theta = theta

    def forward(
        self, query: torch.Tensor, key: torch.Tensor, *, position_offset: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if type(position_offset) is not int or position_offset < 0:
            raise ModelError("Invalid RoPE position offset")
        if (
            query.ndim != 4
            or key.ndim != 4
            or query.shape[0] != key.shape[0]
            or query.shape[2] != key.shape[2]
            or query.shape[-1] != self.head_dim
            or key.shape[-1] != self.head_dim
            or not query.numel()
            or not key.numel()
            or query.dtype != torch.float32
            or key.dtype != torch.float32
            or query.device != key.device
        ):
            raise ModelError("Invalid RoPE FP32 query or key shape, dtype or device")
        powers = torch.arange(0, self.head_dim, 2, dtype=torch.float32, device=query.device)
        frequencies = self.theta ** (-powers / self.head_dim)
        positions = torch.arange(
            position_offset,
            position_offset + query.shape[2],
            dtype=torch.float32,
            device=query.device,
        )
        angles = torch.outer(positions, frequencies)
        cos = angles.cos()[None, None, :, :]
        sin = angles.sin()[None, None, :, :]

        def rotate(value: torch.Tensor) -> torch.Tensor:
            even, odd = value[..., ::2], value[..., 1::2]
            return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)

        return rotate(query), rotate(key)
