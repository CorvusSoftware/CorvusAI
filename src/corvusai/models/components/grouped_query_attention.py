"""Grouped-query attention with explicit KV repetition and PyTorch SDPA."""

import torch
from torch import nn
from torch.nn import functional as F

from corvusai.core.errors import ModelError
from corvusai.models.components.rotary_embedding import RotaryEmbedding
from corvusai.models.configuration import ModelConfig


class GroupedQueryAttention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        d = config.hidden_size
        kv = config.num_key_value_heads * config.head_dim
        self.q_proj = nn.Linear(d, d, bias=False, device="cpu", dtype=torch.float32)
        self.k_proj = nn.Linear(d, kv, bias=False, device="cpu", dtype=torch.float32)
        self.v_proj = nn.Linear(d, kv, bias=False, device="cpu", dtype=torch.float32)
        self.out_proj = nn.Linear(d, d, bias=False, device="cpu", dtype=torch.float32)
        self.rotary = RotaryEmbedding(config.head_dim, config.rope_theta)

    def forward(self, value: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
        config = self.config
        if (
            value.ndim != 3
            or not value.numel()
            or value.shape[-1] != config.hidden_size
            or value.dtype != torch.float32
            or value.device != self.q_proj.weight.device
            or self.q_proj.weight.dtype != torch.float32
        ):
            raise ModelError("Invalid attention FP32 input shape, dtype or device")
        batch, length, _ = value.shape
        if (
            allowed.shape != (batch, 1, length, length)
            or allowed.dtype != torch.bool
            or allowed.device != value.device
            or not bool(allowed.any(dim=-1).all())
        ):
            raise ModelError("Invalid SDPA mask: every query must have a valid key")

        def heads(projected: torch.Tensor, count: int) -> torch.Tensor:
            return projected.reshape(batch, length, count, config.head_dim).transpose(1, 2)

        q = heads(self.q_proj(value), config.num_attention_heads)
        k = heads(self.k_proj(value), config.num_key_value_heads)
        v = heads(self.v_proj(value), config.num_key_value_heads)
        q, k = self.rotary(q, k)
        repetitions = config.num_attention_heads // config.num_key_value_heads
        k = k.repeat_interleave(repetitions, dim=1)
        v = v.repeat_interleave(repetitions, dim=1)
        attended = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=allowed,
            dropout_p=config.attention_dropout if self.training else 0.0,
            is_causal=False,
        )
        return self.out_proj(attended.transpose(1, 2).reshape(batch, length, config.hidden_size))
