"""Pre-normalized Transformer block with two residual paths."""

import torch
from torch import nn

from corvusai.models.components.grouped_query_attention import GroupedQueryAttention
from corvusai.models.components.kv_cache import LayerKV
from corvusai.models.components.rms_norm import RMSNorm
from corvusai.models.components.swiglu import SwiGLU
from corvusai.models.configuration import ModelConfig


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.attention_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.attention = GroupedQueryAttention(config)
        self.feed_forward_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.feed_forward = SwiGLU(config)

    def forward(self, value: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
        hidden = value + self.attention(self.attention_norm(value), allowed)
        return hidden + self.feed_forward(self.feed_forward_norm(hidden))

    def forward_cached(
        self, value: torch.Tensor, allowed: torch.Tensor, previous: LayerKV | None
    ) -> tuple[torch.Tensor, LayerKV]:
        attended, current = self.attention.forward_cached(
            self.attention_norm(value), allowed, previous
        )
        hidden = value + attended
        return hidden + self.feed_forward(self.feed_forward_norm(hidden)), current
