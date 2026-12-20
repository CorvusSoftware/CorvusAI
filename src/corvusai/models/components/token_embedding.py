"""Token ID validation and embedding lookup."""

import torch
from torch import nn
from torch.nn import functional as F

from corvusai.core.errors import ModelError
from corvusai.models.configuration import ModelConfig


class TokenEmbedding(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.weight = nn.Parameter(
            torch.empty(config.vocab_size, config.hidden_size, dtype=torch.float32, device="cpu")
        )
        generator = torch.Generator(device="cpu").manual_seed(config.seed)
        nn.init.normal_(self.weight, std=config.initializer_range, generator=generator)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if (
            input_ids.ndim != 2
            or not input_ids.numel()
            or input_ids.dtype != torch.long
            or input_ids.device != self.weight.device
        ):
            raise ModelError("Expected nonempty rank-two long token IDs on the embedding device")
        if bool(((input_ids < 0) | (input_ids >= self.weight.shape[0])).any()):
            raise ModelError("Token ID outside model vocabulary")
        return F.embedding(input_ids, self.weight)
