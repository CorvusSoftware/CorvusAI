"""Configurable causal Transformer initialized entirely from scratch."""

from typing import cast

import torch
from torch import nn

from corvusai.core.errors import ModelError
from corvusai.models.components.attention_mask import (
    build_attention_mask,
    build_cached_attention_mask,
)
from corvusai.models.components.kv_cache import KVCache, LayerKV
from corvusai.models.components.rms_norm import RMSNorm
from corvusai.models.components.token_embedding import TokenEmbedding
from corvusai.models.configuration import ModelConfig
from corvusai.models.initialization import seeded_cpu_initialization
from corvusai.models.transformer.transformer_block import TransformerBlock
from corvusai.tokenization.vocabulary import PAD_ID


class CausalTransformer(nn.Module):
    """Reference CPU FP32 model returning unnormalized vocabulary logits."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        with seeded_cpu_initialization(config.seed):
            self.token_embedding = TokenEmbedding(config)
            self.blocks = nn.ModuleList(TransformerBlock(config) for _ in range(config.num_layers))
            self.final_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
            self.lm_head = nn.Linear(
                config.hidden_size, config.vocab_size, bias=False, device="cpu", dtype=torch.float32
            )
            if config.tie_word_embeddings:
                self.lm_head.weight = self.token_embedding.weight
            generator = torch.Generator(device="cpu").manual_seed(config.seed)
            # parameters() yields a shared parameter only once.
            for parameter in self.parameters():
                if parameter.ndim == 2:
                    nn.init.normal_(parameter, std=config.initializer_range, generator=generator)

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        if (
            input_ids.ndim != 2
            or not input_ids.numel()
            or input_ids.dtype != torch.long
            or input_ids.device.type != "cpu"
        ):
            raise ModelError("Reference model expects nonempty rank-two CPU long token IDs")
        if input_ids.shape[1] > self.config.max_sequence_length:
            raise ModelError("Sequence exceeds configured context length")
        if any(
            parameter.dtype != torch.float32 or parameter.device.type != "cpu"
            for parameter in self.parameters()
        ):
            raise ModelError("Reference model requires CPU FP32 parameters")
        valid, allowed = build_attention_mask(input_ids, attention_mask)
        hidden = self.token_embedding(input_ids)
        for block in self.blocks:
            hidden = block(hidden, allowed)
        logits = self.lm_head(self.final_norm(hidden))
        return logits.masked_fill(~valid[..., None], 0.0)

    @torch.no_grad()
    def forward_cached(self, input_ids: torch.Tensor, cache: KVCache) -> torch.Tensor:
        """Evaluate one unpadded CPU sequence chunk, returning only its logits."""
        if any(module.training for module in self.modules()):
            raise ModelError("Cached forward requires evaluation mode")
        if (
            not isinstance(cache, KVCache)
            or input_ids.ndim != 2
            or input_ids.shape[0] != 1
            or not input_ids.numel()
            or input_ids.dtype != torch.long
            or input_ids.device.type != "cpu"
            or bool((input_ids == PAD_ID).any())
        ):
            raise ModelError("Cached forward expects unpadded batch-one CPU long token IDs")
        if any(
            parameter.dtype != torch.float32 or parameter.device.type != "cpu"
            for parameter in self.parameters()
        ):
            raise ModelError("Reference model requires CPU FP32 parameters")
        length = input_ids.shape[1]
        cache.begin(self, self.config, length)
        allowed = build_cached_attention_mask(length, cache.length)
        hidden = self.token_embedding(input_ids)
        layers: list[LayerKV] = []
        for index, block in enumerate(self.blocks):
            hidden, current = cast(TransformerBlock, block).forward_cached(
                hidden, allowed, cache.layer(index)
            )
            layers.append(current)
        logits = self.lm_head(self.final_norm(hidden))
        cache.commit(self, tuple(layers), length)
        return logits
