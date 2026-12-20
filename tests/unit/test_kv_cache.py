"""Equivalence and lifecycle checks for the session-local CPU KV cache."""

from dataclasses import replace

import pytest
import torch

from corvusai.core.errors import ModelError
from corvusai.models.components.attention_mask import build_cached_attention_mask
from corvusai.models.components.kv_cache import KVCache
from corvusai.models.components.rotary_embedding import RotaryEmbedding
from corvusai.models.configuration import ModelConfig
from corvusai.models.transformer.causal_transformer import CausalTransformer


def config(**kwargs: int) -> ModelConfig:
    return replace(
        ModelConfig(
            vocab_size=260,
            num_layers=2,
            hidden_size=32,
            num_attention_heads=4,
            num_key_value_heads=2,
            intermediate_size=48,
            max_sequence_length=10,
        ),
        **kwargs,
    )


@pytest.mark.parametrize("heads", [1, 2, 4])
@pytest.mark.parametrize("chunks", [(10,), (3, 1, 1, 5), (1,) * 10, (5, 5)])
def test_cached_logits_match_reference(heads: int, chunks: tuple[int, ...]) -> None:
    model = CausalTransformer(config(num_key_value_heads=heads)).eval()
    tokens = torch.arange(5, 15)[None, :]
    with torch.no_grad():
        reference = model(tokens)
    cache = KVCache(model.config)
    outputs = []
    offset = 0
    for length in chunks:
        outputs.append(model.forward_cached(tokens[:, offset : offset + length], cache))
        offset += length
        assert cache.length == offset
        for index in range(model.config.num_layers):
            layer = cache.layer(index)
            assert layer is not None
            assert layer[0].shape == (1, heads, offset, model.config.head_dim)
            assert layer[1].shape == layer[0].shape
            assert not layer[0].requires_grad and not layer[1].requires_grad
    cached = torch.cat(outputs, dim=1)
    torch.testing.assert_close(cached, reference, atol=1e-5, rtol=1e-4)
    assert torch.equal(cached.argmax(dim=-1), reference.argmax(dim=-1))


def test_cached_mask_and_rope_absolute_positions() -> None:
    mask = build_cached_attention_mask(3, 2)
    assert torch.equal(
        mask[0, 0],
        torch.tensor(
            [
                [True, True, True, False, False],
                [True, True, True, True, False],
                [True, True, True, True, True],
            ]
        ),
    )
    rope = RotaryEmbedding(8)
    q = torch.randn(1, 4, 5, 8)
    k = torch.randn(1, 2, 5, 8)
    full_q, full_k = rope(q, k)
    chunk_q, chunk_k = rope(q[:, :, 2:], k[:, :, 2:], position_offset=2)
    torch.testing.assert_close(chunk_q, full_q[:, :, 2:])
    torch.testing.assert_close(chunk_k, full_k[:, :, 2:])


def test_separate_cache_sessions_and_model_binding() -> None:
    model = CausalTransformer(config()).eval()
    left = KVCache(model.config)
    right = KVCache(model.config)
    model.forward_cached(torch.tensor([[5, 6, 7]]), left)
    model.forward_cached(torch.tensor([[8, 9]]), right)
    left_logits = model.forward_cached(torch.tensor([[10]]), left)
    right_logits = model.forward_cached(torch.tensor([[10]]), right)
    torch.testing.assert_close(left_logits, model(torch.tensor([[5, 6, 7, 10]]))[:, -1:])
    torch.testing.assert_close(right_logits, model(torch.tensor([[8, 9, 10]]))[:, -1:])
    assert (left.length, right.length) == (4, 3)
    distinct = CausalTransformer(config()).eval()
    with pytest.raises(ModelError, match="different model"):
        distinct.forward_cached(torch.tensor([[11]]), left)
    assert left.length == 4


def test_context_overflow_and_failed_append_leave_old_cache() -> None:
    model = CausalTransformer(config()).eval()
    cache = KVCache(model.config, capacity=4)
    model.forward_cached(torch.tensor([[5, 6, 7]]), cache)
    old_layer = cache.layer(0)
    with pytest.raises(ModelError, match="capacity"):
        model.forward_cached(torch.tensor([[8, 9]]), cache)
    with pytest.raises(ModelError, match="vocabulary"):
        model.forward_cached(torch.tensor([[9999]]), cache)
    assert cache.length == 3 and cache.layer(0) is old_layer
    model.forward_cached(torch.tensor([[8]]), cache)
    assert cache.length == cache.capacity == 4


@pytest.mark.parametrize(
    "tokens",
    [
        torch.tensor([[0]]),
        torch.tensor([[5], [6]]),
        torch.tensor([5, 6]),
        torch.empty((1, 0), dtype=torch.long),
        torch.tensor([[5.0]]),
    ],
)
def test_invalid_cached_inputs(tokens: torch.Tensor) -> None:
    model = CausalTransformer(config()).eval()
    cache = KVCache(model.config)
    with pytest.raises(ModelError):
        model.forward_cached(tokens, cache)
    assert cache.length == 0


def test_training_mode_and_invalid_config_rejected_without_state_change() -> None:
    model = CausalTransformer(config())
    cache = KVCache(model.config)
    with pytest.raises(ModelError, match="evaluation mode"):
        model.forward_cached(torch.tensor([[5]]), cache)
    assert cache.length == 0
    model.eval()
    with pytest.raises(ModelError, match="different model"):
        model.forward_cached(torch.tensor([[5]]), KVCache(config(num_key_value_heads=1)))
    with pytest.raises(ModelError, match="capacity"):
        KVCache(model.config, capacity=11)
    assert not model.forward_cached(torch.tensor([[5]]), cache).requires_grad
    assert model.token_embedding.weight.requires_grad
