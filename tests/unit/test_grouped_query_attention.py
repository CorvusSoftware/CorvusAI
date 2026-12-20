from dataclasses import replace

import pytest
import torch

from corvusai.core.errors import ModelError
from corvusai.models.components.attention_mask import build_attention_mask
from corvusai.models.components.grouped_query_attention import GroupedQueryAttention
from corvusai.models.configuration import ModelConfig
from corvusai.models.initialization import seeded_cpu_initialization

CONFIG = ModelConfig(
    vocab_size=260,
    hidden_size=16,
    num_attention_heads=4,
    num_key_value_heads=2,
    intermediate_size=24,
    num_layers=1,
)


@pytest.mark.parametrize("kv_heads", [1, 2, 4])
def test_sdpa_matches_explicit_attention(kv_heads: int) -> None:
    config = replace(CONFIG, num_key_value_heads=kv_heads)
    with seeded_cpu_initialization(42):
        attention = GroupedQueryAttention(config)
        x = torch.randn(2, 3, 16, requires_grad=True)
    _, mask = build_attention_mask(torch.tensor([[1, 4, 0], [1, 5, 6]]))
    q = attention.q_proj(x).reshape(2, 3, 4, 4).transpose(1, 2)
    k = attention.k_proj(x).reshape(2, 3, kv_heads, 4).transpose(1, 2)
    v = attention.v_proj(x).reshape(2, 3, kv_heads, 4).transpose(1, 2)
    q, k = attention.rotary(q, k)
    results = []
    for head in range(4):
        group = head // (4 // kv_heads)
        scores = q[:, head] @ k[:, group].transpose(-1, -2) / 2.0
        weights = scores.masked_fill(~mask[:, 0], float("-inf")).softmax(dim=-1)
        results.append(weights @ v[:, group])
    reference = attention.out_proj(torch.stack(results, dim=2).reshape(2, 3, 16))
    actual = attention(x, mask)
    torch.testing.assert_close(actual, reference, rtol=1e-5, atol=1e-6)
    actual.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for parameter in attention.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()


def test_eval_disables_attention_dropout() -> None:
    attention = GroupedQueryAttention(replace(CONFIG, attention_dropout=0.5)).eval()
    x = torch.ones(1, 2, 16)
    _, mask = build_attention_mask(torch.tensor([[1, 4]]))
    state = torch.random.get_rng_state().clone()
    assert torch.equal(attention(x, mask), attention(x, mask))
    assert torch.equal(state, torch.random.get_rng_state())


def test_attention_invalid_inputs() -> None:
    attention = GroupedQueryAttention(CONFIG)
    with pytest.raises(ModelError):
        attention(torch.zeros(1, 2, 16), torch.zeros(1, 1, 2, 2, dtype=torch.bool))
    with pytest.raises(ModelError):
        attention(torch.zeros(1, 2, 8), torch.ones(1, 1, 2, 2, dtype=torch.bool))
