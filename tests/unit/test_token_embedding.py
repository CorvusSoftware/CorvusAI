from dataclasses import replace

import pytest
import torch

from corvusai.core.errors import ModelError
from corvusai.models.components.token_embedding import TokenEmbedding
from corvusai.models.configuration import ModelConfig
from corvusai.models.initialization import seeded_cpu_initialization


def test_embedding_and_seed() -> None:
    config = ModelConfig(vocab_size=260, hidden_size=16, num_attention_heads=4)
    state = torch.random.get_rng_state().clone()
    embedding = TokenEmbedding(config)
    same = TokenEmbedding(config)
    other = TokenEmbedding(replace(config, seed=43))
    assert torch.equal(state, torch.random.get_rng_state())
    assert torch.equal(embedding.weight, same.weight)
    assert not torch.equal(embedding.weight, other.weight)
    ids = torch.tensor([[0, 1, 259], [2, 4, 5]])
    output = embedding(ids)
    assert output.shape == (2, 3, 16)
    assert output.dtype == torch.float32
    assert torch.equal(output[0, 2], embedding.weight[259])
    output.sum().backward()
    assert embedding.weight.grad is not None
    assert torch.isfinite(embedding.weight.grad).all()


def test_rng_context_restores_state_even_on_failure() -> None:
    initial = torch.random.get_rng_state().clone()
    with seeded_cpu_initialization(42):
        first = torch.rand(3)
    with pytest.raises(RuntimeError), seeded_cpu_initialization(42):
        assert torch.equal(first, torch.rand(3))
        raise RuntimeError("test")
    assert torch.equal(initial, torch.random.get_rng_state())


@pytest.mark.parametrize(
    "ids",
    [
        torch.tensor([1]),
        torch.empty((0, 2), dtype=torch.long),
        torch.tensor([[1.0]]),
        torch.tensor([[-1]]),
        torch.tensor([[260]]),
    ],
)
def test_bad_token_ids(ids: torch.Tensor) -> None:
    embedding = TokenEmbedding(ModelConfig(vocab_size=260))
    with pytest.raises(ModelError):
        embedding(ids)
