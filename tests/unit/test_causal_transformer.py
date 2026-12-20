from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from corvusai.core.errors import ModelError
from corvusai.models.configuration import ModelConfig
from corvusai.models.transformer.causal_transformer import CausalTransformer

CONFIG = ModelConfig(
    vocab_size=260,
    hidden_size=16,
    num_attention_heads=4,
    num_key_value_heads=2,
    intermediate_size=24,
    num_layers=2,
    max_sequence_length=8,
)


def test_reference_model_count_and_weight_sharing() -> None:
    config = ModelConfig()
    model = CausalTransformer(config)
    assert model.parameter_count() == config.expected_parameter_count() == 11_405_568
    assert model.token_embedding.weight is model.lm_head.weight
    assert len(model.blocks) == 4
    assert model.blocks[0].attention.q_proj.weight is not model.blocks[1].attention.q_proj.weight
    logits = model(torch.tensor([[1, 4]]))
    assert logits.shape == (1, 2, 32768)
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize("tie", [True, False])
def test_configurable_weight_sharing(tie: bool) -> None:
    config = replace(CONFIG, tie_word_embeddings=tie)
    model = CausalTransformer(config)
    assert (model.token_embedding.weight is model.lm_head.weight) == tie
    assert model.parameter_count() == config.expected_parameter_count()


def test_reproducibility_and_cpu_fp32_defaults() -> None:
    state = torch.random.get_rng_state().clone()
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        a = CausalTransformer(CONFIG)
        b = CausalTransformer(CONFIG)
        c = CausalTransformer(replace(CONFIG, seed=43))
    finally:
        torch.set_default_dtype(previous_dtype)
    assert torch.equal(state, torch.random.get_rng_state())
    assert all(
        torch.equal(left, right) for left, right in zip(a.parameters(), b.parameters(), strict=True)
    )
    assert not torch.equal(a.token_embedding.weight, c.token_embedding.weight)
    assert all(p.dtype == torch.float32 and p.device.type == "cpu" for p in a.parameters())
    assert torch.equal(a(torch.tensor([[1, 5]])), b(torch.tensor([[1, 5]])))


def test_causality_and_padding_invariance() -> None:
    model = CausalTransformer(CONFIG).eval()
    first = torch.tensor([[1, 4, 5, 6, 7]])
    second = torch.tensor([[1, 4, 5, 99, 100]])
    padded = torch.tensor([[1, 4, 5, 0, 0], [1, 7, 8, 9, 10]])
    with torch.no_grad():
        a = model(first)
        b = model(second)
        explicit = model(padded, padded != 0)
        implicit = model(padded)
        shorter = model(torch.tensor([[1, 4, 5]]))
    torch.testing.assert_close(a[:, :3], b[:, :3], rtol=1e-5, atol=1e-6)
    assert not torch.allclose(a[:, 3:], b[:, 3:])
    torch.testing.assert_close(explicit[0, :3], shorter[0], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(explicit, implicit)
    assert torch.count_nonzero(explicit[0, 3:]) == 0
    assert torch.isfinite(explicit).all()


def test_gradients_without_optimization() -> None:
    model = CausalTransformer(CONFIG)
    before = [p.detach().clone() for p in model.parameters()]
    ids = torch.tensor([[1, 4, 5, 6], [1, 7, 8, 0]])
    labels = torch.tensor([[4, 5, 6, 2], [7, 8, 2, -100]])
    logits = model(ids)
    loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=-100)
    assert torch.isfinite(loss)
    loss.backward()
    for parameter, original in zip(model.parameters(), before, strict=True):
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0
        assert torch.equal(parameter, original)


@pytest.mark.parametrize(
    "ids",
    [
        torch.tensor([1, 4]),
        torch.ones(1, 9, dtype=torch.long),
        torch.ones(1, 2, dtype=torch.int32),
        torch.tensor([[1, 260]]),
        torch.tensor([[1, -1]]),
        torch.tensor([[0, 0]]),
        torch.empty(1, 0, dtype=torch.long),
    ],
)
def test_invalid_model_input(ids: torch.Tensor) -> None:
    with pytest.raises(ModelError):
        CausalTransformer(CONFIG)(ids)


def test_invalid_mask_and_model_dtype() -> None:
    model = CausalTransformer(CONFIG)
    with pytest.raises(ModelError):
        model(torch.tensor([[1, 0]]), torch.tensor([[True, True]]))
    with pytest.raises(ModelError):
        model.double()(torch.tensor([[1, 4]]))
