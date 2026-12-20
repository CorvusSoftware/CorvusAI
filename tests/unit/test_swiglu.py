import pytest
import torch

from corvusai.core.errors import ModelError
from corvusai.models.components.swiglu import SwiGLU
from corvusai.models.configuration import ModelConfig


def test_swiglu_matches_reference() -> None:
    config = ModelConfig(
        hidden_size=8, num_attention_heads=2, num_key_value_heads=1, intermediate_size=12
    )
    layer = SwiGLU(config)
    x = torch.randn(2, 3, 8, requires_grad=True)
    gate = x @ layer.gate_proj.weight.T
    reference = ((gate * gate.sigmoid()) * (x @ layer.up_proj.weight.T)) @ layer.down_proj.weight.T
    actual = layer(x)
    torch.testing.assert_close(actual, reference)
    assert actual.shape == x.shape
    actual.sum().backward()
    for parameter in layer.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()


def test_swiglu_bad_input() -> None:
    layer = SwiGLU(ModelConfig())
    with pytest.raises(ModelError):
        layer(torch.zeros(2, 3, 255))
