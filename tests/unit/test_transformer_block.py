import torch

from corvusai.models.components.attention_mask import build_attention_mask
from corvusai.models.configuration import ModelConfig
from corvusai.models.transformer.transformer_block import TransformerBlock


def test_block_pre_normalization_and_two_residuals() -> None:
    config = ModelConfig(
        hidden_size=16,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=24,
        num_layers=1,
    )
    block = TransformerBlock(config)
    x = torch.randn(1, 3, 16, requires_grad=True)
    _, mask = build_attention_mask(torch.tensor([[1, 5, 6]]))
    hidden = x + block.attention(block.attention_norm(x), mask)
    expected = hidden + block.feed_forward(block.feed_forward_norm(hidden))
    actual = block(x, mask)
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for parameter in block.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()

    with torch.no_grad():
        for parameter in block.parameters():
            if parameter.ndim == 2:
                parameter.zero_()
    assert torch.equal(block(x, mask), x)
