import pytest
import torch

from corvusai.core.errors import ModelError
from corvusai.models.components.rms_norm import RMSNorm


def test_rms_norm_math_and_gradients() -> None:
    norm = RMSNorm(3)
    x = torch.tensor([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]], requires_grad=True)
    reference = x.detach() / ((14 / 3 + norm.eps) ** 0.5)
    reference[1] = 0
    torch.testing.assert_close(norm(x), reference)
    norm(x).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert norm.weight.grad is not None and torch.isfinite(norm.weight.grad).all()
    assert norm.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("x", [torch.ones(()), torch.ones(4), torch.ones(3, dtype=torch.float64)])
def test_bad_normalization_input(x: torch.Tensor) -> None:
    with pytest.raises(ModelError):
        RMSNorm(3)(x)


def test_large_finite_values_do_not_overflow() -> None:
    norm = RMSNorm(2)
    x = torch.tensor([[2e20, 2e20], [1e30, -1e30]], requires_grad=True)
    actual = norm(x)
    torch.testing.assert_close(actual, torch.tensor([[1.0, 1.0], [1.0, -1.0]]))
    actual.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
