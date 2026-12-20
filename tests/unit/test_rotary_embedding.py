import math

import pytest
import torch

from corvusai.core.errors import ModelError
from corvusai.models.components.rotary_embedding import RotaryEmbedding


def test_rope_reference_and_norms() -> None:
    q = torch.tensor([[[[1.0, 0.0, 1.0, 0.0], [1.0, 0.0, 1.0, 0.0]]]], requires_grad=True)
    k = q.detach().clone().repeat(1, 2, 1, 1)
    qr, kr = RotaryEmbedding(4)(q, k)
    torch.testing.assert_close(qr[0, 0, 0], q[0, 0, 0])
    torch.testing.assert_close(
        qr[0, 0, 1],
        torch.tensor(
            [
                math.cos(1),
                math.sin(1),
                math.cos(0.01),
                math.sin(0.01),
            ]
        ),
    )
    torch.testing.assert_close(kr.norm(dim=-1), k.norm(dim=-1))
    qr.sum().backward()
    assert q.grad is not None and torch.isfinite(q.grad).all()


def test_bad_rope_shape() -> None:
    rope = RotaryEmbedding(4)
    with pytest.raises(ModelError):
        RotaryEmbedding(3)
    with pytest.raises(ModelError):
        rope(torch.ones(1, 2, 3, 4), torch.ones(1, 1, 4, 4))
    with pytest.raises(ModelError):
        rope(torch.ones(1, 2, 3, 4, dtype=torch.float64), torch.ones(1, 1, 3, 4))
