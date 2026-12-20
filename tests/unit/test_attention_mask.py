import pytest
import torch

from corvusai.core.errors import ModelError
from corvusai.models.components.attention_mask import build_attention_mask


def test_causal_and_padding_mask() -> None:
    ids = torch.tensor([[1, 7, 0], [1, 5, 6]])
    valid, allowed = build_attention_mask(ids)
    assert valid.tolist() == [[True, True, False], [True, True, True]]
    assert allowed.shape == (2, 1, 3, 3)
    assert allowed[0, 0].tolist() == [
        [True, False, False],
        [True, True, False],
        [True, True, False],
    ]
    assert allowed[1, 0].tolist() == [[True, False, False], [True, True, False], [True, True, True]]
    explicit_valid, explicit_allowed = build_attention_mask(ids, valid)
    assert torch.equal(explicit_valid, valid)
    assert torch.equal(explicit_allowed, allowed)


@pytest.mark.parametrize(
    ("ids", "mask"),
    [
        (torch.tensor([[0, 0]]), None),
        (torch.tensor([[0, 1]]), None),
        (torch.tensor([[1, 0, 2]]), None),
        (torch.tensor([1]), None),
        (torch.tensor([[1.0]]), None),
        (torch.tensor([[1, 0]]), torch.tensor([[True, True]])),
        (torch.tensor([[1, 0]]), torch.tensor([[1, 0]])),
        (torch.tensor([[1, 0]]), torch.tensor([True, False])),
    ],
)
def test_bad_mask(ids: torch.Tensor, mask: torch.Tensor | None) -> None:
    with pytest.raises(ModelError):
        build_attention_mask(ids, mask)
