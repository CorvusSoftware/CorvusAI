import math

import pytest
import torch

from corvusai.core.errors import TrainingError
from corvusai.evaluation.metrics import summarize_loss
from corvusai.training.loss import token_loss


def test_loss_is_token_sum_and_padding_has_no_gradient() -> None:
    logits = torch.zeros(1, 3, 4, requires_grad=True)
    total, tokens = token_loss(logits, torch.tensor([[2, 1, -100]]))
    assert tokens == 2
    assert total.item() == pytest.approx(2 * math.log(4))
    total.backward()
    assert logits.grad is not None
    assert not logits.grad[0, 2].any()
    assert summarize_loss(total.item(), tokens).perplexity == pytest.approx(4)


@pytest.mark.parametrize(
    "labels",
    [
        [[-100, -100]],
        [[4, 0]],
        [[-1, 1]],
    ],
)
def test_bad_labels(labels: list) -> None:
    with pytest.raises(TrainingError):
        token_loss(torch.zeros(1, 2, 4), torch.tensor(labels))


def test_nonfinite_loss() -> None:
    with pytest.raises(TrainingError):
        token_loss(torch.full((1, 1, 4), float("nan")), torch.tensor([[1]]))
    with pytest.raises(TrainingError):
        summarize_loss(1000, 1)
