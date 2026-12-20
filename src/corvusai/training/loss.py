"""Token-summed next-token loss without padding or a second label shift."""

import torch
from torch.nn import functional as F

from corvusai.core.errors import TrainingError
from corvusai.data.datasets.batch_collator import IGNORE_INDEX


def token_loss(logits: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, int]:
    if (
        logits.ndim != 3
        or labels.shape != logits.shape[:-1]
        or logits.dtype != torch.float32
        or labels.dtype != torch.long
        or logits.device.type != "cpu"
        or labels.device.type != "cpu"
        or not logits.numel()
        or not bool(torch.isfinite(logits).all())
    ):
        raise TrainingError("Invalid or nonfinite CPU FP32 logits or labels")
    valid = labels != IGNORE_INDEX
    count = int(valid.sum().item())
    if not count or bool(((labels[valid] < 0) | (labels[valid] >= logits.shape[-1])).any()):
        raise TrainingError("Expected valid next-token labels within vocabulary")
    total = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        labels.reshape(-1),
        ignore_index=IGNORE_INDEX,
        reduction="sum",
    )
    if not bool(torch.isfinite(total)):
        raise TrainingError("Nonfinite token loss")
    return total, count
