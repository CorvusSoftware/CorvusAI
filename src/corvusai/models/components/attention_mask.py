"""Combine causal and right-padding validity masks."""

import torch

from corvusai.core.errors import ModelError
from corvusai.tokenization.vocabulary import PAD_ID


def build_attention_mask(
    input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return token validity and an SDPA mask where True permits attention."""
    if input_ids.ndim != 2 or not input_ids.numel() or input_ids.dtype != torch.long:
        raise ModelError("Expected nonempty rank-two long token IDs")
    valid = input_ids != PAD_ID
    if attention_mask is not None:
        if (
            attention_mask.shape != input_ids.shape
            or attention_mask.dtype != torch.bool
            or attention_mask.device != input_ids.device
            or not torch.equal(attention_mask, valid)
        ):
            raise ModelError("Attention mask must match non-PAD token positions")
    if not bool(valid[:, 0].all()) or bool((~valid[:, :-1] & valid[:, 1:]).any()):
        raise ModelError("Sequences must contain non-PAD tokens followed only by right padding")
    length = input_ids.shape[1]
    causal = torch.ones((length, length), dtype=torch.bool, device=input_ids.device).tril()
    # Mask keys, not padded queries: every row has at least one valid causal key.
    # The model zeroes final logits for padded queries.
    return valid, causal[None, None, :, :] & valid[:, None, None, :]


def build_cached_attention_mask(length: int, offset: int) -> torch.Tensor:
    """Allow absolute key positions no later than their query position."""
    if type(length) is not int or length < 1 or type(offset) is not int or offset < 0:
        raise ModelError("Invalid cached attention positions")
    queries = torch.arange(offset, offset + length, device="cpu")
    keys = torch.arange(offset + length, device="cpu")
    return (keys[None, :] <= queries[:, None])[None, None, :, :]
