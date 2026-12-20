"""Collate next-token pairs into padded CPU tensors."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypedDict

import torch

from corvusai.core.errors import DataError
from corvusai.data.datasets.language_modeling_dataset import SequenceSample
from corvusai.tokenization.vocabulary import PAD_ID

IGNORE_INDEX = -100


class LanguageModelingBatch(TypedDict):
    input_ids: torch.Tensor
    labels: torch.Tensor
    attention_mask: torch.Tensor


@dataclass(frozen=True, slots=True)
class BatchCollator:
    sequence_length: int

    def __post_init__(self) -> None:
        if type(self.sequence_length) is not int or self.sequence_length < 1:
            raise DataError("Sequence length must be a positive integer")

    def __call__(self, samples: Sequence[SequenceSample]) -> LanguageModelingBatch:
        if not samples:
            raise DataError("Cannot collate an empty batch")
        size = (len(samples), self.sequence_length)
        inputs = torch.full(size, PAD_ID, dtype=torch.long, device="cpu")
        labels = torch.full(size, IGNORE_INDEX, dtype=torch.long, device="cpu")
        mask = torch.zeros(size, dtype=torch.bool, device="cpu")
        for index, sample in enumerate(samples):
            length = len(sample.input_ids)
            if (
                not 0 < length <= self.sequence_length
                or len(sample.labels) != length
                or any(
                    type(token) is not int or not PAD_ID < token < 2**63
                    for token in sample.input_ids + sample.labels
                )
                or sample.input_ids[1:] != sample.labels[:-1]
            ):
                raise DataError("Invalid next-token sample")
            inputs[index, :length] = torch.tensor(sample.input_ids, dtype=torch.long, device="cpu")
            labels[index, :length] = torch.tensor(sample.labels, dtype=torch.long, device="cpu")
            mask[index, :length] = True
        return {"input_ids": inputs, "labels": labels, "attention_mask": mask}
