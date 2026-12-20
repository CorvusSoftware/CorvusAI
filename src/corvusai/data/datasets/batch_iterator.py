"""A deterministic document-window iterator with an explicit next-sample cursor."""

import torch

from corvusai.core.errors import DataError
from corvusai.data.datasets.batch_collator import BatchCollator, LanguageModelingBatch
from corvusai.data.datasets.language_modeling_dataset import LanguageModelingDataset


class BatchIterator:
    def __init__(
        self,
        dataset: LanguageModelingDataset,
        batch_size: int,
        seed: int,
        *,
        epoch: int = 0,
        offset: int = 0,
    ) -> None:
        if (
            type(batch_size) is not int
            or batch_size < 1
            or type(seed) is not int
            or not 0 <= seed < 2**64
            or type(epoch) is not int
            or epoch < 0
            or type(offset) is not int
            or not 0 <= offset < len(dataset)
        ):
            raise DataError("Invalid batch size, seed or dataset cursor")
        self.dataset = dataset
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = epoch
        self.offset = offset
        self.collator = BatchCollator(dataset.sequence_length)
        self._order = self._permutation()

    def _permutation(self) -> list[int]:
        generator = torch.Generator(device="cpu").manual_seed((self.seed + self.epoch) % 2**64)
        return torch.randperm(len(self.dataset), generator=generator, device="cpu").tolist()

    def next_batch(self) -> LanguageModelingBatch:
        end = min(self.offset + self.batch_size, len(self.dataset))
        batch = self.collator([self.dataset[i] for i in self._order[self.offset : end]])
        self.offset = end
        if self.offset == len(self.dataset):
            self.epoch += 1
            self.offset = 0
            self._order = self._permutation()
        return batch
