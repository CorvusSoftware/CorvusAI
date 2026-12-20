"""Document-bounded next-token examples for the future causal model."""

from collections.abc import Iterable
from dataclasses import dataclass

from torch.utils.data import Dataset

from corvusai.core.errors import DataError
from corvusai.data.records import Document
from corvusai.tokenization.bpe_tokenizer import BPETokenizer


@dataclass(frozen=True, slots=True)
class SequenceSample:
    input_ids: tuple[int, ...]
    labels: tuple[int, ...]


class LanguageModelingDataset(Dataset[SequenceSample]):
    """Produce adjacent token pairs once, without crossing document boundaries."""

    def __init__(
        self, documents: Iterable[Document], tokenizer: BPETokenizer, sequence_length: int
    ) -> None:
        if type(sequence_length) is not int or sequence_length < 1:
            raise DataError("Sequence length must be a positive integer")
        self.sequence_length = sequence_length
        self._samples: list[SequenceSample] = []
        for doc in documents:
            if not isinstance(doc.text, str) or not doc.text.strip():
                raise DataError("Dataset documents must contain nonempty text")
            tokens = tokenizer.encode(doc.text, add_bos=True, add_eos=True)
            for start in range(0, len(tokens) - 1, sequence_length):
                window = tokens[start : start + sequence_length + 1]
                self._samples.append(SequenceSample(tuple(window[:-1]), tuple(window[1:])))
        if not self._samples:
            raise DataError("Dataset must contain at least one document")

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int) -> SequenceSample:
        return self._samples[index]
