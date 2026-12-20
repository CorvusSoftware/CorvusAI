import pytest
import torch

from corvusai.core.errors import DataError
from corvusai.data.datasets.batch_iterator import BatchIterator
from corvusai.data.datasets.language_modeling_dataset import LanguageModelingDataset
from corvusai.data.records import Document
from corvusai.tokenization.bpe_tokenizer import BPETokenizer
from corvusai.tokenization.vocabulary import Vocabulary


def dataset() -> LanguageModelingDataset:
    return LanguageModelingDataset(
        [Document(f"Example {i}", (), "") for i in range(5)],
        BPETokenizer(Vocabulary(()), 260),
        32,
    )


def test_order_resume_and_short_final_batch() -> None:
    data = dataset()
    iterator = BatchIterator(data, 2, 42)
    assert iterator.next_batch()["input_ids"].shape[0] == 2
    resumed = BatchIterator(data, 2, 42, epoch=iterator.epoch, offset=iterator.offset)
    for _ in range(8):
        a = iterator.next_batch()
        b = resumed.next_batch()
        assert all(torch.equal(a[key], b[key]) for key in a)
        assert (iterator.epoch, iterator.offset) == (resumed.epoch, resumed.offset)
    first = BatchIterator(data, 2, 42)
    sizes = [first.next_batch()["input_ids"].shape[0] for _ in range(3)]
    assert sizes == [2, 2, 1]
    assert (first.epoch, first.offset) == (1, 0)
    with pytest.raises(DataError):
        BatchIterator(data, 2, 42, offset=len(data))
