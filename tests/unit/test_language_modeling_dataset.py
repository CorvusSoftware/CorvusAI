import pytest
import torch
from torch.utils.data import DataLoader

from corvusai.core.errors import DataError
from corvusai.data.datasets.batch_collator import BatchCollator
from corvusai.data.datasets.language_modeling_dataset import LanguageModelingDataset, SequenceSample
from corvusai.data.records import Document
from corvusai.tokenization.bpe_tokenizer import BPETokenizer


@pytest.mark.parametrize("length", [1, 2, 4, 20])
def test_all_transitions_once_per_document(length: int) -> None:
    tokenizer = BPETokenizer()
    texts = ["abcde", "é"]
    dataset = LanguageModelingDataset([Document(text, ()) for text in texts], tokenizer, length)
    observed = [
        pair
        for index in range(len(dataset))
        for pair in zip(dataset[index].input_ids, dataset[index].labels, strict=True)
    ]
    expected = []
    for text in texts:
        ids = tokenizer.encode(text, add_bos=True, add_eos=True)
        expected.extend(zip(ids, ids[1:], strict=False))
    assert observed == expected


def test_real_dataloader_and_padding() -> None:
    ds = LanguageModelingDataset([Document("abc", ()), Document("x", ())], BPETokenizer(), 4)
    batch = next(iter(DataLoader(ds, batch_size=2, collate_fn=BatchCollator(4))))
    assert batch["input_ids"].shape == (2, 4)
    assert batch["labels"].dtype == torch.long
    assert batch["attention_mask"].dtype == torch.bool
    assert batch["input_ids"].tolist() == [[1, 101, 102, 103], [1, 124, 0, 0]]
    assert batch["labels"].tolist() == [[101, 102, 103, 2], [124, 2, -100, -100]]
    assert batch["attention_mask"].tolist() == [[True] * 4, [True, True, False, False]]


@pytest.mark.parametrize(
    "samples",
    [
        [],
        [SequenceSample((1,), ())],
        [SequenceSample((1, 2), (3, 4))],
        [SequenceSample((0,), (2,))],
        [SequenceSample((2**64,), (2,))],
        [SequenceSample((1, 2, 3), (2, 3, 4))],
    ],
)
def test_bad_samples(samples: list[SequenceSample]) -> None:
    with pytest.raises(DataError):
        BatchCollator(2)(samples)


def test_bad_dataset() -> None:
    with pytest.raises(DataError):
        LanguageModelingDataset([], BPETokenizer(), 4)
    with pytest.raises(DataError):
        LanguageModelingDataset([Document("a", ())], BPETokenizer(), 0)
