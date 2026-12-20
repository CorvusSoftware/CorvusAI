import pytest

from corvusai.core.errors import DataError
from corvusai.data.datasets.dataset_split import split_documents
from corvusai.data.preprocessing.text_normalizer import normalize_document
from corvusai.data.records import Document, Provenance


def documents(n: int) -> list[Document]:
    return [
        normalize_document(Document(f"text {i}", (Provenance("s", str(i), "MIT", "0" * 64),)))
        for i in range(n)
    ]


def test_reproducibility_and_exact_ratios() -> None:
    docs = documents(100)
    split = split_documents(docs)
    assert split == split_documents(reversed(docs))
    assert split != split_documents(docs, seed=43)
    assert [len(split.train), len(split.validation), len(split.test)] == [90, 5, 5]
    assert set(split.train + split.validation + split.test) == set(docs)


@pytest.mark.parametrize("count", [3, 4, 5, 10, 19, 101])
def test_small_and_rounded_splits(count: int) -> None:
    split = split_documents(documents(count))
    assert all((split.train, split.validation, split.test))
    assert len(set(split.train + split.validation + split.test)) == count


def test_invalid_split_inputs() -> None:
    with pytest.raises(DataError):
        split_documents(documents(2))
    with pytest.raises(DataError):
        split_documents(documents(3) * 2)


def test_conflicting_document_identity() -> None:
    docs = documents(3)
    docs.append(normalize_document(Document("new text", docs[0].provenance)))
    with pytest.raises(DataError, match="Duplicate source/document"):
        split_documents(docs)
