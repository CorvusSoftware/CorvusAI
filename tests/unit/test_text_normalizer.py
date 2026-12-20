import pytest

from corvusai.core.errors import DataError
from corvusai.data.preprocessing.deduplication import deduplicate_documents
from corvusai.data.preprocessing.text_normalizer import normalize_document
from corvusai.data.records import Document, Provenance


def document(text: str, identifier: str = "a") -> Document:
    return Document(text, (Provenance("s", identifier, "MIT", "0" * 64),))


def test_normalization_preserves_unicode() -> None:
    original = " École\r\n中文\r🙂\t  "
    normalized = normalize_document(document(original))
    assert normalized.text == " École\n中文\n🙂\t  "
    assert normalize_document(normalized) == normalized


@pytest.mark.parametrize("text", ["", " \n\t", "\ud800"])
def test_invalid_text(text: str) -> None:
    with pytest.raises(DataError):
        normalize_document(document(text))


def test_deduplication_is_order_independent() -> None:
    a = normalize_document(document("Hello\r\nworld", "a"))
    b = normalize_document(document("Hello\nworld", "b"))
    c = normalize_document(document("Different", "c"))
    result = deduplicate_documents([a, b, c])
    assert result == deduplicate_documents([c, b, a])
    assert len(result) == 2
    assert len(next(doc for doc in result if doc.text == a.text).provenance) == 2


def test_reject_unnormalized_or_repeated_identity() -> None:
    with pytest.raises(DataError):
        deduplicate_documents([document("a")])
    a = normalize_document(document("a"))
    with pytest.raises(DataError):
        deduplicate_documents([a, a])


def test_conflicting_source_provenance() -> None:
    a = normalize_document(document("one", "a"))
    b = normalize_document(Document("two", (Provenance("s", "b", "Apache-2.0", "0" * 64),)))
    with pytest.raises(DataError, match="Conflicting provenance"):
        deduplicate_documents([a, b])
