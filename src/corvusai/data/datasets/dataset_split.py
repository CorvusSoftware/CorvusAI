"""Deterministic document-level corpus partitioning."""

from collections.abc import Iterable
from dataclasses import dataclass
from hashlib import sha256

from corvusai.core.errors import DataError
from corvusai.data.configuration import SplitConfig
from corvusai.data.preprocessing.deduplication import deduplicate_documents
from corvusai.data.records import Document


@dataclass(frozen=True, slots=True)
class CorpusSplits:
    train: tuple[Document, ...]
    validation: tuple[Document, ...]
    test: tuple[Document, ...]


def split_documents(
    documents: Iterable[Document], split: SplitConfig | None = None, seed: int = 42
) -> CorpusSplits:
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise DataError("Seed must be an unsigned 64-bit integer")
    docs = tuple(documents)
    checked = deduplicate_documents(docs)
    if len(docs) < 3 or len(checked) != len(docs):
        raise DataError("At least three unique normalized documents are required")

    prefix = seed.to_bytes(8, "big")
    ordered = sorted(
        checked,
        key=lambda doc: (sha256(prefix + bytes.fromhex(doc.text_sha256)).digest(), doc.text_sha256),
    )
    split = split if split is not None else SplitConfig()
    weights = (split.train, split.validation, split.test)
    products = [len(docs) * value for value in weights]
    counts = [value // 100 for value in products]
    # Largest remainder with stable split-order tie breaking.
    for index in sorted(range(3), key=lambda i: (-(products[i] % 100), i))[
        : len(docs) - sum(counts)
    ]:
        counts[index] += 1
    # Reserve one document for each split when percentages round to zero.
    for index in range(3):
        if counts[index] == 0:
            donor = max(range(3), key=lambda i: (counts[i], -i))
            counts[donor] -= 1
            counts[index] += 1
    train_end = counts[0]
    validation_end = train_end + counts[1]
    return CorpusSplits(
        tuple(ordered[:train_end]),
        tuple(ordered[train_end:validation_end]),
        tuple(ordered[validation_end:]),
    )
