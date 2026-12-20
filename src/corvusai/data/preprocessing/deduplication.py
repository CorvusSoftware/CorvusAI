"""Deduplicate normalized text while retaining every source reference."""

from collections.abc import Iterable
from dataclasses import replace

from corvusai.core.errors import DataError
from corvusai.data.ingestion.provenance import content_sha256, is_sha256
from corvusai.data.records import Document, Provenance


def deduplicate_documents(documents: Iterable[Document]) -> tuple[Document, ...]:
    unique: dict[str, Document] = {}
    seen_ids: set[tuple[str, str]] = set()
    sources: dict[str, tuple[str, str]] = {}
    for doc in documents:
        try:
            valid = (
                isinstance(doc.text, str)
                and bool(doc.text.strip())
                and "\r" not in doc.text
                and content_sha256(doc.text.encode()) == doc.text_sha256
            )
        except UnicodeError as exc:
            raise DataError("Invalid document Unicode") from exc
        if not doc.provenance or not valid:
            raise DataError("Expected normalized document with provenance and content hash")
        for item in doc.provenance:
            if (
                not isinstance(item, Provenance)
                or not all(
                    isinstance(value, str) and value.strip()
                    for value in (item.source_id, item.document_id, item.license)
                )
                or not is_sha256(item.source_sha256)
            ):
                raise DataError("Invalid document provenance")
            metadata = (item.license, item.source_sha256)
            if sources.setdefault(item.source_id, metadata) != metadata:
                raise DataError("Conflicting provenance for source ID")
            key = (item.source_id, item.document_id)
            if key in seen_ids:
                raise DataError("Duplicate source/document identity")
            seen_ids.add(key)
        previous = unique.get(doc.text_sha256)
        if previous is not None and previous.text != doc.text:
            raise DataError("Document fingerprint collision")
        provenance = doc.provenance if previous is None else previous.provenance + doc.provenance
        unique[doc.text_sha256] = replace(doc, provenance=tuple(sorted(provenance)))
    return tuple(unique[key] for key in sorted(unique))
