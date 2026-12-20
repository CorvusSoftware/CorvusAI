"""Deduplicate normalized text while retaining every source reference."""

from collections.abc import Iterable
from dataclasses import replace

from corvusai.core.errors import DataError
from corvusai.data.ingestion.provenance import content_sha256
from corvusai.data.records import Document


def deduplicate_documents(documents: Iterable[Document]) -> tuple[Document, ...]:
    unique: dict[str, Document] = {}
    seen_ids: set[tuple[str, str]] = set()
    for doc in documents:
        if not doc.provenance or content_sha256(doc.text.encode()) != doc.text_sha256:
            raise DataError("Expected normalized document with provenance and content hash")
        for item in doc.provenance:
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
