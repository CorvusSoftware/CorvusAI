"""Normalize line endings without changing linguistic content."""

from dataclasses import replace

from corvusai.core.errors import DataError
from corvusai.data.ingestion.provenance import content_sha256
from corvusai.data.records import Document


def normalize_document(document: Document) -> Document:
    text = document.text.replace("\r\n", "\n").replace("\r", "\n")
    if not text.strip():
        raise DataError("Document must contain non-whitespace text")
    try:
        digest = content_sha256(text.encode("utf-8"))
    except UnicodeError as exc:
        raise DataError("Document contains invalid Unicode") from exc
    return replace(document, text=text, text_sha256=digest)
