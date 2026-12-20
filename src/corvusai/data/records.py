"""Immutable documents with original source provenance."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True, order=True)
class Provenance:
    source_id: str
    document_id: str
    license: str
    source_sha256: str


@dataclass(frozen=True, slots=True)
class Document:
    text: str
    provenance: tuple[Provenance, ...]
    # Empty until normalization, which hashes the normalized UTF-8 bytes.
    text_sha256: str = ""
