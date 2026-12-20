"""Read explicitly configured local UTF-8 TXT and JSONL sources."""

from corvusai.core.errors import DataError
from corvusai.core.json_document import decode_json
from corvusai.data.configuration import SourceConfig
from corvusai.data.ingestion.provenance import content_sha256
from corvusai.data.records import Document, Provenance


def read_source(source: SourceConfig) -> tuple[Document, ...]:
    try:
        if not source.path.is_file():
            raise DataError(f"Source {source.id} is not a regular file")
        raw = source.path.read_bytes()
        content = raw.decode("utf-8")
    except (OSError, UnicodeError) as exc:
        raise DataError(f"Cannot read source {source.id}: {exc}") from exc

    digest = content_sha256(raw)

    def document(identifier: str, text: str) -> Document:
        try:
            identifier.encode("utf-8")
            text.encode("utf-8")
        except UnicodeError as exc:
            raise DataError(f"Source {source.id} contains invalid Unicode") from exc
        return Document(text, (Provenance(source.id, identifier, source.license, digest),))

    if source.format == "txt":
        return (document("document", content),)

    lines = content.split("\n")
    if lines[-1] == "":
        lines.pop()
    if not lines:
        raise DataError(f"Empty JSONL source: {source.id}")
    seen: set[str] = set()
    documents: list[Document] = []
    for line_number, line in enumerate(lines, 1):
        try:
            value = decode_json(line)
            if not isinstance(value, dict) or set(value) != {"id", "text"}:
                raise ValueError("Expected id and text fields")
            identifier, text = value["id"], value["text"]
            if not isinstance(identifier, str) or not identifier.strip():
                raise ValueError("Document ID must be a nonempty string")
            if not isinstance(text, str):
                raise ValueError("Document text must be a string")
            if identifier in seen:
                raise ValueError("Duplicate document ID")
            seen.add(identifier)
            documents.append(document(identifier, text))
        except (ValueError, RecursionError) as exc:
            raise DataError(
                f"Invalid JSONL in source {source.id}, line {line_number}: {exc}"
            ) from exc
    return tuple(documents)
