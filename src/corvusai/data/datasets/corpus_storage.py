"""Prepare and persist local, integrity-checked JSONL corpus splits."""

import json
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

from corvusai.core.errors import DataError
from corvusai.core.json_document import decode_json
from corvusai.data.configuration import DataConfig
from corvusai.data.datasets.dataset_split import CorpusSplits, split_documents
from corvusai.data.ingestion.provenance import content_sha256, is_sha256
from corvusai.data.ingestion.source_reader import read_source
from corvusai.data.preprocessing.deduplication import deduplicate_documents
from corvusai.data.preprocessing.text_normalizer import normalize_document
from corvusai.data.records import Document, Provenance

SplitName = Literal["train", "validation", "test"]
_SPLITS = ("train", "validation", "test")


def prepare_corpus(config: DataConfig) -> CorpusSplits:
    documents = (
        normalize_document(document)
        for source in config.sources
        for document in read_source(source)
    )
    return split_documents(deduplicate_documents(documents), config.split, config.seed)


def _json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()


def _parse_document(value: Any) -> Document:
    if not isinstance(value, dict) or set(value) != {"text", "text_sha256", "provenance"}:
        raise DataError("Invalid persisted document fields")
    text, digest, entries = value["text"], value["text_sha256"], value["provenance"]
    if (
        not isinstance(text, str)
        or not text.strip()
        or "\r" in text
        or not is_sha256(digest)
        or content_sha256(text.encode()) != digest
        or not isinstance(entries, (list, tuple))
        or not entries
    ):
        raise DataError("Invalid persisted document content or fingerprint")
    provenance = []
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {
            "source_id",
            "document_id",
            "license",
            "source_sha256",
        }:
            raise DataError("Invalid document provenance fields")
        if not all(
            isinstance(entry[key], str) and entry[key].strip()
            for key in ("source_id", "document_id", "license")
        ) or not is_sha256(entry["source_sha256"]):
            raise DataError("Invalid document provenance values")
        for key in ("source_id", "document_id", "license"):
            entry[key].encode("utf-8")
        provenance.append(Provenance(**entry))
    return Document(text, tuple(provenance), digest)


def save_corpus(splits: CorpusSplits, output: str | Path) -> None:
    """Create a new corpus directory only; the manifest is written last."""
    path = Path(output)
    records = splits.train + splits.validation + splits.test
    try:
        # Validate before creating output; reject duplicate text and identity across splits.
        checked = tuple(_parse_document(asdict(doc)) for doc in records)
        if len(deduplicate_documents(checked)) != len(checked):
            raise DataError("Duplicate document across corpus splits")
        if not all(getattr(splits, name) for name in _SPLITS):
            raise DataError("All corpus splits must be nonempty")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.mkdir()
    except (OSError, ValueError) as exc:
        raise DataError(f"Cannot create corpus: {exc}") from exc
    entries: dict[str, dict[str, int | str]] = {}
    try:
        for name in _SPLITS:
            docs = getattr(splits, name)
            raw = b"".join(_json_bytes(asdict(doc)) for doc in docs)
            with (path / f"{name}.jsonl").open("xb") as file:
                file.write(raw)
            entries[name] = {"count": len(docs), "sha256": content_sha256(raw)}
        with (path / "manifest.json").open("xb") as file:
            file.write(_json_bytes({"schema_version": 1, "splits": entries}))
    except (OSError, ValueError) as exc:
        shutil.rmtree(path)
        raise DataError(f"Cannot write corpus: {exc}") from exc


def load_corpus_split(directory: str | Path, name: SplitName) -> tuple[Document, ...]:
    """Read only the requested split and verify its integrity."""
    if name not in _SPLITS:
        raise DataError("Unknown corpus split")
    path = Path(directory)
    try:
        manifest = decode_json((path / "manifest.json").read_bytes())
        if (
            not isinstance(manifest, dict)
            or set(manifest) != {"schema_version", "splits"}
            or type(manifest["schema_version"]) is not int
            or manifest["schema_version"] != 1
            or not isinstance(manifest["splits"], dict)
            or set(manifest["splits"]) != set(_SPLITS)
        ):
            raise DataError("Invalid corpus manifest schema")
        for entry in manifest["splits"].values():
            if (
                not isinstance(entry, dict)
                or set(entry) != {"count", "sha256"}
                or type(entry["count"]) is not int
                or entry["count"] < 1
                or not is_sha256(entry["sha256"])
            ):
                raise DataError("Invalid corpus manifest entry")
        entry = manifest["splits"][name]
        raw = (path / f"{name}.jsonl").read_bytes()
        if content_sha256(raw) != entry["sha256"]:
            raise DataError(f"Corpus integrity check failed for {name}")
        docs = tuple(_parse_document(decode_json(line)) for line in raw.split(b"\n")[:-1])
        if not raw.endswith(b"\n") or len(docs) != entry["count"]:
            raise DataError("Corpus record count or format mismatch")
        if len(deduplicate_documents(docs)) != len(docs):
            raise DataError("Duplicate persisted documents")
        return docs
    except (OSError, ValueError, RecursionError) as exc:
        raise DataError(f"Cannot load corpus split {name}: {exc}") from exc
