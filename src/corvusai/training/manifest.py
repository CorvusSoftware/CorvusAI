"""Verify source integrity and return the documents admitted to each split."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from corvusai.training.prepare import (
    _ALLOWED_LICENSES,
    _SECRET_PATTERNS,
    _general_documents,
    _general_fingerprints,
    _normalized_digest,
    _relative_path,
    _validate_formats,
)

Document = tuple[str, bytes]


@dataclass(frozen=True)
class VerifiedManifest:
    train: list[Document]
    validation: list[Document]
    sha256: str


def _source_path(root: Path, name: object, formats: tuple[str, ...] = ("py",)) -> Path:
    relative = _relative_path(name, formats)
    path = root.joinpath(*relative.parts)
    # Reject symlinks at every level, including links inside the corpus root.
    current = root
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"Manifest path uses a symlink: {name}")
    if not path.is_file() or path.resolve() != path:
        raise ValueError(f"Missing or redirected manifest file: {name}")
    return path


def load_manifest(root: Path, manifest: Path) -> VerifiedManifest:
    """Validate both splits before exposing data. The caller supplies the trusted root."""
    root = root.resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Manifest root must be a directory")
    raw = manifest.read_bytes()
    payload = json.loads(raw)
    if not isinstance(payload, dict) or payload.get("format") not in (
        "corvus-dataset-manifest-v2", "corvus-dataset-manifest-v3",
        "corvus-dataset-manifest-v4",
    ):
        raise ValueError("Unsupported dataset manifest format")
    general = payload["format"] == "corvus-dataset-manifest-v4"
    formats = _validate_formats(payload.get("formats")) if general else ("py",)
    if general:
        if payload.get("split_by") not in ("file", "group"):
            raise ValueError("Invalid manifest split_by")
        grouped = payload["split_by"] == "group"
    else:
        grouped = payload["format"] == "corvus-dataset-manifest-v3"
    seen_paths: set[str] = set()
    seen_hashes: set[str] = set()
    seen_normalized: set[str] = set()
    seen_general: set[tuple[str, str]] = set()
    group_splits: dict[str, str] = {}

    def read_split(split: str) -> list[Document]:
        records = payload.get(split)
        if not isinstance(records, list) or not records:
            raise ValueError(f"Manifest {split} split must be nonempty")
        documents: list[Document] = []
        for record in records:
            if not isinstance(record, dict):
                raise TypeError("Invalid manifest record")
            name = record.get("path")
            path = _source_path(root, name, formats)
            if name in seen_paths:
                raise ValueError(f"Duplicate manifest path: {name}")
            license_id = record.get("license")
            if not isinstance(license_id, str) or license_id not in _ALLOWED_LICENSES:
                raise ValueError(f"Unapproved manifest license: {name}")
            if grouped:
                group = record.get("group")
                if not isinstance(group, str) or not group.strip() or group != group.strip():
                    raise ValueError(f"Missing or invalid repository group: {name}")
                if group_splits.setdefault(group, split) != split:
                    raise ValueError("Repository group overlaps training and validation")
            elif general and "group" in record:
                raise ValueError("Unexpected group in file-split manifest")
            data = path.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            size = record.get("bytes")
            if type(size) is not int or size != len(data) or record.get("sha256") != digest:
                raise ValueError(f"Manifest integrity mismatch: {name}")
            if not data or b"\x00" in data:
                raise ValueError(f"Invalid source content: {name}")
            try:
                data.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError(f"Invalid UTF-8 source: {name}") from exc
            if any(pattern.search(data) for pattern in _SECRET_PATTERNS):
                raise ValueError(f"Potential secret in manifest source: {name}")
            if general:
                extracted = _general_documents(name, data)
                count = record.get("documents")
                if type(count) is not int or count != len(extracted):
                    raise ValueError(f"Manifest document count mismatch: {name}")
                if any(pattern.search(content)
                       for _, content in extracted for pattern in _SECRET_PATTERNS):
                    raise ValueError(f"Potential secret in manifest source: {name}")
                fingerprints = _general_fingerprints(name, extracted)
                if fingerprints & seen_general:
                    raise ValueError(f"Duplicate or near-duplicate manifest content: {name}")
                seen_general.update(fingerprints)
                documents.extend(extracted)
            else:
                normalized = _normalized_digest(data)
                if digest in seen_hashes or normalized in seen_normalized:
                    raise ValueError(f"Duplicate or near-duplicate manifest content: {name}")
                seen_hashes.add(digest)
                seen_normalized.add(normalized)
                documents.append((name, data))
            seen_paths.add(name)
        return sorted(documents, key=lambda document: document[0])

    train = read_split("train")
    validation = read_split("validation")
    return VerifiedManifest(train, validation, hashlib.sha256(raw).hexdigest())

