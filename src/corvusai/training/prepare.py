"""Prepare an auditable, deterministic, filtered local dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tokenize
from io import BytesIO
from pathlib import Path, PurePosixPath

# Conservative high-confidence patterns. This is not a complete secret scanner.
_SECRET_PATTERNS = (
    re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
    re.compile(rb"(?i)(?:api[_-]?key|secret[_-]?key|access[_-]?token|password)\s*[:=]\s*['\"][^'\"]{8,}['\"]"),
    re.compile(rb"gh[pousr]_[A-Za-z0-9_]{20,}"),
    re.compile(rb"AKIA[0-9A-Z]{16}"),
)
_ALLOWED_LICENSES = frozenset({"MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause",
                               "ISC", "CC0-1.0", "Unlicense", "AGPL-3.0-only"})


def _normalized_digest(data: bytes) -> str:
    """Token fingerprint ignoring whitespace and comments, preserving code tokens."""
    try:
        tokens = tokenize.tokenize(BytesIO(data).readline)
        parts = [(token.type, token.string) for token in tokens
                 if token.type not in (tokenize.ENCODING, tokenize.COMMENT,
                                       tokenize.NL, tokenize.NEWLINE,
                                       tokenize.INDENT, tokenize.DEDENT,
                                       tokenize.ENDMARKER)]
        return hashlib.sha256(repr(parts).encode("utf-8")).hexdigest()
    except (SyntaxError, tokenize.TokenError, UnicodeError, IndentationError):
        return hashlib.sha256(data).hexdigest()


_SUPPORTED_FORMATS = frozenset({"py", "txt", "md", "jsonl"})


def _validate_formats(formats: object) -> tuple[str, ...]:
    if not isinstance(formats, (list, tuple)) or not formats or any(
        not isinstance(value, str) or value not in _SUPPORTED_FORMATS for value in formats
    ):
        raise ValueError("Formats must be a nonempty selection of py, txt, md, jsonl")
    if len(set(formats)) != len(formats):
        raise ValueError("Duplicate corpus formats")
    return tuple(sorted(formats))


def _relative_path(name: object, formats: tuple[str, ...]) -> PurePosixPath:
    if not isinstance(name, str) or "\\" in name or ":" in name or "\x00" in name:
        raise ValueError("Invalid manifest path")
    relative = PurePosixPath(name)
    if (relative.is_absolute() or relative.as_posix() != name
            or ".." in relative.parts or relative.suffix[1:] not in formats):
        raise ValueError(f"Invalid manifest path: {name}")
    return relative


def _unique_keys(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON object key")
        result[key] = value
    return result


def _reject_json_constant(_value: str) -> None:
    raise ValueError("Nonstandard JSON constant")


def _general_documents(relative: str, data: bytes) -> list[tuple[str, bytes]]:
    """V4 transformation: raw UTF-8 files or individual JSONL text records."""
    text = data.decode("utf-8")
    if not text.strip():
        raise ValueError(f"Empty text source: {relative}")
    if not relative.endswith(".jsonl"):
        return [(relative, data)]
    documents = []
    for line_number, line in enumerate(text.split("\n"), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line, object_pairs_hook=_unique_keys,
                             parse_constant=_reject_json_constant)
            if not isinstance(row, dict):
                raise TypeError("Expected object")
            value = row.get("text")
            if not isinstance(value, str) or not value.strip() or "\x00" in value:
                raise ValueError("Expected nonempty text without NUL")
            content = value.encode("utf-8")
        except (RecursionError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid JSONL text record: {relative}:{line_number}") from exc
        documents.append((f"{relative}#L{line_number}", content))
    return documents


def _general_fingerprints(
    relative: str, documents: list[tuple[str, bytes]],
) -> set[tuple[str, str]]:
    """Detect exact/whitespace duplicates across formats, plus Python tokens."""
    seen: set[tuple[str, str]] = set()
    for _, data in documents:
        normalized = " ".join(data.decode("utf-8").split()).encode("utf-8")
        keys = {
            ("exact", hashlib.sha256(data).hexdigest()),
            ("whitespace", hashlib.sha256(normalized).hexdigest()),
        }
        if relative.endswith(".py"):
            keys.add(("python", _normalized_digest(data)))
        if keys & seen:
            raise ValueError("Duplicate or near-duplicate documents within source")
        seen.update(keys)
    return seen


def prepare(
    directory: Path,
    output: Path,
    validation_fraction: float = 0.2,
    *,
    licenses: Path | None = None,
    max_bytes: int = 1_000_000,
    min_bytes: int = 1,
    groups: Path | None = None,
    formats: tuple[str, ...] | list[str] | None = None,
) -> dict:
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    if min_bytes < 1 or max_bytes < min_bytes:
        raise ValueError("Invalid file size limits")
    if not directory.is_dir():
        raise ValueError(f"Not a directory: {directory}")
    if licenses is None:
        raise ValueError("An explicit --licenses JSON file is required for dataset preparation")
    declarations = json.loads(licenses.read_text(encoding="utf-8"))
    if not isinstance(declarations, dict):
        raise TypeError("License declarations must map relative paths to SPDX identifiers")
    group_declarations = None
    if groups is not None:
        group_declarations = json.loads(groups.read_text(encoding="utf-8"))
        if not isinstance(group_declarations, dict) or any(
            not isinstance(value, str) or not value.strip() or value != value.strip()
            for value in group_declarations.values()
        ):
            raise ValueError("Groups must map relative paths to nonempty repository IDs")
    general = formats is not None
    selected = _validate_formats(formats) if general else ("py",)
    paths = sorted(p for suffix in selected for p in directory.rglob(f"*.{suffix}")
                   if p.is_file() and not p.is_symlink())
    if general:
        protected = [*paths, licenses]
        if groups is not None:
            protected.append(groups)
        destination = output.resolve()
        exists = output.exists()
        if any(destination == path.resolve() or (exists and output.samefile(path))
               for path in protected):
            raise ValueError("Manifest output must not overwrite a corpus or declarations file")
    seen_exact: set[str] = set()
    seen_normalized: set[str] = set()
    seen_general: set[tuple[str, str]] = set()
    records: list[dict[str, str | int]] = []
    rejected: dict[str, int] = {}
    def reject(reason: str) -> None:
        rejected[reason] = rejected.get(reason, 0) + 1

    for path in paths:
        relative = path.relative_to(directory).as_posix()
        if general:
            try:
                relative_path = _relative_path(relative, selected)
            except ValueError:
                reject("unsafe_path")
                continue
            if path.resolve() != directory.resolve().joinpath(*relative_path.parts):
                reject("unsafe_path")
                continue
        license_id = declarations.get(relative)
        if not isinstance(license_id, str) or license_id not in _ALLOWED_LICENSES:
            reject("license_missing_or_not_allowlisted")
            continue
        size = path.stat().st_size
        if not min_bytes <= size <= max_bytes:
            reject("file_size")
            continue
        content = path.read_bytes()
        if b"\x00" in content:
            reject("binary")
            continue
        try:
            content.decode("utf-8")
        except UnicodeDecodeError:
            reject("non_utf8")
            continue
        if any(pattern.search(content) for pattern in _SECRET_PATTERNS):
            reject("potential_secret")
            continue
        digest = hashlib.sha256(content).hexdigest()
        record: dict[str, str | int] = {
            "path": relative, "sha256": digest, "bytes": len(content), "license": license_id,
        }
        if general:
            try:
                documents = _general_documents(relative, content)
            except ValueError:
                reject("invalid_document")
                continue
            if any(pattern.search(data) for _, data in documents for pattern in _SECRET_PATTERNS):
                reject("potential_secret")
                continue
            try:
                fingerprints = _general_fingerprints(relative, documents)
            except ValueError:
                reject("duplicate_or_near_duplicate")
                continue
            if fingerprints & seen_general:
                reject("duplicate_or_near_duplicate")
                continue
            seen_general.update(fingerprints)
            record["documents"] = len(documents)
        else:
            normalized = _normalized_digest(content)
            if digest in seen_exact or normalized in seen_normalized:
                reject("duplicate_or_near_duplicate")
                continue
            seen_exact.add(digest)
            seen_normalized.add(normalized)
        if group_declarations is not None:
            if relative not in group_declarations:
                raise ValueError(f"Missing repository group for {relative}")
            record["group"] = group_declarations[relative]
        records.append(record)
    if len(records) < 2:
        raise ValueError("At least two accepted unique source files are required")
    records.sort(key=lambda record: hashlib.sha256(str(record["path"]).encode()).hexdigest())
    if group_declarations is None:
        count = max(1, min(len(records) - 1, round(len(records) * validation_fraction)))
        train, validation = records[count:], records[:count]
    else:
        group_ids = sorted(
            {str(record["group"]) for record in records},
            key=lambda group: (hashlib.sha256(group.encode()).hexdigest(), group),
        )
        if len(group_ids) < 2:
            raise ValueError("At least two accepted repository groups are required")
        count = max(1, min(len(group_ids) - 1, round(len(group_ids) * validation_fraction)))
        heldout = set(group_ids[:count])
        train = [record for record in records if record["group"] not in heldout]
        validation = [record for record in records if record["group"] in heldout]
    manifest = {
        "format": ("corvus-dataset-manifest-v3" if groups is not None
                   else "corvus-dataset-manifest-v2"),
        "root": str(directory.resolve()),
        "train": train,
        "validation": validation,
        "rejected_counts": rejected,
        "policy": {"min_bytes": min_bytes, "max_bytes": max_bytes,
                   "licenses_allowlist": sorted(_ALLOWED_LICENSES)},
        "notes": "SPDX IDs are user declarations, not verified licenses. Secret and near-duplicate filtering is heuristic.",
    }
    if general:
        manifest["format"] = "corvus-dataset-manifest-v4"
        manifest["formats"] = list(selected)
        manifest["split_by"] = "group" if groups is not None else "file"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build a filtered CorvusAI dataset")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--licenses", type=Path, required=True,
                        help="JSON mapping relative source paths to reviewed SPDX IDs")
    parser.add_argument("--formats", nargs="+", choices=sorted(_SUPPORTED_FORMATS),
                        help="Opt in to a V4 manifest with selected file formats")
    parser.add_argument("--groups", type=Path, help="JSON mapping paths to repository IDs")
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--min-bytes", type=int, default=1)
    parser.add_argument("--max-bytes", type=int, default=1_000_000)
    args = parser.parse_args(argv)
    manifest = prepare(args.input, args.output, args.validation_fraction,
                       licenses=args.licenses, min_bytes=args.min_bytes,
                       max_bytes=args.max_bytes, groups=args.groups, formats=args.formats)
    print(json.dumps({"train_files": len(manifest["train"]),
                      "validation_files": len(manifest["validation"]),
                      "rejected_counts": manifest["rejected_counts"]}))


if __name__ == "__main__":
    main()

