from hashlib import sha256
from pathlib import Path

import pytest

from corvusai.core.errors import DataError
from corvusai.data.configuration import SourceConfig
from corvusai.data.ingestion.source_reader import read_source


def test_read_txt_preserves_bytes_and_provenance(tmp_path: Path) -> None:
    path = tmp_path / "source.txt"
    raw = "Bonjour\r\n日本語 🙂".encode()
    path.write_bytes(raw)
    (document,) = read_source(SourceConfig("original", path, "txt", "Apache-2.0"))
    assert document.text.encode() == raw
    assert document.provenance[0].source_sha256 == sha256(raw).hexdigest()
    assert document.provenance[0].license == "Apache-2.0"


def test_read_jsonl(tmp_path: Path) -> None:
    p = tmp_path / "source.jsonl"
    p.write_bytes(b'{"id":"a","text":"one"}\r\n{"id":"b","text":"two"}\n')
    documents = read_source(SourceConfig("s", p, "jsonl", "MIT"))
    assert [doc.text for doc in documents] == ["one", "two"]


@pytest.mark.parametrize(
    "raw",
    [
        b"",
        b"\xff",
        b"not json",
        b'{"id":"a"}',
        b'{"id":"a","text":3}',
        b'{"id":"a","id":"b","text":"x"}',
        b'{"id":"a","text":"x"}\n{"id":"a","text":"y"}',
        b'{"id":"a","text":"\\ud800"}',
        b'{"id":"a","text":"x"}\n\n',
    ],
)
def test_bad_sources(tmp_path: Path, raw: bytes) -> None:
    p = tmp_path / "source.jsonl"
    p.write_bytes(raw)
    with pytest.raises(DataError):
        read_source(SourceConfig("s", p, "jsonl", "MIT"))


def test_missing_source(tmp_path: Path) -> None:
    with pytest.raises(DataError):
        read_source(SourceConfig("s", tmp_path / "missing", "txt", "MIT"))
