import json
from pathlib import Path

import pytest

from corvusai.core.errors import TokenizerError
from corvusai.tokenization.bpe_trainer import train_tokenizer
from corvusai.tokenization.tokenizer_storage import load_tokenizer, save_tokenizer


def test_roundtrip_and_exclusive_write(tmp_path: Path) -> None:
    tokenizer = train_tokenizer(["hello hello", "中文 中文"])
    path = tmp_path / "tokenizer.json"
    save_tokenizer(tokenizer, path)
    assert load_tokenizer(path) == tokenizer
    assert load_tokenizer(path).encode("hello 中文") == tokenizer.encode("hello 中文")
    with pytest.raises(TokenizerError):
        save_tokenizer(tokenizer, path)
    assert load_tokenizer(path) == tokenizer


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("schema_version", True),
        ("schema_version", 2),
        ("algorithm", "other"),
        ("vocab_size", 0),
        ("target_vocab_size", 259),
        ("merges", [[260, 4]]),
        ("merges", [[0, 5]]),
        ("merges", [5]),
        ("special_tokens", {"pad": False, "bos": 1, "eos": 2, "unk": 3}),
    ],
)
def test_bad_tokenizer(tmp_path: Path, key: str, value: object) -> None:
    path = tmp_path / "tokenizer.json"
    save_tokenizer(train_tokenizer(["abc abc"]), path)
    artifact = json.loads(path.read_text())
    artifact[key] = value
    path.write_text(json.dumps(artifact))
    with pytest.raises(TokenizerError):
        load_tokenizer(path)


def test_duplicate_json_key(tmp_path: Path) -> None:
    path = tmp_path / "tokenizer.json"
    path.write_text('{"schema_version":1,"schema_version":2}')
    with pytest.raises(TokenizerError):
        load_tokenizer(path)
