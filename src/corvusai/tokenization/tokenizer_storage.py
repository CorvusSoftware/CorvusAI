"""Versioned JSON tokenizer artifacts with exclusive writes and strict loading."""

import json
from pathlib import Path

from corvusai.core.errors import TokenizerError
from corvusai.core.json_document import decode_json
from corvusai.tokenization.bpe_tokenizer import BPETokenizer
from corvusai.tokenization.vocabulary import BOS_ID, EOS_ID, PAD_ID, UNK_ID, Vocabulary

_SPECIAL_IDS = {"pad": PAD_ID, "bos": BOS_ID, "eos": EOS_ID, "unk": UNK_ID}


def save_tokenizer(tokenizer: BPETokenizer, output: str | Path) -> None:
    path = Path(output)
    value = {
        "schema_version": 1,
        "algorithm": "byte_level_bpe",
        "target_vocab_size": tokenizer.target_vocab_size,
        "vocab_size": tokenizer.vocabulary.size,
        "special_tokens": _SPECIAL_IDS,
        "merges": tokenizer.vocabulary.merges,
    }
    raw = (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()
    created = False
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as file:
            created = True
            file.write(raw)
    except OSError as exc:
        if created:
            path.unlink(missing_ok=True)
        raise TokenizerError(f"Cannot save tokenizer: {exc}") from exc


def parse_tokenizer(raw: bytes) -> BPETokenizer:
    """Parse the same bytes whose integrity may already have been verified."""
    try:
        value = decode_json(raw)
        if not isinstance(value, dict) or set(value) != {
            "schema_version",
            "algorithm",
            "target_vocab_size",
            "vocab_size",
            "special_tokens",
            "merges",
        }:
            raise TokenizerError("Invalid tokenizer artifact fields")
        if (
            type(value["schema_version"]) is not int
            or value["schema_version"] != 1
            or value["algorithm"] != "byte_level_bpe"
            or not isinstance(value["special_tokens"], dict)
            or value["special_tokens"] != _SPECIAL_IDS
            or any(type(item) is not int for item in value["special_tokens"].values())
            or not isinstance(value["merges"], list)
            or not all(isinstance(pair, list) for pair in value["merges"])
        ):
            raise TokenizerError("Unsupported tokenizer artifact schema")
        vocabulary = Vocabulary(tuple(tuple(pair) for pair in value["merges"]))
        if type(value["vocab_size"]) is not int or value["vocab_size"] != vocabulary.size:
            raise TokenizerError("Tokenizer vocabulary size mismatch")
        return BPETokenizer(vocabulary, value["target_vocab_size"])
    except (OSError, ValueError, RecursionError) as exc:
        raise TokenizerError(f"Cannot load tokenizer: {exc}") from exc


def load_tokenizer(path: str | Path) -> BPETokenizer:
    try:
        return parse_tokenizer(Path(path).read_bytes())
    except OSError as exc:
        raise TokenizerError(f"Cannot load tokenizer: {exc}") from exc
