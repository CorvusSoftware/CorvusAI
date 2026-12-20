from pathlib import Path

import pytest

from corvusai.core.errors import DataError
from corvusai.data.configuration import DataConfig, SourceConfig
from corvusai.data.datasets.corpus_storage import load_corpus_split, prepare_corpus, save_corpus
from corvusai.data.datasets.dataset_split import CorpusSplits


def prepare(tmp_path: Path) -> CorpusSplits:
    source = tmp_path / "source.jsonl"
    source.write_text(
        "\n".join(f'{{"id":"{i}","text":"distinct {i}"}}' for i in range(20)),
        encoding="utf-8",
    )
    return prepare_corpus(DataConfig((SourceConfig("s", source, "jsonl", "MIT"),)))


def test_corpus_roundtrip_and_no_overwrite(tmp_path: Path) -> None:
    corpus = prepare(tmp_path)
    output = tmp_path / "corpus"
    save_corpus(corpus, output)
    assert load_corpus_split(output, "train") == corpus.train
    assert load_corpus_split(output, "validation") == corpus.validation
    assert load_corpus_split(output, "test") == corpus.test
    with pytest.raises(DataError):
        save_corpus(corpus, output)
    assert load_corpus_split(output, "train") == corpus.train


def test_tampering_and_train_only_read(tmp_path: Path) -> None:
    output = tmp_path / "corpus"
    corpus = prepare(tmp_path)
    save_corpus(corpus, output)
    (output / "validation.jsonl").unlink()
    (output / "test.jsonl").unlink()
    assert load_corpus_split(output, "train") == corpus.train
    with (output / "train.jsonl").open("ab") as file:
        file.write(b"corruption")
    with pytest.raises(DataError, match="integrity"):
        load_corpus_split(output, "train")


def test_reject_cross_split_duplicate(tmp_path: Path) -> None:
    corpus = prepare(tmp_path)
    bad = CorpusSplits(corpus.train, corpus.validation, corpus.train)
    output = tmp_path / "bad"
    with pytest.raises(DataError):
        save_corpus(bad, output)
    assert not output.exists()
