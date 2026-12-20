import os
import subprocess
import sys
from pathlib import Path

from torch.utils.data import DataLoader

from corvusai.cli.data_commands import train_tokenizer_command
from corvusai.data.configuration import load_data_config
from corvusai.data.datasets.batch_collator import BatchCollator
from corvusai.data.datasets.corpus_storage import load_corpus_split, save_corpus
from corvusai.data.datasets.dataset_split import CorpusSplits
from corvusai.data.datasets.language_modeling_dataset import LanguageModelingDataset
from corvusai.data.preprocessing.text_normalizer import normalize_document
from corvusai.data.records import Document, Provenance
from corvusai.tokenization.tokenizer_storage import load_tokenizer

ROOT = Path(__file__).resolve().parents[2]


def invoke(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "corvusai.cli.main", *args],
        cwd=ROOT,
        env={**os.environ, "PYTHONUTF8": "1"},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_pipeline_and_heldout_isolation(tmp_path: Path) -> None:
    config_path = ROOT / "configs" / "data.toml"
    corpus = tmp_path / "corpus"
    artifact = tmp_path / "tokenizer.json"
    result = invoke("prepare-data", str(config_path), "--output", str(corpus))
    assert result.returncode == 0, result.stderr
    assert "Train: 18 documents" in result.stdout
    result = invoke(
        "train-tokenizer", str(config_path), "--corpus", str(corpus), "--output", str(artifact)
    )
    assert result.returncode == 0, result.stderr
    tokenizer = load_tokenizer(artifact)
    train = load_corpus_split(corpus, "train")
    validation = load_corpus_split(corpus, "validation")
    test = load_corpus_split(corpus, "test")
    assert len({doc.text_sha256 for doc in train + validation + test}) == 20

    # Valid, re-persisted held-out changes cannot influence tokenizer training.
    alternate = tmp_path / "alternate"
    changed = normalize_document(
        Document("ZZZZZZZZZZZZZZZZ", (Provenance("changed", "v", "Apache-2.0", "0" * 64),))
    )
    save_corpus(CorpusSplits(train, (changed,), test), alternate)
    second = tmp_path / "second.json"
    train_tokenizer_command(str(config_path), str(alternate), str(second))
    assert artifact.read_bytes() == second.read_bytes()
    # Actual access boundary, not just output equivalence.
    (alternate / "validation.jsonl").unlink()
    (alternate / "test.jsonl").unlink()
    third = tmp_path / "third.json"
    train_tokenizer_command(str(config_path), str(alternate), str(third))
    assert artifact.read_bytes() == third.read_bytes()

    cfg = load_data_config(config_path)
    for documents in (train, validation, test):
        dataset = LanguageModelingDataset(documents, tokenizer, cfg.dataset.sequence_length)
        batch = next(
            iter(
                DataLoader(
                    dataset,
                    batch_size=cfg.dataset.batch_size,
                    collate_fn=BatchCollator(cfg.dataset.sequence_length),
                )
            )
        )
        assert batch["input_ids"].shape[1] == cfg.dataset.sequence_length
        for document in documents:
            assert tokenizer.decode(tokenizer.encode(document.text)) == document.text

    overwrite = invoke("prepare-data", str(config_path), "--output", str(corpus))
    assert overwrite.returncode == 1
    assert "Error:" in overwrite.stderr and "Traceback" not in overwrite.stderr
    assert load_corpus_split(corpus, "train") == train
