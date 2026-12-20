import os
import subprocess
import sys
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from corvusai.data.configuration import load_data_config
from corvusai.data.datasets.batch_collator import BatchCollator
from corvusai.data.datasets.corpus_storage import load_corpus_split, prepare_corpus, save_corpus
from corvusai.data.datasets.language_modeling_dataset import LanguageModelingDataset
from corvusai.models.configuration import ModelConfig
from corvusai.models.transformer.causal_transformer import CausalTransformer
from corvusai.tokenization.bpe_trainer import train_tokenizer
from corvusai.tokenization.tokenizer_storage import load_tokenizer, save_tokenizer

ROOT = Path(__file__).resolve().parents[2]


def invoke(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "corvusai.cli.main", *args],
        cwd=ROOT,
        env={**os.environ, "PYTHONUTF8": "1"},
        capture_output=True,
        encoding="utf-8",
        timeout=120,
        check=False,
    )


def test_local_documents_to_reference_transformer(tmp_path: Path) -> None:
    config = load_data_config(ROOT / "configs/data.toml")
    corpus = tmp_path / "corpus"
    save_corpus(prepare_corpus(config), corpus)
    train = load_corpus_split(corpus, "train")
    tokenizer = train_tokenizer(
        (doc.text for doc in train),
        vocab_size=config.tokenizer.vocab_size,
        min_frequency=config.tokenizer.min_frequency,
    )
    path = tmp_path / "tokenizer.json"
    save_tokenizer(tokenizer, path)
    tokenizer = load_tokenizer(path)
    model_config = ModelConfig(vocab_size=tokenizer.vocabulary.size)
    assert tokenizer.vocabulary.size == 370
    model = CausalTransformer(model_config)
    assert model.parameter_count() == 3_111_680
    # Exercise the actual default 512 context and real PAD/label contract.
    dataset = LanguageModelingDataset(train, tokenizer, config.dataset.sequence_length)
    batch = next(iter(DataLoader(dataset, batch_size=1, collate_fn=BatchCollator(512))))
    logits = model(batch["input_ids"], batch["attention_mask"])
    assert logits.shape == (1, 512, 370)
    assert torch.isfinite(logits).all()
    assert torch.count_nonzero(logits[~batch["attention_mask"]]) == 0
    loss = F.cross_entropy(logits.flatten(0, 1), batch["labels"].flatten(), ignore_index=-100)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())

    model_file = tmp_path / "model.toml"
    model_file.write_text("[model]\nvocab_size=370\n", encoding="utf-8")
    result = invoke("model-info", str(model_file), "--tokenizer", str(path))
    assert result.returncode == 0, result.stderr
    assert "Parameters: 3111680" in result.stdout
    assert "CPU FP32 forward probe: PASS" in result.stdout

    result = invoke(
        "model-info", str(ROOT / "configs/models/transformer.toml"), "--tokenizer", str(path)
    )
    assert result.returncode == 1
    assert "vocabulary size must match" in result.stderr
    assert "Traceback" not in result.stderr
