"""Real local corpus, tokenizer, training, checkpoint, CLI evaluation and resume."""

import json
from pathlib import Path

import pytest
import torch

from corvusai.checkpoints.checkpoint_loader import load_checkpoint
from corvusai.cli.main import main
from corvusai.data.configuration import load_data_config
from corvusai.data.datasets.corpus_storage import prepare_corpus, save_corpus
from corvusai.tokenization.bpe_trainer import train_tokenizer
from corvusai.tokenization.tokenizer_storage import save_tokenizer


def test_training_pipeline_resume_matches_continuous(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    data_config = load_data_config("configs/data.toml")
    splits = prepare_corpus(data_config)
    corpus = tmp_path / "corpus"
    save_corpus(splits, corpus)
    tokenizer = train_tokenizer(
        (doc.text for doc in splits.train),
        vocab_size=data_config.tokenizer.vocab_size,
        min_frequency=data_config.tokenizer.min_frequency,
    )
    tokenizer_path = tmp_path / "tokenizer.json"
    save_tokenizer(tokenizer, tokenizer_path)
    assert tokenizer.vocabulary.size == 370
    model_file = tmp_path / "model.toml"
    model_file.write_text(
        "[model]\nvocab_size=370\nnum_layers=1\nhidden_size=16\n"
        "num_attention_heads=2\nnum_key_value_heads=1\nintermediate_size=32\n"
        "max_sequence_length=16\nattention_dropout=0.1\n",
        encoding="utf-8",
    )
    training_file = tmp_path / "training.toml"
    training_file.write_text(
        "[training]\nsequence_length=16\nbatch_size=2\n"
        "gradient_accumulation_steps=2\nmax_steps=40\n"
        "[optimizer]\nlearning_rate=0.005\n"
        "[scheduler]\nwarmup_steps=2\nmin_learning_rate=0.0005\n"
        "[evaluation]\ninterval_steps=20\nbatch_size=2\n"
        "[checkpoint]\ninterval_steps=20\n[logging]\ninterval_steps=10\n",
        encoding="utf-8",
    )
    common = ["--corpus", str(corpus), "--tokenizer", str(tokenizer_path)]
    training = ["train", str(training_file), "--model", str(model_file), *common]
    continuous = tmp_path / "continuous"
    interrupted = tmp_path / "interrupted"
    resumed = tmp_path / "resumed"
    # The test split is not used for optimization or validation.
    (corpus / "test.jsonl").unlink()
    assert main([*training, "--output", str(continuous)]) == 0
    assert main([*training, "--output", str(interrupted), "--until-step", "20"]) == 0
    partial = interrupted / "checkpoints/checkpoint_00000020"
    assert main(["resume", str(partial), *common, "--output", str(resumed)]) == 0
    a = load_checkpoint(continuous / "checkpoints/checkpoint_00000040")
    b = load_checkpoint(resumed / "checkpoints/checkpoint_00000040")
    assert a.state == b.state
    assert a.state.step == 40
    assert a.state.micro_batches == 80
    assert a.fingerprints == b.fingerprints
    for p, q in zip(a.model.parameters(), b.model.parameters(), strict=True):
        assert torch.equal(p, q)
        for key in a.optimizer.state[p]:
            assert torch.equal(a.optimizer.state[p][key], b.optimizer.state[q][key])
    assert torch.equal(a.torch_rng_state, b.torch_rng_state)
    assert a.python_rng_state == b.python_rng_state
    assert b.model.lm_head.weight is b.model.token_embedding.weight
    metrics_a = [
        json.loads(line) for line in (continuous / "metrics.jsonl").read_text().splitlines()
    ]
    metrics_b = [json.loads(line) for line in (resumed / "metrics.jsonl").read_text().splitlines()]
    assert metrics_a[-1] == metrics_b[-1]
    assert metrics_a[-1]["validation_tokens"] > 0
    assert main(["evaluate", str(partial), *common]) == 0
    assert "Validation loss:" in capsys.readouterr().out
    assert main([*training, "--output", str(continuous)]) == 1
    # Valid JSON bytes with identical tokenization still differ from the saved fingerprint.
    tokenizer_path.write_text(tokenizer_path.read_text() + "\n", encoding="utf-8")
    assert main(["resume", str(partial), *common, "--output", str(tmp_path / "bad")]) == 1
    assert "fingerprint mismatch" in capsys.readouterr().err
    assert not (tmp_path / "bad").exists()
