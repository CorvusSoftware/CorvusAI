"""End-to-end modern BPE training and cached inference smoke tests."""

import json
from pathlib import Path

import pytest
import torch

from corvusai.evaluation.code import evaluate_code
from corvusai.inference.brain import BrainSession
from corvusai.inference.generate import generate
from corvusai.tokenization.bpe import ByteBPE
from corvusai.training.bpe_trainer import train_bpe


def test_modern_training_resume_and_cached_inference(tmp_path: Path):
    corpus = tmp_path / "example.py"
    corpus.write_bytes(b"def add(a, b):\n    return a + b\n" * 12)
    tokenizer_path = tmp_path / "tokenizer.json"
    ByteBPE.train([corpus.read_bytes()], merges=8).save(tokenizer_path)
    output = tmp_path / "modern"
    kwargs = {"context_length": 8, "batch_size": 1, "seed": 11,
              "architecture": "modern", "width": 16, "heads": 2,
              "layers": 1, "kv_heads": 1}
    train_bpe(corpus, tokenizer_path, output, steps=1, **kwargs)
    checkpoint = output / "latest.pt"
    state = torch.load(checkpoint, weights_only=True)
    assert state["format"] == "corvus-modern-bpe-checkpoint-v1"
    train_bpe(corpus, tokenizer_path, output, steps=2, resume=True, **kwargs)
    session = BrainSession(checkpoint, tokenizer_path=tokenizer_path)
    assert session.modern
    first = session.complete("def ", max_new_tokens=12, seed=4)
    assert first.startswith("def ")
    assert first == session.complete("def ", max_new_tokens=12, seed=4)
    assert first == generate(
        checkpoint, "def ", tokenizer_path=tokenizer_path,
        max_new_tokens=12, seed=4, device="cpu",
    )


@pytest.mark.parametrize("architecture", ["legacy", "modern"])
def test_code_evaluation_accepts_real_bpe_checkpoint(tmp_path: Path, architecture: str):
    corpus = tmp_path / "train.py"
    corpus.write_bytes(b"def square(x):\n    return x * x\n" * 12)
    tokenizer = tmp_path / "tokenizer.json"
    ByteBPE.train([corpus.read_bytes()], merges=8).save(tokenizer)
    checkpoints = tmp_path / "checkpoints"
    train_bpe(
        corpus, tokenizer, checkpoints, architecture=architecture, context_length=8,
        batch_size=1, steps=1, width=16, heads=2, layers=1, kv_heads=1,
    )
    checkpoint = checkpoints / "latest.pt"
    task = {"id": "double", "prompt": "def twice(x):\n    ", "reference": "return 2 * x"}
    benchmark = tmp_path / "tasks.jsonl"
    benchmark.write_text(json.dumps(task) + "\n", encoding="utf-8")
    output = tmp_path / "evaluation.json"
    options = {"tokenizer_path": tokenizer, "max_new_tokens": 12, "seed": 4, "samples_per_task": 2}
    report = evaluate_code(benchmark, checkpoint, output, **options)
    assert report == json.loads(output.read_text(encoding="utf-8"))
    assert report == evaluate_code(benchmark, checkpoint, output, **options)
    assert report["tasks"] == report["reference_tasks"] == 1
    assert len(report["results"][0]["samples"]) == 2
    assert all(sample["completion"] for sample in report["results"][0]["samples"])


def test_architecture_mismatch_rejected(tmp_path: Path):
    corpus = tmp_path / "example.py"
    corpus.write_bytes(b"print('hello')\n" * 12)
    tokenizer_path = tmp_path / "tokenizer.json"
    ByteBPE.train([corpus.read_bytes()], merges=4).save(tokenizer_path)
    output = tmp_path / "modern"
    kwargs = {"context_length": 8, "batch_size": 1, "width": 16,
              "heads": 2, "layers": 1, "kv_heads": 1}
    train_bpe(corpus, tokenizer_path, output, steps=1, architecture="modern", **kwargs)
    with pytest.raises(ValueError, match="checkpoint"):
        train_bpe(corpus, tokenizer_path, output, steps=2, resume=True,
                  architecture="legacy", context_length=8, batch_size=1)
