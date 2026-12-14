"""V1.4 training efficiency and checkpoint compatibility contracts."""

import json
from pathlib import Path

import pytest
import torch

from corvusai.models.modern import ModernConfig, ModernCorvusTransformer
from corvusai.tokenization.bpe import ByteBPE
from corvusai.training.bpe_trainer import train_bpe
from corvusai.training.compare import compatibility_warnings, summarize


def test_activation_checkpointing_preserves_gradients_and_inference():
    config = ModernConfig(vocab_size=32, context_length=8, width=16,
                          heads=4, kv_heads=2, layers=2)
    ordinary = ModernCorvusTransformer(config)
    recomputed = ModernCorvusTransformer(config, activation_checkpointing=True)
    recomputed.load_state_dict(ordinary.state_dict())
    tokens = torch.randint(0, 32, (2, 7))
    loss = ordinary.loss(tokens)
    other_loss = recomputed.loss(tokens)
    torch.testing.assert_close(loss, other_loss)
    loss.backward()
    other_loss.backward()
    for name, parameter in ordinary.named_parameters():
        torch.testing.assert_close(parameter.grad, dict(recomputed.named_parameters())[name].grad)
    recomputed.eval()
    ordinary.eval()
    with torch.inference_mode():
        first, cache = recomputed(tokens[:, :3], use_cache=True)
        second, _ = recomputed(tokens[:, 3:], cache=cache, use_cache=True)
        torch.testing.assert_close(torch.cat((first, second), dim=1), ordinary(tokens),
                                   rtol=1e-5, atol=1e-5)


@pytest.fixture
def training_inputs(tmp_path: Path):
    corpus = tmp_path / "source.py"
    corpus.write_bytes(b"def increment(x):\n    return x + 1\n" * 6)
    tokenizer = tmp_path / "tokenizer.json"
    ByteBPE().save(tokenizer)
    return corpus, tokenizer


def test_checkpoint_cadence_and_resume(training_inputs, tmp_path, monkeypatch):
    corpus, tokenizer = training_inputs
    options = {"architecture": "modern", "width": 16, "heads": 4,
               "kv_heads": 2, "layers": 1, "batch_size": 1, "context_length": 8,
               "activation_checkpointing": True, "checkpoint_every": 3}
    original_save = torch.save
    saves = []

    def record_save(state, path, *args, **kwargs):
        if Path(path).name == "latest.tmp":
            saves.append(state["step"])
        return original_save(state, path, *args, **kwargs)

    monkeypatch.setattr(torch, "save", record_save)
    full, resumed = tmp_path / "full", tmp_path / "resumed"
    train_bpe(corpus, tokenizer, full, steps=4, **options)
    assert saves == [1, 3, 4]
    summary = summarize(full)
    assert summary["checkpoints_saved"] == 3
    assert summary["total_checkpoint_seconds"] > 0
    assert summary["median_iteration_tokens_per_second"] > 0
    assert summary["amp_dtype"] == "fp32"
    assert summary["activation_checkpointing"] is True
    train_bpe(corpus, tokenizer, resumed, steps=2, **options)
    # Simulate uncommitted metrics after an interrupted run.
    with (resumed / "metrics.jsonl").open("a", encoding="utf-8") as stream:
        stream.write('{"step": 3}\n')
    train_bpe(corpus, tokenizer, resumed, steps=4, resume=True, **options)
    a = torch.load(full / "latest.pt", weights_only=True)
    b = torch.load(resumed / "latest.pt", weights_only=True)
    assert a["step"] == b["step"] == 4
    for name in a["model"]:
        torch.testing.assert_close(a["model"][name], b["model"][name], rtol=0, atol=0)
    rows = (resumed / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(row)["step"] for row in rows] == [1, 2, 3, 4]
    with pytest.raises(ValueError, match="activation checkpointing mismatch"):
        train_bpe(corpus, tokenizer, resumed, steps=5, resume=True,
                  **{**options, "activation_checkpointing": False})


def test_validation_improvement_forces_checkpoint(training_inputs, tmp_path):
    corpus, tokenizer = training_inputs
    heldout = tmp_path / "heldout.py"
    heldout.write_bytes(b"def decrement(y):\n    return y - 1\n" * 6)
    output = tmp_path / "validation"
    train_bpe(corpus, tokenizer, output, steps=3, checkpoint_every=100,
              architecture="modern", width=16, heads=4, kv_heads=2, layers=1,
              batch_size=1, context_length=8, validation_corpus=heldout, eval_every=2)
    best = torch.load(output / "best.pt", weights_only=True)
    latest = torch.load(output / "latest.pt", weights_only=True)
    rows = [json.loads(row) for row in (output / "metrics.jsonl").read_text().splitlines()]
    assert best["step"] == 2
    assert latest["step"] == 3
    assert rows[1]["checkpoint_saved"] is True
    assert rows[1]["validation_seconds"] > 0


@pytest.mark.parametrize(("options", "message"), [
    ({"checkpoint_every": 0}, "checkpoint_every"),
    ({"activation_checkpointing": True}, "modern architecture"),
    ({"amp_dtype": "invalid"}, "AMP dtype"),
    ({"amp_dtype": "bf16"}, "BF16 requires CUDA"),
])
def test_invalid_training_options(training_inputs, tmp_path, options, message):
    corpus, tokenizer = training_inputs
    output = tmp_path / "invalid"
    with pytest.raises(ValueError, match=message):
        train_bpe(corpus, tokenizer, output, **options)
    assert not output.exists()


def test_precision_and_checkpoint_comparison_warning():
    base = {"amp_dtype": "fp16", "checkpoint_every": 10, "hardware": "gpu-a"}
    other = {**base, "amp_dtype": "bf16", "checkpoint_every": 100}
    warnings = compatibility_warnings([base, other])
    assert "Runs differ in amp_dtype" in warnings
    assert "Runs differ in checkpoint_every" in warnings
