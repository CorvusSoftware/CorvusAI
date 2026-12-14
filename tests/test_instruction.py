"""Regression tests for response-only SFT and single-turn instruction inference."""

import json
from pathlib import Path

import pytest
import torch

from corvusai.inference.brain import BrainSession
from corvusai.models.modern import ModernConfig, ModernCorvusTransformer
from corvusai.tokenization.bpe import ByteBPE
from corvusai.training.instruction import (
    END,
    IGNORE,
    Example,
    answer,
    check_disjoint,
    collate,
    encode_example,
    format_prompt,
    read_examples,
    response_loss,
    train_instructions,
)
from corvusai.training.instruction_pilot import build_dataset, run_pilot


def test_response_boundary_and_padding():
    tokenizer = ByteBPE.train([b"abc abc abc", b"x + 2 x + 2"], merges=4)
    example = Example("a", "abc", "x + 2")
    prefix = tokenizer.encode(format_prompt(example.instruction))
    response = tokenizer.encode(example.response + END)
    inputs, labels = encode_example(example, tokenizer, 128)
    assert inputs == (prefix + response)[:-1]
    assert labels == [IGNORE] * (len(prefix) - 1) + response
    shorter = encode_example(Example("b", "x", "2"), tokenizer, 128)
    x, y = collate([(inputs, labels), shorter], torch.device("cpu"))
    assert x.shape == y.shape
    assert y[1, len(shorter[1]):].eq(IGNORE).all()
    with pytest.raises(ValueError, match="context length"):
        encode_example(example, tokenizer, 2)


def test_ignored_targets_do_not_change_loss():
    model = ModernCorvusTransformer(ModernConfig(vocab_size=256, context_length=8,
                                                 width=16, heads=4, kv_heads=2, layers=1))
    inputs = torch.tensor([[1, 2, 3, 4]])
    labels = torch.tensor([[IGNORE, IGNORE, 4, 5]])
    loss = response_loss(model, inputs, labels)
    logits = model(inputs)
    expected = torch.nn.functional.cross_entropy(logits[0, 2:], labels[0, 2:])
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert model.tokens.weight.grad is not None


@pytest.mark.parametrize("records", [
    [],
    [{"id": "a", "instruction": "", "response": "1"}],
    [{"id": "a", "instruction": "x", "response": "### End"}],
    [{"id": "a", "instruction": "### Response:", "response": "1"}],
    [{"id": "a", "instruction": "x", "response": 1}],
    [{"id": "a", "instruction": "x", "response": "1"},
     {"id": "b", "instruction": " X ", "response": "2"}],
])
def test_bad_records(tmp_path: Path, records):
    path = tmp_path / "bad.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in records), encoding="utf-8")
    with pytest.raises(ValueError):
        read_examples(path)


def test_split_overlap():
    with pytest.raises(ValueError, match="overlap"):
        check_disjoint([Example("a", "Add  2", "x")], [Example("b", "add 2", "y")])


def test_answer_removes_markers_and_rejects_bad_prefix():
    class Fake:
        def complete(self, prompt, **_kwargs):
            return prompt + "x + 2" + END + "ignored"

    class Bad:
        def complete(self, _prompt, **_kwargs):
            return "wrong"

    assert answer(Fake(), "Add two") == "x + 2"
    with pytest.raises(ValueError, match="preserve"):
        answer(Bad(), "Add two")


def test_pilot_dataset(tmp_path: Path):
    paths = build_dataset(tmp_path / "data")
    train, validation, test = (read_examples(paths[k]) for k in ("train", "validation", "test"))
    assert [len(train), len(validation), len(test)] == [64, 16, 16]
    check_disjoint(train, validation)
    check_disjoint(train, test)
    check_disjoint(validation, test)


def test_end_to_end_and_warm_start(tmp_path: Path):
    output = tmp_path / "pilot"
    report = run_pilot(output, steps=1, max_new_tokens=2)
    assert report["training"]["train_examples"] == 64
    assert report["training"]["validation_examples"] == 16
    assert report["baseline"]["examples"] == report["trained"]["examples"] == 16
    assert (output / "report.json").is_file()
    tokenizer = output / "tokenizer.json"
    checkpoint = output / "model" / "best.pt"
    session = BrainSession(checkpoint, tokenizer_path=tokenizer)
    assert session.complete("test", max_new_tokens=1).startswith("test")
    warm = tmp_path / "warm"
    train_instructions(output / "train.jsonl", output / "validation.jsonl", tokenizer,
                       warm, steps=1, init_checkpoint=checkpoint)
    source = torch.load(checkpoint, weights_only=True)
    baseline = torch.load(warm / "baseline.pt", weights_only=True)
    for name in source["model"]:
        torch.testing.assert_close(source["model"][name], baseline["model"][name])
    with pytest.raises(ValueError, match="empty directory"):
        train_instructions(output / "train.jsonl", output / "validation.jsonl",
                           tokenizer, warm, steps=1)
