"""Contextual training chain and held-out evaluation regression tests."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from corvusai.corvuscode import context_instruction
from corvusai.evaluation.restricted import check_expression
from corvusai.experiments import model_pilot
from corvusai.experiments.model_pilot import GOAL, build_dataset, build_tasks, run_pilot
from corvusai.tokenization.bpe import ByteBPE
from corvusai.training import model_pilot as legacy_pilot
from corvusai.training.instruction import check_disjoint, read_examples
from corvusai.training.manifest import load_manifest


def test_legacy_pilot_exports():
    for name in ("FAMILIES", "GOAL", "SPLITS", "Task", "build_dataset", "build_tasks",
                 "evaluate", "main", "run_pilot"):
        assert getattr(legacy_pilot, name) is getattr(model_pilot, name)


@pytest.mark.parametrize("module", [
    "corvusai.training.model_pilot", "corvusai.experiments.model_pilot",
])
def test_pilot_cli_help(module):
    result = subprocess.run(
        [sys.executable, "-m", module, "--help"],
        check=True, capture_output=True, text=True, timeout=60,
    )
    assert "--pretrain-steps" in result.stdout
    assert "--sft-steps" in result.stdout


def test_contextual_dataset_and_heldout_sources(tmp_path: Path):
    corpus, manifest, paths, test = build_dataset(tmp_path / "pilot")
    verified = load_manifest(corpus, manifest)
    train, validation = (read_examples(paths[key]) for key in ("train", "validation"))
    assert [len(train), len(validation), len(test)] == [128, 32, 16]
    assert [len(verified.train), len(verified.validation)] == [4, 1]
    check_disjoint(train, validation)
    assert build_tasks() == build_tasks()
    assert len({task.identifier for tasks in build_tasks().values() for task in tasks}) == 176
    for tasks in build_tasks().values():
        for task in tasks:
            assert check_expression(task.reference, task.cases)["correct"]
    for task in test:
        assert all(task.source.encode() not in data for _, data in verified.train + verified.validation)
        prompt = context_instruction(GOAL, {"snippet.py": task.source}, None)
        assert all(example.instruction != prompt for example in train + validation)
    tokenizer = ByteBPE()
    assert all(len(tokenizer.encode_bytes(data)) > 1024
               for _, data in verified.train + verified.validation)
    with pytest.raises(ValueError, match="empty directory"):
        build_dataset(tmp_path / "pilot")


@pytest.mark.parametrize("options", [
    {"pretrain_steps": 0}, {"sft_steps": 0}, {"context_length": 64},
    {"max_new_tokens": 0}, {"batch_size": 0},
])
def test_invalid_pilot_options(tmp_path: Path, options):
    output = tmp_path / "invalid"
    with pytest.raises(ValueError):
        run_pilot(output, **options)
    assert not output.exists()


def test_full_training_chain_and_warm_start(tmp_path: Path):
    output = tmp_path / "pilot"
    report = run_pilot(output, pretrain_steps=1, sft_steps=1, max_new_tokens=2,
                       width=16, batch_size=1)
    assert report["config"]["context_length"] == 512
    assert report["instruction_examples"] == {"train": 128, "validation": 32, "test": 16}
    assert report["parameters"] > 0
    for phase in ("random", "pretrained", "instruction"):
        assert report[phase]["tasks"] == 16
        assert 0 <= report[phase]["correct"] <= 16
        assert len(report[phase]["results"]) == 16
    pretrained = torch.load(output / "pretrain" / "best.pt", weights_only=True)
    initial = torch.load(output / "sft" / "baseline.pt", weights_only=True)
    trained = torch.load(output / "sft" / "best.pt", weights_only=True)
    for name in pretrained["model"]:
        torch.testing.assert_close(pretrained["model"][name], initial["model"][name])
    assert trained["init_checkpoint_sha256"] == report["pretrained"]["checkpoint_sha256"]
    assert trained["tokenizer_sha256"] == report["tokenizer_sha256"]
    assert json.loads((output / "report.json").read_text(encoding="utf-8")) == report
