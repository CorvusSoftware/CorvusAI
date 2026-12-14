"""Restricted expression safety and reproducible code-pilot contracts."""

import json
from pathlib import Path

import pytest

from corvusai.evaluation.restricted import check_expression
from corvusai.training.code_pilot import build_dataset, build_tasks, evaluate, run_pilot
from corvusai.training.manifest import load_manifest


@pytest.mark.parametrize("source", ["x + 2", "2 + x", "x - -2", "x if x > 0 else x + 0"])
def test_supported_expressions(source):
    cases = [(0, 2), (3, 5)] if "else" not in source else [(0, 0), (3, 3)]
    result = check_expression(source, cases)
    assert result["supported"] is True
    assert result["correct"] is True


@pytest.mark.parametrize("source", [
    "__import__('os').system('echo forbidden')", "x.__class__", "open('test')",
    "x if x > 0 else open('test')", "2 ** 10000000", "[x for x in range(10)]",
    "x; print(x)", "True", "1000000001", "x + " * 100 + "x",
    " " * 513, "y + 2", "x if x > 0 < 5 else 0",
])
def test_unsupported_expressions_never_run(source):
    assert check_expression(source, [(1, 1)]) == {
        "supported": False, "cases_passed": 0, "cases": 1, "correct": False,
    }


def test_supported_but_incorrect_or_undefined():
    assert check_expression("x + 1", [(1, 2), (2, 4)])["cases_passed"] == 1
    assert check_expression("x // 0", [(1, 1)])["correct"] is False
    assert check_expression("x * 1000000000", [(10, 10000000000)])["correct"] is False


def test_synthetic_splits_and_reference_correctness(tmp_path: Path):
    splits = build_tasks()
    assert [len(splits[key]) for key in ("train", "validation", "test")] == [128, 32, 32]
    assert splits == build_tasks()
    ids = {task.identifier for split in splits.values() for task in split}
    assert len(ids) == 192
    for split in splits.values():
        for task in split:
            assert check_expression(task.reference, task.cases)["correct"] is True
    corpus, path, test = build_dataset(tmp_path / "pilot")
    verified = load_manifest(corpus, path)
    assert len(verified.train) == 128
    assert len(verified.validation) == 32
    assert len(list(corpus.rglob("*.py"))) == 160
    assert all(task.prompt.encode() not in data for task in test
               for _, data in verified.train + verified.validation)
    assert len(json.loads((path.parent / "test_tasks.json").read_text())) == 32
    with pytest.raises(ValueError, match="empty directory"):
        build_dataset(path.parent)


def test_scoring_accepts_equivalent_expressions_and_rejects_bad_prefix():
    tasks = [task for task in build_tasks()["test"] if task.family == "add"]

    class Equivalent:
        def complete(self, prompt, **_kwargs):
            n = next(task.reference.split()[-1] for task in tasks if task.prompt == prompt)
            return f"{prompt}{n} + x\nignored"

    class BadPrefix:
        def complete(self, _prompt, **_kwargs):
            return "wrong"

    result = evaluate(Equivalent(), tasks, seed=42)
    assert result["correct"] == len(tasks)
    assert result["exact_matches"] == 0
    assert evaluate(BadPrefix(), tasks, seed=42)["correct"] == 0


def test_end_to_end_cpu_pilot(tmp_path: Path):
    output = tmp_path / "run"
    report = run_pilot(output, steps=1, max_new_tokens=2)
    assert report["train_tasks"] == 128
    assert report["validation_tasks"] == report["test_tasks"] == 32
    assert report["parameters"] > 0
    for key in ("baseline", "trained"):
        assert report[key]["tasks"] == 32
        assert 0 <= report[key]["correct"] <= 32
        assert len(report[key]["results"]) == 32
    assert (output / "model" / "best.pt").is_file()
    assert json.loads((output / "report.json").read_text()) == report
