"""CorvusAgent read-only planning and permission boundary tests."""

import json
from pathlib import Path

import pytest

from corvusai.agent_runtime import (
    MAX_FILE_BYTES,
    approved_files,
    capture,
    make_plan,
    propose_plan,
    run_plan,
    validate_plan,
)


@pytest.fixture
def repo(tmp_path: Path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "main.py").write_text("def add(x):\n    return x + 1\n", encoding="utf-8")
    (root / "broken.py").write_text("def bad(:\n", encoding="utf-8")
    (root / "private.py").write_text("private = 1\n", encoding="utf-8")
    return root


def test_plan_and_run_are_read_only(repo):
    paths = ["main.py", "broken.py"]
    before = {p.name: p.read_bytes() for p in repo.iterdir()}
    plan = make_plan("Inspect addition", paths, "return")
    assert plan == make_plan("Inspect addition", paths, "return")
    result = run_plan(repo, paths, plan)
    assert result["permissions"] == "read-only"
    assert result["actions_completed"] == 6
    observations = result["observations"]
    assert observations[0]["result"]["files"] == paths
    assert observations[1]["result"]["matches"][0]["path"] == "main.py"
    assert observations[3]["result"]["valid"] is True
    assert observations[5]["result"]["valid"] is False
    assert len(result["file_sha256"]["main.py"]) == 64
    assert "private.py" not in json.dumps(result)
    assert before == {p.name: p.read_bytes() for p in repo.iterdir()}


@pytest.mark.parametrize("name", [
    "../outside.py", "/tmp/file.py", "C:/file.py", "a\\b.py", "a/../b.py",
    ".git/config.py", ".env", "checkpoints/model.py", "a//b.py", "x.bin",
])
def test_bad_path(name):
    with pytest.raises(ValueError):
        approved_files([name])


@pytest.mark.parametrize("action", [
    {"tool": "shell", "args": {"command": "echo hi"}},
    {"tool": "write_file", "args": {"path": "main.py", "content": "x"}},
    {"tool": "read_file", "args": {"path": "private.py"}},
    {"tool": "list_files", "args": {"root": "/"}},
    {"tool": "search", "args": {"query": ""}},
    {"tool": "read_file", "args": {"path": ["main.py"]}},
    {"tool": "list_files", "args": {}, "approval": True},
])
def test_invalid_action_rejects_entire_plan(repo, action):
    plan = {"goal": "test", "actions": [{"tool": "list_files", "args": {}}, action]}
    with pytest.raises(ValueError):
        run_plan(repo, ["main.py"], plan)


def test_budget_and_duplicate_approval():
    with pytest.raises(ValueError, match="Duplicate"):
        approved_files(["main.py", "main.py"])
    with pytest.raises(ValueError, match="between"):
        approved_files([f"f{i}.py" for i in range(13)])
    plan = {"goal": "test", "actions": [{"tool": "list_files", "args": {}}] * 33}
    with pytest.raises(ValueError, match="between"):
        validate_plan(plan, ["main.py"])


def test_symlink_and_size_boundary(repo, tmp_path):
    outside = tmp_path / "outside.py"
    outside.write_text("outside = 1", encoding="utf-8")
    link = repo / "link.py"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("Symlinks not available")
    with pytest.raises(ValueError, match="Symbolic link"):
        capture(repo, ["link.py"])
    folder = repo / "linked"
    folder.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="Symbolic link"):
        capture(repo, ["linked/outside.py"])
    (repo / "large.py").write_bytes(b"x" * (MAX_FILE_BYTES + 1))
    with pytest.raises(ValueError, match="size limit"):
        capture(repo, ["large.py"])


def test_binary_and_search_limit(repo):
    (repo / "binary.py").write_bytes(b"x\x00")
    with pytest.raises(ValueError, match="Binary"):
        capture(repo, ["binary.py"])
    (repo / "main.py").write_text("match\n" * 25, encoding="utf-8")
    plan = {"goal": "test", "actions": [{"tool": "search", "args": {"query": "match"}}]}
    result = run_plan(repo, ["main.py"], plan)["observations"][0]["result"]
    assert len(result["matches"]) == 20
    assert result["truncated"] is True


def test_model_proposal_is_validated_and_not_executed():
    class Fake:
        def __init__(self, response):
            self.response = response

        def complete(self, prompt, **_kwargs):
            return prompt + self.response

    proposal = '{"actions":[{"tool":"read_file","args":{"path":"main.py"}}]}'
    result = propose_plan(Fake(proposal), "Inspect", ["main.py"])
    assert result["actions"][0]["tool"] == "read_file"
    with pytest.raises(ValueError, match="not approved"):
        propose_plan(Fake(proposal.replace("main.py", "private.py")), "Inspect", ["main.py"])
    with pytest.raises(ValueError, match="valid JSON"):
        propose_plan(Fake("not a JSON plan"), "Inspect", ["main.py"])


def test_syntax_check_never_executes_source(repo):
    path = repo / "main.py"
    path.write_text("raise RuntimeError('must never execute')\n", encoding="utf-8")
    plan = {"goal": "inspect", "actions": [
        {"tool": "check_syntax", "args": {"path": "main.py"}},
    ]}
    result = run_plan(repo, ["main.py"], plan)
    assert result["observations"][0]["result"]["valid"] is True
