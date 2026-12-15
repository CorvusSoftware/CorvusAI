"""Persistent memory contracts and failure paths."""

import json
import os
from pathlib import Path

import pytest

from corvusai.agent_memory import (
    forget_memory,
    init_memory,
    load_memory,
    main,
    put_memory,
    resume_task,
    search_memory,
)


@pytest.fixture
def memory(tmp_path: Path):
    root = tmp_path / "repo"
    root.mkdir()
    store = tmp_path / "memory.json"
    init_memory(store, root)
    return store, root


def test_persistent_task_and_linked_notes(memory):
    store, root = memory
    put_memory(store, root, "task-a", "task", "Implement tokenizer", state="active")
    put_memory(store, root, "choice", "decision", "Use UTF-8", task_id="task-a")
    put_memory(store, root, "proof", "verification", "Tests passed",
               evidence="CI run 42", task_id="task-a")
    put_memory(store, root, "task-a", "task", "Tokenizer review", state="blocked")
    result = resume_task(store, root, "task-a")
    assert result["task"]["state"] == "blocked"
    assert result["revision"] == 4
    assert [row["id"] for row in result["notes"]] == ["proof", "choice"]
    assert result["notes_are_operator_assertions"] is True
    assert search_memory(store, root, "utf-8")["records"][0]["id"] == "choice"
    assert search_memory(store, root, "ci RUN", kind="verification")["total"] == 1
    assert search_memory(store, root, limit=1)["truncated"] is True
    assert resume_task(store, root, "task-a", limit=1)["truncated"] is True


def test_forget_requires_explicit_id_and_preserves_links(memory):
    store, root = memory
    put_memory(store, root, "task", "task", "Review", state="active")
    put_memory(store, root, "note", "lesson", "Check tests", task_id="task")
    with pytest.raises(ValueError, match="linked"):
        forget_memory(store, root, "task")
    forget_memory(store, root, "note")
    forget_memory(store, root, "task")
    assert load_memory(store, root)["records"] == []
    with pytest.raises(ValueError, match="Unknown"):
        forget_memory(store, root, "task")


@pytest.mark.parametrize(("identifier", "kind", "summary", "options"), [
    ("../escape", "lesson", "note", {}),
    ("a", "invalid", "note", {}),
    ("a", "lesson", "", {}),
    ("a", "lesson", "x" * 2001, {}),
    ("a", "lesson", "\ud800", {}),
    ("a", "task", "note", {}),
    ("a", "lesson", "note", {"state": "done"}),
    ("a", "lesson", "note", {"task_id": "missing"}),
    ("a", "lesson", 'password = "example-test-only"', {}),
])
def test_invalid_record_does_not_change_memory(memory, identifier, kind, summary, options):
    store, root = memory
    before = store.read_bytes()
    with pytest.raises(ValueError):
        put_memory(store, root, identifier, kind, summary, **options)
    assert store.read_bytes() == before


def test_project_binding_and_no_overwrite(memory, tmp_path):
    store, root = memory
    other = tmp_path / "other"
    other.mkdir()
    with pytest.raises(ValueError, match="project mismatch"):
        load_memory(store, other)
    with pytest.raises(FileExistsError):
        init_memory(store, root)


def test_kind_cannot_change(memory):
    store, root = memory
    put_memory(store, root, "note", "lesson", "Original")
    with pytest.raises(ValueError, match="kind"):
        put_memory(store, root, "note", "decision", "Different")
    assert search_memory(store, root)["records"][0]["summary"] == "Original"


def test_corrupt_store_rejected(memory):
    store, root = memory
    store.write_text('{"format":"unexpected"}', encoding="utf-8")
    with pytest.raises(ValueError, match="fields"):
        load_memory(store, root)


def test_invalid_revision_and_duplicate_records(memory):
    store, root = memory
    put_memory(store, root, "note", "lesson", "Original")
    payload = load_memory(store, root)
    payload["records"].append(payload["records"][0])
    store.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        load_memory(store, root)


def test_symlink_rejected(memory, tmp_path):
    store, root = memory
    link = tmp_path / "linked.json"
    try:
        link.symlink_to(store)
    except OSError:
        pytest.skip("Symlinks not available")
    with pytest.raises(ValueError, match="Symbolic link"):
        load_memory(link, root)


def test_failed_replace_preserves_previous_store(memory, monkeypatch):
    store, root = memory
    original = store.read_bytes()

    def fail(_source, _destination):
        raise OSError("replace failed")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="replace failed"):
        put_memory(store, root, "note", "lesson", "Original")
    assert store.read_bytes() == original
    assert not list(store.parent.glob(".corvus-memory-*.tmp"))


def test_result_limit(memory):
    store, root = memory
    with pytest.raises(ValueError, match="limit"):
        search_memory(store, root, limit=51)


def test_cli_resume(memory, monkeypatch, capsys):
    store, root = memory
    put_memory(store, root, "task", "task", "Review", state="active")
    monkeypatch.setattr("sys.argv", [
        "memory", "resume", "--repo", str(root), "--store", str(store), "--id", "task",
    ])
    main()
    assert json.loads(capsys.readouterr().out)["task"]["id"] == "task"


def test_store_capacity(memory, monkeypatch):
    store, root = memory
    monkeypatch.setattr("corvusai.agent_memory.MAX_RECORDS", 2)
    put_memory(store, root, "a", "lesson", "First")
    put_memory(store, root, "b", "lesson", "Second")
    before = store.read_bytes()
    with pytest.raises(ValueError, match="record limit"):
        put_memory(store, root, "c", "lesson", "Third")
    assert store.read_bytes() == before
    put_memory(store, root, "a", "lesson", "Updated")
    assert search_memory(store, root)["total"] == 2


def test_stale_store_is_not_overwritten(memory, monkeypatch):
    from corvusai import agent_memory

    store, root = memory
    original_read = agent_memory._read
    replacement = load_memory(store, root)
    replacement["revision"] = 1
    newer = json.dumps(replacement).encode()
    calls = 0

    def change_before_check(path):
        nonlocal calls
        calls += 1
        if calls == 2:
            store.write_bytes(newer)
        return original_read(path)

    monkeypatch.setattr(agent_memory, "_read", change_before_check)
    with pytest.raises(ValueError, match="changed during update"):
        put_memory(store, root, "a", "lesson", "First")
    assert store.read_bytes() == newer
    assert not list(store.parent.glob(".corvus-memory-*.tmp"))


def test_hardlink_rejected(memory, tmp_path):
    store, root = memory
    link = tmp_path / "hardlink.json"
    try:
        os.link(store, link)
    except OSError:
        pytest.skip("Hard links not available")
    with pytest.raises(ValueError, match="non-linked"):
        load_memory(link, root)
