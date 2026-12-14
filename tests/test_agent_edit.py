"""Approval, stale-file and filesystem boundaries for the editing engine."""

import copy
import os
import stat
from pathlib import Path

import pytest

from corvusai.agent_edit import apply_edit, preview_edit
from corvusai.agent_runtime import MAX_FILE_BYTES, make_plan, run_plan


@pytest.fixture
def checkout(tmp_path: Path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "main.py").write_bytes(b"def add(x):\r\n    return x + 1\r\n")
    (root / "other.py").write_bytes(b"other = 1\n")
    return root


def test_preview_then_explicit_apply(checkout):
    path = checkout / "main.py"
    original = path.read_bytes()
    mode = stat.S_IMODE(path.stat().st_mode)
    replacement = "def add(x):\r\n    return x + 2\r\n"
    preview = preview_edit(checkout, "main.py", replacement)
    assert preview == preview_edit(checkout, "main.py", replacement)
    assert path.read_bytes() == original
    assert "-    return x + 1" in preview["diff"]
    assert "+    return x + 2" in preview["diff"]
    result = apply_edit(checkout, "main.py", preview, preview["approval_sha256"])
    assert result["applied"] is True
    assert path.read_bytes() == replacement.encode()
    assert stat.S_IMODE(path.stat().st_mode) == mode
    assert (checkout / "other.py").read_bytes() == b"other = 1\n"
    assert not list(checkout.glob(".corvus-edit-*"))
    with pytest.raises(ValueError, match="changed since preview"):
        apply_edit(checkout, "main.py", preview, preview["approval_sha256"])


@pytest.mark.parametrize("approval", ["", "0" * 64, "é" * 64])
def test_wrong_approval_is_rejected(checkout, approval):
    before = (checkout / "main.py").read_bytes()
    preview = preview_edit(checkout, "main.py", "x = 2\n")
    with pytest.raises(ValueError, match="[Aa]pproval"):
        apply_edit(checkout, "main.py", preview, approval)
    assert (checkout / "main.py").read_bytes() == before


@pytest.mark.parametrize("field,value", [
    ("replacement", "x = 999\n"), ("after_sha256", "0" * 64),
])
def test_tampered_proposal(checkout, field, value):
    preview = preview_edit(checkout, "main.py", "x = 2\n")
    changed = copy.deepcopy(preview)
    changed["proposal"][field] = value
    with pytest.raises(ValueError, match="integrity"):
        apply_edit(checkout, "main.py", changed, preview["approval_sha256"])


def test_tampered_diff(checkout):
    preview = preview_edit(checkout, "main.py", "x = 2\n")
    preview["diff"] = "Misleading preview"
    with pytest.raises(ValueError, match="integrity"):
        apply_edit(checkout, "main.py", preview, preview["approval_sha256"])


def test_stale_source(checkout):
    preview = preview_edit(checkout, "main.py", "x = 2\n")
    (checkout / "main.py").write_bytes(b"x = 3\n")
    with pytest.raises(ValueError, match="changed since preview"):
        apply_edit(checkout, "main.py", preview, preview["approval_sha256"])
    assert (checkout / "main.py").read_bytes() == b"x = 3\n"


def test_approval_is_bound_to_checkout_and_file(checkout, tmp_path):
    preview = preview_edit(checkout, "main.py", "x = 2\n")
    with pytest.raises(ValueError, match="target"):
        apply_edit(checkout, "other.py", preview, preview["approval_sha256"])
    other = tmp_path / "other"
    other.mkdir()
    (other / "main.py").write_bytes((checkout / "main.py").read_bytes())
    with pytest.raises(ValueError, match="target"):
        apply_edit(other, "main.py", preview, preview["approval_sha256"])


@pytest.mark.parametrize("replacement", [
    "", "def broken(:", "x = 1\x00", "\ud800", "x = 1\n" * MAX_FILE_BYTES,
])
def test_invalid_replacement(checkout, replacement):
    before = (checkout / "main.py").read_bytes()
    with pytest.raises(ValueError):
        preview_edit(checkout, "main.py", replacement)
    assert (checkout / "main.py").read_bytes() == before


def test_path_and_link_boundary(checkout, tmp_path):
    with pytest.raises(ValueError):
        preview_edit(checkout, "../outside.py", "x = 2\n")
    with pytest.raises(FileNotFoundError):
        preview_edit(checkout, "missing.py", "x = 2\n")
    outside = tmp_path / "outside.py"
    outside.write_bytes(b"x = 1\n")
    link = checkout / "linked.py"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("Symlinks not available")
    with pytest.raises(ValueError, match="Symbolic link"):
        preview_edit(checkout, "linked.py", "x = 2\n")
    assert outside.read_bytes() == b"x = 1\n"


def test_apply_failure_keeps_original_and_cleans_temp(checkout, monkeypatch):
    before = (checkout / "main.py").read_bytes()
    preview = preview_edit(checkout, "main.py", "x = 2\n")

    def fail(_source, _destination):
        raise OSError("replace failed")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="replace failed"):
        apply_edit(checkout, "main.py", preview, preview["approval_sha256"])
    assert (checkout / "main.py").read_bytes() == before
    assert not list(checkout.glob(".corvus-edit-*"))


def test_read_only_runtime_cannot_apply_edits(checkout):
    plan = make_plan("inspect", ["main.py"])
    plan["actions"].append({"tool": "apply_edit", "args": {"path": "main.py"}})
    with pytest.raises(ValueError, match="forbidden"):
        run_plan(checkout, ["main.py"], plan)


def test_syntax_check_does_not_execute_replacement(checkout):
    source = "raise RuntimeError('must never execute')\n"
    preview = preview_edit(checkout, "main.py", source)
    assert apply_edit(checkout, "main.py", preview, preview["approval_sha256"])["applied"]
    assert (checkout / "main.py").read_bytes() == source.encode()
