"""Resumable loop contracts and independent approval boundaries."""

import hashlib
import json
import os
from pathlib import Path

import pytest

from corvusai import agent_edit, agent_execution, agent_loop
from corvusai.corvuscode import main

PATHS = ["main.py", "test_main.py"]
IMAGE = "sha256:" + "a" * 64
XML_PASS = '<testsuite tests="1"><testcase classname="test_main" name="test_add"/></testsuite>'
XML_FAIL = XML_PASS.replace("/>", "><failure/></testcase>")


def _result(preview, *, failed=False):
    xml = XML_FAIL if failed else XML_PASS
    return {"format": "corvus-agent-execution-result-v1", **preview,
            "exit_code": int(failed), "status": "BLOCKED" if failed else "PASS",
            "junit_xml": xml, "junit_sha256": hashlib.sha256(xml.encode()).hexdigest(),
            "tests": {"passed": int(not failed), "failed": int(failed), "error": 0, "skipped": 0}}


@pytest.fixture
def workflow(tmp_path: Path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "main.py").write_text("def add(x):\n    return x\n", encoding="utf-8")
    (root / "test_main.py").write_text("from main import add\n\ndef test_add():\n    assert add(2) == 3\n",
                                       encoding="utf-8")
    session = agent_loop.start(root, PATHS, "main.py", "Fix add", ["test_main.py"], IMAGE)
    return root, session, _result(session["baseline"], failed=True)


def _edit(workflow):
    root, session, baseline = workflow
    preview = agent_loop.propose(root, PATHS, session, baseline, "def add(x):\n    return x + 1\n")
    receipt = agent_edit.apply_edit(root, "main.py", preview, preview["approval_sha256"])
    return preview, receipt


def test_resumable_cycle(workflow, monkeypatch):
    root, session, baseline = workflow

    def forbidden(*_args, **_kwargs):
        pytest.fail("Loop must never execute a test")

    monkeypatch.setattr(agent_execution, "execute", forbidden)
    original = (root / "main.py").read_bytes()
    preview = agent_loop.propose(root, PATHS, session, baseline, "def add(x):\n    return x + 1\n")
    assert (root / "main.py").read_bytes() == original
    receipt = agent_edit.apply_edit(root, "main.py", preview, preview["approval_sha256"])
    session = json.loads(json.dumps(session))
    candidate = agent_loop.candidate(root, PATHS, session, baseline, preview, receipt)
    assert candidate["approval_sha256"] != session["baseline"]["approval_sha256"]
    result = agent_loop.finish(root, PATHS, session, baseline, preview, receipt, _result(candidate))
    assert result["status"] == "PASS"
    assert result["verification"]["changed_files"] == ["main.py"]
    assert result["verification"]["comparison"]["recovered"][0]["name"] == "test_add"
    assert result["next"] == "review_and_record"


@pytest.mark.parametrize("field", ["junit_sha256", "approval_sha256", "status", "exit_code"])
def test_invalid_baseline_evidence(workflow, field):
    root, session, baseline = workflow
    baseline[field] = "invalid"
    with pytest.raises(ValueError):
        agent_loop.propose(root, PATHS, session, baseline, "x = 2\n")


def test_stale_baseline(workflow):
    root, session, baseline = workflow
    (root / "main.py").write_text("x = 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Baseline source changed"):
        agent_loop.propose(root, PATHS, session, baseline, "x = 2\n")


def test_test_file_cannot_be_target(workflow):
    root, _, _ = workflow
    with pytest.raises(ValueError, match="non-test"):
        agent_loop.start(root, PATHS, "test_main.py", "Fix", ["test_main.py"], IMAGE)


def test_tampered_receipt_and_unexpected_file_change(workflow):
    root, session, baseline = workflow
    preview, receipt = _edit(workflow)
    with pytest.raises(ValueError, match="receipt"):
        agent_loop.candidate(root, PATHS, session, baseline, preview, {**receipt, "applied": False})
    (root / "test_main.py").write_text("def test_add(): pass\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unexpected candidate"):
        agent_loop.candidate(root, PATHS, session, baseline, preview, receipt)


def test_failed_candidate_stays_blocked(workflow):
    root, session, baseline = workflow
    preview, receipt = _edit(workflow)
    candidate = agent_loop.candidate(root, PATHS, session, baseline, preview, receipt)
    report = agent_loop.finish(root, PATHS, session, baseline, preview, receipt,
                               _result(candidate, failed=True))
    assert report["status"] == "BLOCKED"
    assert report["next"] == "review_and_retry"
    with pytest.raises(ValueError, match="does not match"):
        agent_loop.finish(root, PATHS, session, baseline, preview, receipt, baseline)


def test_scope_and_policy_cannot_change(workflow):
    root, session, baseline = workflow
    with pytest.raises(ValueError):
        agent_loop.propose(root, ["main.py"], session, baseline, "x = 2\n")
    session["baseline"]["plan"]["policy"]["network"] = "host"
    with pytest.raises(ValueError, match="policy"):
        agent_loop.propose(root, PATHS, session, baseline, "x = 2\n")


def test_cli_start_and_resume(workflow, tmp_path, capsys):
    root, session, baseline = workflow
    scope = ["--repo", str(root), "--file", "main.py", "--file", "test_main.py"]
    main(["loop", "start", *scope, "--target", "main.py", "--goal", "Fix add",
          "--test", "test_main.py", "--image", IMAGE])
    assert json.loads(capsys.readouterr().out) == session
    session_path = tmp_path / "session.json"
    baseline_path = tmp_path / "baseline.json"
    replacement = tmp_path / "replacement.py"
    session_path.write_text(json.dumps(session), encoding="utf-8")
    baseline_path.write_text(json.dumps(baseline), encoding="utf-8")
    replacement.write_text("x = 2\n", encoding="utf-8")
    main(["loop", "propose", *scope, "--session", str(session_path),
          "--baseline-result", str(baseline_path), "--replacement", str(replacement)])
    assert json.loads(capsys.readouterr().out)["proposal"]["replacement"] == "x = 2\n"
    assert "return x\n" in (root / "main.py").read_text()


def test_missing_evidence_and_inconsistent_exit_rejected(workflow):
    root, session, baseline = workflow
    with pytest.raises(ValueError, match="no JUnit"):
        agent_loop.propose(root, PATHS, session, {**baseline, "junit_xml": None}, "x = 2\n")
    with pytest.raises(TypeError, match="must be a string"):
        agent_loop.propose(root, PATHS, session, {**baseline, "junit_xml": 123}, "x = 2\n")
    with pytest.raises(ValueError, match="disagrees"):
        agent_loop.propose(root, PATHS, session, {**baseline, "exit_code": 0}, "x = 2\n")


def test_skipped_candidate_does_not_pass(workflow):
    root, session, baseline = workflow
    preview, receipt = _edit(workflow)
    candidate = agent_loop.candidate(root, PATHS, session, baseline, preview, receipt)
    xml = XML_PASS.replace("/>", "><skipped/></testcase>")
    result = {**_result(candidate), "status": "PARTIAL", "junit_xml": xml,
              "junit_sha256": hashlib.sha256(xml.encode()).hexdigest(),
              "tests": {"passed": 0, "failed": 0, "error": 0, "skipped": 1}}
    report = agent_loop.finish(root, PATHS, session, baseline, preview, receipt, result)
    assert report["status"] == "PARTIAL"


@pytest.mark.skipif(not os.environ.get("CORVUS_TEST_DOCKER_IMAGE"),
                    reason="Real Docker loop requires an explicit reviewed local image")
def test_real_reviewed_docker_correction(workflow):
    root, _, _ = workflow
    image = os.environ["CORVUS_TEST_DOCKER_IMAGE"]
    selected_tests = ["test_main.py"]
    session = agent_loop.start(root, PATHS, "main.py", "Fix add", selected_tests, image, timeout=60)
    baseline = session["baseline"]
    before = agent_execution.execute(root, PATHS, selected_tests, image, baseline,
                                     baseline["approval_sha256"], timeout=60)
    assert before["status"] == "BLOCKED", before
    preview, receipt = _edit((root, session, before))
    candidate = agent_loop.candidate(root, PATHS, session, before, preview, receipt)
    after = agent_execution.execute(root, PATHS, selected_tests, image, candidate,
                                    candidate["approval_sha256"], timeout=60)
    report = agent_loop.finish(root, PATHS, session, before, preview, receipt, after)
    assert report["status"] == "PASS", report
    assert report["verification"]["comparison"]["recovered"][0]["name"] == "test_add"
