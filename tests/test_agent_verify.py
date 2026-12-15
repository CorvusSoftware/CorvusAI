"""Verification contracts for scoped files and externally produced JUnit reports."""

import json
from pathlib import Path

import pytest

from corvusai.agent_verify import MAX_JUNIT_BYTES, main, parse_junit, snapshot, verify


def _junit(*cases: str) -> bytes:
    return ("<testsuites><testsuite>" + "".join(cases) + "</testsuite></testsuites>").encode()


def _case(name: str, outcome: str = "") -> str:
    return f'<testcase classname="tests.demo" name="{name}">{outcome}</testcase>'


@pytest.fixture
def checkout(tmp_path: Path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "main.py").write_text("x = 1\n", encoding="utf-8")
    (root / "other.py").write_text("other = 1\n", encoding="utf-8")
    before = snapshot(root, ["main.py"])
    (root / "main.py").write_text("x = 2\n", encoding="utf-8")
    after = snapshot(root, ["main.py"])
    return root, before, after


def test_comparison_recovers_failure_and_records_new_test(checkout):
    root, before, after = checkout
    baseline = _junit(_case("test_a"), _case("test_b", "<failure/>"))
    candidate = _junit(_case("test_a"), _case("test_b"), _case("test_c"))
    result = verify(root, ["main.py"], before, after,
                    baseline_junit=baseline, candidate_junit=candidate)
    assert result["status"] == "PASS"
    assert result["changed_files"] == ["main.py"]
    assert result["candidate_matches_checkout"]
    assert result["candidate_tests"]["passed"] == 3
    assert result["comparison"]["recovered"][0]["name"] == "test_b"
    assert result["comparison"]["added"][0]["name"] == "test_c"
    assert len(result["candidate_junit_sha256"]) == 64
    assert (root / "main.py").read_bytes() == b"x = 2\n"
    assert (root / "other.py").read_bytes() == b"other = 1\n"


@pytest.mark.parametrize("outcome", ["<failure/>", "<error/>", "<skipped/>"])
def test_regression_blocks(checkout, outcome):
    root, before, after = checkout
    result = verify(root, ["main.py"], before, after,
                    baseline_junit=_junit(_case("test_a")),
                    candidate_junit=_junit(_case("test_a", outcome)))
    assert result["status"] == "BLOCKED"
    assert result["comparison"]["regressions"][0]["name"] == "test_a"


def test_missing_baseline_test_blocks(checkout):
    root, before, after = checkout
    result = verify(root, ["main.py"], before, after,
                    baseline_junit=_junit(_case("test_a"), _case("test_b")),
                    candidate_junit=_junit(_case("test_a")))
    assert result["status"] == "BLOCKED"
    assert result["comparison"]["missing"][0]["name"] == "test_b"


def test_missing_evidence_and_skipped_test_are_partial(checkout):
    root, before, after = checkout
    result = verify(root, ["main.py"], before, after)
    assert result["status"] == "PARTIAL"
    assert result["comparison"] is None
    skipped = _junit(_case("test_a", "<skipped/>"))
    result = verify(root, ["main.py"], before, after,
                    baseline_junit=skipped, candidate_junit=skipped)
    assert result["status"] == "PARTIAL"


def test_candidate_failure_blocks_without_baseline(checkout):
    root, before, after = checkout
    result = verify(root, ["main.py"], before, after,
                    candidate_junit=_junit(_case("test_a", "<failure/>")))
    assert result["status"] == "BLOCKED"


def test_stale_snapshot_and_invalid_python(checkout):
    root, before, after = checkout
    (root / "main.py").write_text("return 1\n", encoding="utf-8")
    passing = _junit(_case("test_a"))
    result = verify(root, ["main.py"], before, after,
                    baseline_junit=passing, candidate_junit=passing)
    assert result["status"] == "BLOCKED"
    assert not result["candidate_matches_checkout"]
    assert result["candidate_snapshot"] == after
    assert result["current_snapshot"] != after
    assert result["syntax"][0]["valid"] is False
    assert len(result["failures"]) == 2


def test_compile_does_not_execute(checkout):
    root, before, _ = checkout
    (root / "main.py").write_text("raise RuntimeError('must never execute')\n", encoding="utf-8")
    result = verify(root, ["main.py"], before, snapshot(root, ["main.py"]))
    assert result["syntax"][0]["valid"] is True
    assert result["status"] == "PARTIAL"


def test_snapshot_scope_and_fingerprint_validation(checkout):
    root, before, after = checkout
    with pytest.raises(ValueError, match="scope"):
        verify(root, ["other.py"], before, after)
    before["files"]["main.py"] = "bad"
    with pytest.raises(ValueError, match="fingerprint"):
        verify(root, ["main.py"], before, after)


@pytest.mark.parametrize("raw", [
    b"not xml", b"<testsuite/>", b"<other/>", b"\xff",
    b'<!DOCTYPE testsuite [<!ENTITY x "x">]><testsuite/>',
    b"<testsuite>\x00</testsuite>",
    b'<testsuite tests="2"><testcase classname="c" name="n"/></testsuite>',
    b'<testsuite failures="0"><testcase classname="c" name="n"><failure/></testcase></testsuite>',
    _junit(_case("duplicate"), _case("duplicate")),
    _junit(_case("ambiguous", "<failure/><skipped/>")),
    _junit('<testcase name="missing-class"/>'),
    _junit(_case("unsupported", "<unknown/>")),
])
def test_bad_junit_rejected(raw):
    with pytest.raises(ValueError):
        parse_junit(raw)


def test_junit_limit_and_pytest_shape():
    with pytest.raises(ValueError, match="size limit"):
        parse_junit(b"x" * (MAX_JUNIT_BYTES + 1))
    raw = (b'<?xml version="1.0" encoding="utf-8"?>'
           b'<testsuites><testsuite name="pytest" tests="2" failures="1" errors="0" skipped="0">'
           b'<testcase classname="tests.demo" name="test_a" time="0.1"/>'
           b'<testcase classname="tests.demo" name="test_b"><failure message="failed">trace'
           b'</failure><system-out>output</system-out></testcase></testsuite></testsuites>')
    assert parse_junit(raw) == {("tests.demo", "test_a"): "passed",
                                ("tests.demo", "test_b"): "failed"}


def test_cli_partial_exit(checkout, tmp_path, monkeypatch, capsys):
    root, before, after = checkout
    a, b = tmp_path / "before.json", tmp_path / "after.json"
    a.write_text(json.dumps(before), encoding="utf-8")
    b.write_text(json.dumps(after), encoding="utf-8")
    monkeypatch.setattr("sys.argv", [
        "verify", "verify", "--repo", str(root), "--file", "main.py",
        "--baseline", str(a), "--candidate", str(b),
    ])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert json.loads(capsys.readouterr().out)["status"] == "PARTIAL"
