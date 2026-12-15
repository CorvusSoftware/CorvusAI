"""Read-only verification of scoped source snapshots and external JUnit evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET

from corvusai.agent_runtime import MAX_PLAN_BYTES, _read_bounded, approved_files, capture

SNAPSHOT_FORMAT = "corvus-agent-snapshot-v1"
REPORT_FORMAT = "corvus-agent-verification-v1"
MAX_JUNIT_BYTES = 2 * 1024 * 1024
MAX_TESTS = 10_000
_SHA = re.compile(r"[0-9a-f]{64}")
_STATUSES = {"failure": "failed", "error": "error", "skipped": "skipped"}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _snapshot(root: Path, sources: dict[str, str]) -> dict:
    return {"format": SNAPSHOT_FORMAT, "root": str(root),
            "files": {name: _sha(source.encode("utf-8"))
                      for name, source in sources.items()}}


def snapshot(root: Path, paths: list[str]) -> dict:
    root = root.resolve(strict=True)
    return _snapshot(root, capture(root, paths))


def _validate_snapshot(value: object, root: Path, paths: list[str]) -> dict:
    if not isinstance(value, dict):
        raise TypeError("Snapshot must be an object")
    if set(value) != {"format", "root", "files"}:
        raise ValueError("Invalid snapshot fields")
    if value["format"] != SNAPSHOT_FORMAT or value["root"] != str(root):
        raise ValueError("Snapshot format or checkout mismatch")
    fingerprints = value["files"]
    if not isinstance(fingerprints, dict) or set(fingerprints) != set(paths):
        raise ValueError("Snapshot scope mismatch")
    if any(not isinstance(digest, str) or _SHA.fullmatch(digest) is None
           for digest in fingerprints.values()):
        raise ValueError("Invalid snapshot fingerprint")
    return value


def _counts(statuses: dict[tuple[str, str], str]) -> dict[str, int]:
    counts = Counter(statuses.values())
    return {"tests": len(statuses), "passed": counts["passed"], "failed": counts["failed"],
            "errors": counts["error"], "skipped": counts["skipped"]}


def _check_counts(element: ET.Element, statuses: dict[tuple[str, str], str]) -> None:
    counts = _counts(statuses)
    for attribute, actual in (("tests", counts["tests"]), ("failures", counts["failed"]),
                              ("errors", counts["errors"]), ("skipped", counts["skipped"])):
        declared = element.get(attribute)
        if declared is not None and declared != str(actual):
            raise ValueError(f"Inconsistent JUnit {attribute} count")


def _identity(value: str | None) -> str:
    if value is None or not value.strip() or len(value) > 512:
        raise ValueError("Invalid JUnit testcase identity")
    return value


def parse_junit(raw: bytes) -> dict[tuple[str, str], str]:
    """Accept bounded UTF-8 JUnit reports without DTDs or executable content."""
    if len(raw) > MAX_JUNIT_BYTES:
        raise ValueError("JUnit report exceeds size limit")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("JUnit report must be UTF-8") from exc
    if "\x00" in text or "<!DOCTYPE" in text.upper() or "<!ENTITY" in text.upper():
        raise ValueError("JUnit DTDs, entities and NUL bytes are forbidden")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise ValueError("Malformed JUnit XML") from exc
    if root.tag == "testsuite":
        suites = [root]
    elif root.tag == "testsuites" and all(child.tag == "testsuite" for child in root):
        suites = list(root)
    else:
        raise ValueError("Unsupported JUnit structure")
    statuses = {}
    for suite in suites:
        local = {}
        for case in suite:
            if case.tag in ("properties", "system-out", "system-err"):
                continue
            if case.tag != "testcase":
                raise ValueError("Unsupported JUnit suite element")
            key = (_identity(case.get("classname")), _identity(case.get("name")))
            if key in statuses or key in local:
                raise ValueError("Duplicate JUnit testcase")
            if any(child.tag not in (*_STATUSES, "properties", "system-out", "system-err")
                   for child in case):
                raise ValueError("Unsupported JUnit testcase element")
            outcomes = [_STATUSES[child.tag] for child in case if child.tag in _STATUSES]
            if len(outcomes) > 1:
                raise ValueError("Ambiguous JUnit testcase outcome")
            local[key] = outcomes[0] if outcomes else "passed"
            if len(statuses) + len(local) > MAX_TESTS:
                raise ValueError("JUnit testcase limit exceeded")
        _check_counts(suite, local)
        statuses.update(local)
    if root.tag == "testsuites":
        _check_counts(root, statuses)
    if not statuses:
        raise ValueError("JUnit report contains no testcases")
    return statuses


def _compare(before: dict[tuple[str, str], str],
             after: dict[tuple[str, str], str]) -> dict:
    def rows(keys):
        return [{"classname": key[0], "name": key[1],
                 "before": before.get(key), "after": after.get(key)} for key in sorted(keys)]

    missing = before.keys() - after.keys()
    added = after.keys() - before.keys()
    shared = before.keys() & after.keys()
    regressions = {key for key in shared if before[key] == "passed" and after[key] != "passed"}
    recovered = {key for key in shared if before[key] != "passed" and after[key] == "passed"}
    return {"baseline": _counts(before), "candidate": _counts(after),
            "regressions": rows(regressions), "missing": rows(missing),
            "added": rows(added), "recovered": rows(recovered)}


def _syntax_checks(sources: dict[str, str]) -> list[dict]:
    results = []
    for name, source in sources.items():
        if Path(name).suffix != ".py":
            continue
        try:
            # Compile without running the code; also catches invalid statement contexts.
            compile(source.encode("utf-8"), name, "exec", dont_inherit=True)
        except (SyntaxError, ValueError, RecursionError) as exc:
            results.append({"path": name, "valid": False, "line": getattr(exc, "lineno", None),
                            "message": str(getattr(exc, "msg", "Parser rejected source"))[:300]})
        else:
            results.append({"path": name, "valid": True})
    return results


def verify(root: Path, paths: list[str], baseline: object, candidate: object, *,
           baseline_junit: bytes | None = None, candidate_junit: bytes | None = None) -> dict:
    """Compare operator-provided evidence without executing tests or source code."""
    names = list(approved_files(paths))
    root = root.resolve(strict=True)
    before = _validate_snapshot(baseline, root, names)
    expected = _validate_snapshot(candidate, root, names)
    sources = capture(root, names)
    actual = _snapshot(root, sources)
    stale = expected != actual
    changed = sorted(name for name in names if before["files"][name] != actual["files"][name])
    checks = _syntax_checks(sources)
    old = parse_junit(baseline_junit) if baseline_junit is not None else None
    new = parse_junit(candidate_junit) if candidate_junit is not None else None
    comparison = _compare(old, new) if old is not None and new is not None else None
    failures = []
    gaps = []
    if stale:
        failures.append("Candidate snapshot no longer matches checkout")
    if any(not check["valid"] for check in checks):
        failures.append("Python compilation check failed")
    if new is not None and any(status in ("failed", "error") for status in new.values()):
        failures.append("Candidate tests failed")
    if comparison is not None:
        if comparison["regressions"]:
            failures.append("Previously passing tests regressed")
        if comparison["missing"]:
            failures.append("Baseline testcases missing from candidate")
    if old is None or new is None:
        gaps.append("Both baseline and candidate JUnit reports are required")
    if new is not None and any(status == "skipped" for status in new.values()):
        gaps.append("Candidate contains skipped tests")
    status = "BLOCKED" if failures else "PARTIAL" if gaps else "PASS"
    return {
        "format": REPORT_FORMAT, "status": status, "scope": names, "changed_files": changed,
        "candidate_matches_checkout": not stale, "syntax": checks,
        "baseline_snapshot": before, "candidate_snapshot": expected,
        "current_snapshot": actual,
        "baseline_junit_sha256": _sha(baseline_junit) if baseline_junit is not None else None,
        "candidate_junit_sha256": _sha(candidate_junit) if candidate_junit is not None else None,
        "baseline_tests": _counts(old) if old is not None else None,
        "candidate_tests": _counts(new) if new is not None else None,
        "comparison": comparison, "failures": failures, "gaps": gaps,
        "notes": "Scoped static checks and operator-supplied reports only; test provenance, "
                 "coverage, environment equivalence and full repository state are not certified.",
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("snapshot")
    check = commands.add_parser("verify")
    check.add_argument("--baseline", type=Path, required=True)
    check.add_argument("--candidate", type=Path, required=True)
    check.add_argument("--baseline-junit", type=Path)
    check.add_argument("--candidate-junit", type=Path)
    for command in commands.choices.values():
        command.add_argument("--repo", type=Path, required=True)
        command.add_argument("--file", action="append", required=True)
    args = parser.parse_args(argv)
    if args.command == "snapshot":
        result = snapshot(args.repo, args.file)
    else:
        result = verify(
            args.repo, args.file,
            json.loads(_read_bounded(args.baseline, MAX_PLAN_BYTES)),
            json.loads(_read_bounded(args.candidate, MAX_PLAN_BYTES)),
            baseline_junit=(_read_bounded(args.baseline_junit, MAX_JUNIT_BYTES)
                            if args.baseline_junit is not None else None),
            candidate_junit=(_read_bounded(args.candidate_junit, MAX_JUNIT_BYTES)
                             if args.candidate_junit is not None else None),
        )
    print(json.dumps(result, indent=2, ensure_ascii=True))
    if args.command == "verify" and result["status"] != "PASS":
        raise SystemExit(1 if result["status"] == "BLOCKED" else 2)


if __name__ == "__main__":
    main()
