"""Resumable, operator-led correction cycle over explicit local artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from corvusai import agent_edit, agent_execution, agent_runtime, agent_verify

FORMAT = "corvus-agent-loop-v1"
MAX_RESULT_BYTES = 16 * 1024 * 1024


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def start(root: Path, paths: list[str], target: str, goal: str, tests: list[str],
          image: str, *, timeout: int = 30) -> dict:
    """Prepare a baseline run, without executing anything or editing files."""
    plan = agent_runtime.make_plan(goal, paths)
    baseline = agent_execution.preview_execution(root, paths, tests, image, timeout=timeout)
    if target not in paths or target in tests:
        raise ValueError("Edit target must be an approved non-test Python file")
    return {"format": FORMAT, "goal": plan["goal"], "target": target,
            "baseline": baseline, "inspection_plan": plan}


def _state(root: Path, paths: list[str], session: object) -> tuple[dict, dict, dict]:
    """Reconstruct the current execution preview with the original policy and scope."""
    if not isinstance(session, dict) or set(session) != {
        "format", "goal", "target", "baseline", "inspection_plan",
    } or session["format"] != FORMAT:
        raise ValueError("Invalid loop session")
    baseline = session["baseline"]
    if not isinstance(baseline, dict) or set(baseline) != {"plan", "approval_sha256"}:
        raise ValueError("Invalid baseline preview")
    plan = baseline["plan"]
    if not isinstance(plan, dict) or not {"tests", "image", "timeout_seconds", "files"} <= plan.keys():
        raise ValueError("Invalid baseline plan")
    current = agent_execution.preview_execution(
        root, paths, plan["tests"], plan["image"], timeout=plan["timeout_seconds"],
    )
    expected = {**current["plan"], "files": plan["files"]}
    if plan != expected or baseline["approval_sha256"] != agent_execution._approval(expected):
        raise ValueError("Baseline policy or approval mismatch")
    before = {"format": agent_verify.SNAPSHOT_FORMAT, "root": str(root.resolve(strict=True)),
              "files": plan["files"]}
    agent_verify._validate_snapshot(before, root.resolve(strict=True), paths)
    if session["target"] not in paths or session["target"] in plan["tests"]:
        raise ValueError("Invalid edit target")
    if session["inspection_plan"] != agent_runtime.make_plan(session["goal"], paths):
        raise ValueError("Inspection plan mismatch")
    return baseline, current, before


def _evidence(result: object, preview: dict) -> tuple[bytes, str]:
    if not isinstance(result, dict) or result.get("format") != "corvus-agent-execution-result-v1":
        raise ValueError("Invalid execution result")
    if (result.get("plan") != preview["plan"]
            or result.get("approval_sha256") != preview["approval_sha256"]):
        raise ValueError("Execution evidence does not match preview")
    xml = result.get("junit_xml")
    if xml is None:
        raise ValueError("Execution result has no JUnit evidence")
    if not isinstance(xml, str):
        raise TypeError("JUnit evidence must be a string")
    raw = xml.encode("utf-8")
    if _sha(raw) != result.get("junit_sha256"):
        raise ValueError("JUnit fingerprint mismatch")
    statuses = agent_verify.parse_junit(raw)
    counts = {status: sum(value == status for value in statuses.values())
              for status in ("passed", "failed", "error", "skipped")}
    code = result.get("exit_code")
    if type(code) is not int or code not in (0, 1):
        raise ValueError("Execution did not complete a comparable test run")
    failed = bool(counts["failed"] or counts["error"])
    if (code == 0) == failed:
        raise ValueError("Execution exit code disagrees with JUnit outcomes")
    verdict = "BLOCKED" if failed else "PARTIAL" if counts["skipped"] else "PASS"
    if result.get("tests") != counts or result.get("status") != verdict:
        raise ValueError("Execution outcome mismatch")
    return raw, verdict


def propose(root: Path, paths: list[str], session: dict, baseline_result: object,
            replacement: str) -> dict:
    """Prepare a normal Editing Engine preview after recording comparable baseline evidence."""
    baseline, current, _ = _state(root, paths, session)
    _evidence(baseline_result, baseline)
    if current != baseline:
        raise ValueError("Baseline source changed before proposal")
    preview = agent_edit.preview_edit(root, session["target"], replacement)
    if preview["proposal"]["before_sha256"] != baseline["plan"]["files"][session["target"]]:
        raise ValueError("Edit target changed before proposal")
    return preview


def _candidate(root: Path, paths: list[str], session: dict, baseline_result: object,
               edit_preview: object, edit_result: object) -> tuple[dict, dict, bytes]:
    baseline, current, before = _state(root, paths, session)
    old_xml, _ = _evidence(baseline_result, baseline)
    if not isinstance(edit_preview, dict) or set(edit_preview) != {
        "proposal", "approval_sha256", "diff",
    }:
        raise ValueError("Invalid edit preview")
    proposal = edit_preview["proposal"]
    target = session["target"]
    if not isinstance(proposal, dict) or set(proposal) != {
        "format", "root", "path", "before_sha256", "after_sha256", "mode", "replacement",
    }:
        raise ValueError("Invalid edit proposal")
    replacement = agent_edit._replacement(proposal["replacement"])
    digest = _sha(replacement.encode("utf-8"))
    if (proposal["format"] != agent_edit.FORMAT or proposal["root"] != before["root"]
            or proposal["path"] != target or proposal["before_sha256"] != before["files"][target]
            or proposal["after_sha256"] != digest or digest == before["files"][target]):
        raise ValueError("Edit proposal does not match baseline")
    approval = agent_edit._approval(proposal)
    if edit_preview["approval_sha256"] != approval:
        raise ValueError("Edit approval fingerprint mismatch")
    expected = {"format": "corvus-agent-edit-result-v1", "path": target,
                "before_sha256": proposal["before_sha256"], "after_sha256": digest,
                "approval_sha256": approval, "applied": True}
    if edit_result != expected:
        raise ValueError("Edit receipt mismatch")
    expected_files = {**before["files"], target: digest}
    if current["plan"]["files"] != expected_files:
        raise ValueError("Unexpected candidate source changes")
    return current, before, old_xml


def candidate(root: Path, paths: list[str], session: dict, baseline_result: object,
              edit_preview: object, edit_result: object) -> dict:
    """Prepare a separate candidate execution approval; never execute or apply an edit."""
    current, _, _ = _candidate(root, paths, session, baseline_result, edit_preview, edit_result)
    return current


def finish(root: Path, paths: list[str], session: dict, baseline_result: object,
           edit_preview: object, edit_result: object, candidate_result: object) -> dict:
    current, before, old_xml = _candidate(
        root, paths, session, baseline_result, edit_preview, edit_result,
    )
    new_xml, _ = _evidence(candidate_result, current)
    after = {**before, "files": current["plan"]["files"]}
    verification = agent_verify.verify(root, paths, before, after,
                                       baseline_junit=old_xml, candidate_junit=new_xml)
    return {"format": "corvus-agent-loop-result-v1", "goal": session["goal"],
            "target": session["target"], "status": verification["status"],
            "verification": verification,
            "next": "review_and_record" if verification["status"] == "PASS" else "review_and_retry",
            "notes": "Scoped operator-supplied artifacts, not authenticated execution or quality proof. "
                     "No automatic edits, runs, retries or memory writes."}


def _load(path: Path, limit: int = MAX_RESULT_BYTES) -> object:
    return json.loads(agent_runtime._read_bounded(path, limit))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    begin = commands.add_parser("start")
    begin.add_argument("--target", required=True)
    begin.add_argument("--goal", required=True)
    begin.add_argument("--test", action="append", required=True)
    begin.add_argument("--image", required=True)
    begin.add_argument("--timeout", type=int, default=30)
    proposal = commands.add_parser("propose")
    proposal.add_argument("--replacement", type=Path, required=True)
    after = commands.add_parser("candidate")
    final = commands.add_parser("finish")
    final.add_argument("--candidate-result", type=Path, required=True)
    for command in commands.choices.values():
        command.add_argument("--repo", type=Path, required=True)
        command.add_argument("--file", action="append", required=True)
    for command in (proposal, after, final):
        command.add_argument("--session", type=Path, required=True)
        command.add_argument("--baseline-result", type=Path, required=True)
    for command in (after, final):
        command.add_argument("--edit-preview", type=Path, required=True)
        command.add_argument("--edit-result", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "start":
        result = start(args.repo, args.file, args.target, args.goal, args.test,
                       args.image, timeout=args.timeout)
    else:
        session = _load(args.session, agent_runtime.MAX_PLAN_BYTES)
        baseline = _load(args.baseline_result)
        if args.command == "propose":
            replacement = agent_runtime._read_bounded(
                args.replacement, agent_runtime.MAX_FILE_BYTES,
            ).decode("utf-8")
            result = propose(args.repo, args.file, session, baseline, replacement)
        else:
            preview = _load(args.edit_preview, agent_edit.MAX_PREVIEW_BYTES)
            receipt = _load(args.edit_result, agent_runtime.MAX_PLAN_BYTES)
            if args.command == "candidate":
                result = candidate(args.repo, args.file, session, baseline, preview, receipt)
            else:
                result = finish(args.repo, args.file, session, baseline, preview, receipt,
                                _load(args.candidate_result))
    print(json.dumps(result, indent=2, ensure_ascii=True))
    if args.command == "finish" and result["status"] != "PASS":
        raise SystemExit(2 if result["status"] == "PARTIAL" else 1)


if __name__ == "__main__":
    main()
