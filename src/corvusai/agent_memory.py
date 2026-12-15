"""Explicit, bounded local project memory for CorvusAgent."""

from __future__ import annotations

import argparse
import json
import os
import re
import stat
import tempfile
from pathlib import Path

from corvusai.agent_runtime import _read_bounded
from corvusai.training.prepare import _SECRET_PATTERNS

FORMAT = "corvus-agent-memory-v1"
KINDS = ("task", "decision", "lesson", "observation", "verification")
STATES = ("planned", "active", "blocked", "done")
MAX_RECORDS = 500
MAX_BYTES = 2 * 1024 * 1024
MAX_RESULTS = 50
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}")
_FIELDS = {"id", "kind", "summary", "evidence", "task_id", "state", "revision"}


def _identifier(value: object) -> str:
    if not isinstance(value, str) or _ID.fullmatch(value) is None:
        raise ValueError("Invalid memory identifier")
    return value


def _text(value: object, limit: int, *, required: bool = True) -> str:
    if (not isinstance(value, str) or len(value) > limit or "\x00" in value
            or (required and not value.strip())):
        raise ValueError("Invalid memory text")
    try:
        data = value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("Memory text must be UTF-8") from exc
    if any(pattern.search(data) for pattern in _SECRET_PATTERNS):
        raise ValueError("Potential secret in memory text")
    return value


def _root(repo: Path) -> str:
    root = repo.resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Project root must be a directory")
    return str(root)


def _path(store: Path) -> Path:
    if store.is_symlink():
        raise ValueError("Symbolic link memory store rejected")
    parent = store.parent.resolve(strict=True)
    return parent / store.name


def _read(store: Path) -> bytes:
    if store.is_symlink():
        raise ValueError("Symbolic link memory store rejected")
    info = store.stat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError("Memory store must be a regular non-linked file")
    return _read_bounded(store, MAX_BYTES)


def _validate_record(row: object, revision: int) -> None:
    if not isinstance(row, dict) or set(row) != _FIELDS:
        raise ValueError("Invalid memory record fields")
    _identifier(row["id"])
    if row["kind"] not in KINDS:
        raise ValueError("Unknown memory kind")
    _text(row["summary"], 2000)
    _text(row["evidence"], 500, required=False)
    if type(row["revision"]) is not int or not 1 <= row["revision"] <= revision:
        raise ValueError("Invalid record revision")
    if row["kind"] == "task":
        if row["state"] not in STATES or row["task_id"] is not None:
            raise ValueError("Task requires a valid state and no parent task")
    else:
        if row["state"] is not None:
            raise ValueError("Only tasks have a state")
        if row["task_id"] is not None:
            _identifier(row["task_id"])


def _validate(payload: object, project: str) -> dict:
    if not isinstance(payload, dict) or set(payload) != {"format", "project", "revision", "records"}:
        raise ValueError("Invalid memory store fields")
    if payload["format"] != FORMAT or payload["project"] != project:
        raise ValueError("Memory format or project mismatch")
    revision = payload["revision"]
    records = payload["records"]
    if type(revision) is not int or revision < 0:
        raise ValueError("Invalid memory revision")
    if not isinstance(records, list) or len(records) > MAX_RECORDS:
        raise ValueError("Memory record limit exceeded")
    ids = set()
    revisions = set()
    tasks = set()
    for row in records:
        _validate_record(row, revision)
        if row["id"] in ids or row["revision"] in revisions:
            raise ValueError("Duplicate memory identifier or revision")
        ids.add(row["id"])
        revisions.add(row["revision"])
        if row["kind"] == "task":
            tasks.add(row["id"])
    if any(row["task_id"] is not None and row["task_id"] not in tasks for row in records):
        raise ValueError("Unknown parent task")
    return payload


def _encode(payload: dict) -> bytes:
    data = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    if len(data) > MAX_BYTES:
        raise ValueError("Memory store exceeds size limit")
    return data


def init_memory(store: Path, repo: Path) -> dict:
    """Create a new store only; never overwrite an existing file."""
    payload = {"format": FORMAT, "project": _root(repo), "revision": 0, "records": []}
    target = _path(store)
    descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(_encode(payload))
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        target.unlink(missing_ok=True)
        raise
    return payload


def load_memory(store: Path, repo: Path) -> dict:
    return _validate(json.loads(_read(_path(store))), _root(repo))


def _commit(store: Path, old: bytes, payload: dict) -> None:
    data = _encode(payload)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=store.parent, prefix=".corvus-memory-",
                                         suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if _read(store) != old:
            raise ValueError("Memory changed during update")
        os.replace(temporary, store)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def put_memory(store: Path, repo: Path, identifier: str, kind: str, summary: str, *,
               evidence: str = "", task_id: str | None = None,
               state: str | None = None) -> dict:
    """Insert or explicitly replace a reviewed note; preserve its kind."""
    target = _path(store)
    old = _read(target)
    project = _root(repo)
    payload = _validate(json.loads(old), project)
    revision = payload["revision"] + 1
    row = {"id": identifier, "kind": kind, "summary": summary, "evidence": evidence,
           "task_id": task_id, "state": state, "revision": revision}
    _validate_record(row, revision)
    previous = next((item for item in payload["records"] if item["id"] == identifier), None)
    if previous is not None and previous["kind"] != kind:
        raise ValueError("Cannot change an existing memory kind")
    payload["records"] = [item for item in payload["records"] if item["id"] != identifier]
    payload["records"].append(row)
    payload["revision"] = revision
    _validate(payload, project)
    _commit(target, old, payload)
    return row


def forget_memory(store: Path, repo: Path, identifier: str) -> dict:
    """Remove an explicit note, refusing to orphan linked task notes."""
    identifier = _identifier(identifier)
    target = _path(store)
    old = _read(target)
    project = _root(repo)
    payload = _validate(json.loads(old), project)
    remaining = [row for row in payload["records"] if row["id"] != identifier]
    if len(remaining) == len(payload["records"]):
        raise ValueError("Unknown memory identifier")
    if any(row["task_id"] == identifier for row in remaining):
        raise ValueError("Task still has linked notes")
    payload["records"] = remaining
    payload["revision"] += 1
    _commit(target, old, payload)
    return {"forgotten": identifier, "revision": payload["revision"]}


def _limit(limit: int) -> None:
    if type(limit) is not int or not 1 <= limit <= MAX_RESULTS:
        raise ValueError(f"Result limit must be between 1 and {MAX_RESULTS}")


def search_memory(store: Path, repo: Path, query: str = "", *,
                  kind: str | None = None, limit: int = 20) -> dict:
    """Case-insensitive literal search; most recently updated records first."""
    _limit(limit)
    query = _text(query, 200, required=False).casefold()
    if kind is not None and kind not in KINDS:
        raise ValueError("Unknown memory kind")
    payload = load_memory(store, repo)
    rows = [row for row in payload["records"]
            if (kind is None or row["kind"] == kind)
            and any(query in str(row[key] or "").casefold()
                    for key in ("id", "summary", "evidence", "task_id", "state"))]
    rows.sort(key=lambda row: row["revision"], reverse=True)
    return {"revision": payload["revision"], "total": len(rows),
            "records": rows[:limit], "truncated": len(rows) > limit}


def resume_task(store: Path, repo: Path, identifier: str, *, limit: int = 20) -> dict:
    """Retrieve task state and linked notes; never interpret notes as permissions."""
    _limit(limit)
    identifier = _identifier(identifier)
    payload = load_memory(store, repo)
    task = next((row for row in payload["records"]
                 if row["id"] == identifier and row["kind"] == "task"), None)
    if task is None:
        raise ValueError("Unknown task")
    notes = sorted((row for row in payload["records"] if row["task_id"] == identifier),
                   key=lambda row: row["revision"], reverse=True)
    return {"task": task, "notes": notes[:limit], "total_notes": len(notes),
            "truncated": len(notes) > limit, "revision": payload["revision"],
            "notes_are_operator_assertions": True}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init")
    put = commands.add_parser("put")
    put.add_argument("--id", required=True)
    put.add_argument("--kind", choices=KINDS, required=True)
    put.add_argument("--summary", required=True)
    put.add_argument("--evidence", default="")
    put.add_argument("--task-id")
    put.add_argument("--state", choices=STATES)
    forget = commands.add_parser("forget")
    forget.add_argument("--id", required=True)
    search = commands.add_parser("search")
    search.add_argument("--query", default="")
    search.add_argument("--kind", choices=KINDS)
    resume = commands.add_parser("resume")
    resume.add_argument("--id", required=True)
    for command in (search, resume):
        command.add_argument("--limit", type=int, default=20)
    for command in commands.choices.values():
        command.add_argument("--store", type=Path, required=True)
        command.add_argument("--repo", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "init":
        result = init_memory(args.store, args.repo)
    elif args.command == "put":
        result = put_memory(args.store, args.repo, args.id, args.kind, args.summary,
                            evidence=args.evidence, task_id=args.task_id, state=args.state)
    elif args.command == "forget":
        result = forget_memory(args.store, args.repo, args.id)
    elif args.command == "search":
        result = search_memory(args.store, args.repo, args.query, kind=args.kind, limit=args.limit)
    else:
        result = resume_task(args.store, args.repo, args.id, limit=args.limit)
    print(json.dumps(result, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
