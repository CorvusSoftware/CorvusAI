"""Bounded read-only CorvusAgent plan execution over explicitly approved files."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import stat
from pathlib import Path, PurePosixPath

MAX_FILES = 12
MAX_FILE_BYTES = 16_384
MAX_PLAN_BYTES = 32_768
MAX_ACTIONS = 32
MAX_MATCHES = 20
SUFFIXES = frozenset({".py", ".md", ".txt", ".toml", ".json", ".yaml", ".yml"})
TOOL_ARGS = {
    "list_files": frozenset(),
    "search": frozenset({"query"}),
    "read_file": frozenset({"path"}),
    "check_syntax": frozenset({"path"}),
}


def _text(value: object, limit: int, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > limit or "\x00" in value:
        raise ValueError(f"Invalid {label}")
    return value


def _relative(value: object) -> str:
    name = _text(value, 240, "file path")
    path = PurePosixPath(name)
    if (path.is_absolute() or path.as_posix() != name or "\\" in name or ":" in name
            or any(part.startswith(".") or part.casefold() in
                   {"venv", "node_modules", "checkpoints", "__pycache__"} for part in path.parts)
            or path.suffix.casefold() not in SUFFIXES):
        raise ValueError(f"Unsafe or unsupported file path: {name}")
    return name


def approved_files(paths: list[str]) -> tuple[str, ...]:
    if not 1 <= len(paths) <= MAX_FILES:
        raise ValueError(f"Select between 1 and {MAX_FILES} approved files")
    names = tuple(_relative(path) for path in paths)
    if len(set(names)) != len(names):
        raise ValueError("Duplicate approved files")
    return names


def _read_bounded(path: Path, limit: int) -> bytes:
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError("File exceeds size limit")
    return data


def capture(root: Path, paths: list[str]) -> dict[str, str]:
    """Take a bounded snapshot of approved files; the operator must trust the filesystem."""
    names = approved_files(paths)
    root = root.resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Repository root must be a directory")
    snapshot = {}
    for name in names:
        current = root
        for part in PurePosixPath(name).parts:
            current = current / part
            if current.is_symlink():
                raise ValueError(f"Symbolic link rejected: {name}")
        if current.resolve(strict=True) != current:
            raise ValueError(f"Redirected file rejected: {name}")
        info = current.stat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError(f"Expected a regular non-linked file: {name}")
        if info.st_size > MAX_FILE_BYTES:
            raise ValueError(f"File exceeds size limit: {name}")
        data = _read_bounded(current, MAX_FILE_BYTES)
        if b"\x00" in data:
            raise ValueError(f"Binary file rejected: {name}")
        try:
            snapshot[name] = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Expected UTF-8 file: {name}") from exc
    return snapshot


def validate_plan(plan: object, paths: list[str]) -> dict:
    """Validate every action before any tool executes; no model-controlled permissions."""
    allowed = set(approved_files(paths))
    if not isinstance(plan, dict):
        raise TypeError("Plan must be an object")
    if set(plan) != {"goal", "actions"}:
        raise ValueError("Plan requires only goal and actions")
    goal = _text(plan["goal"], 1000, "goal")
    actions = plan["actions"]
    if not isinstance(actions, list) or not 1 <= len(actions) <= MAX_ACTIONS:
        raise ValueError(f"Plan must have between 1 and {MAX_ACTIONS} actions")
    validated = []
    for action in actions:
        if not isinstance(action, dict):
            raise TypeError("Action must be an object")
        if set(action) != {"tool", "args"}:
            raise ValueError("Action requires only tool and args")
        tool = action["tool"]
        args = action["args"]
        if not isinstance(tool, str) or tool not in TOOL_ARGS:
            raise ValueError("Unknown or forbidden tool")
        if not isinstance(args, dict) or set(args) != TOOL_ARGS[tool]:
            raise ValueError(f"Invalid arguments for {tool}")
        if "path" in args:
            name = _relative(args["path"])
            if name not in allowed:
                raise ValueError(f"File not approved: {name}")
            if tool == "check_syntax" and PurePosixPath(name).suffix != ".py":
                raise ValueError("Syntax check requires a Python file")
            args = {"path": name}
        elif "query" in args:
            args = {"query": _text(args["query"], 200, "search query")}
        else:
            args = {}
        validated.append({"tool": tool, "args": args})
    return {"goal": goal, "actions": validated}


def make_plan(goal: str, paths: list[str], query: str | None = None) -> dict:
    """Deterministic inspection plan; does not infer a code fix from the goal."""
    names = approved_files(paths)
    actions = [{"tool": "list_files", "args": {}}]
    if query is not None:
        actions.append({"tool": "search", "args": {"query": query}})
    for name in names:
        actions.append({"tool": "read_file", "args": {"path": name}})
        if PurePosixPath(name).suffix == ".py":
            actions.append({"tool": "check_syntax", "args": {"path": name}})
    return validate_plan({"goal": goal, "actions": actions}, paths)


def propose_plan(session, goal: str, paths: list[str], *, seed: int = 42,
                 max_new_tokens: int = 256) -> dict:
    """Ask local CorvusBrain for a proposal only; never execute its output."""
    from corvusai.training.instruction import answer

    names = approved_files(paths)
    goal = _text(goal, 1000, "goal")
    if not 1 <= max_new_tokens <= 512:
        raise ValueError("Proposal token budget must be between 1 and 512")
    instruction = (
        "Propose a read-only inspection plan as JSON with exactly one key, actions. "
        "Each action has tool and args. Available tools: list_files {}, search "
        '{"query":"literal"}, read_file {"path":"approved file"}, '
        'check_syntax {"path":"approved Python file"}. '
        f"Approved files: {json.dumps(names)}. Goal: {goal}. No markdown."
    )
    response = answer(session, instruction, seed=seed, max_new_tokens=max_new_tokens)
    try:
        proposed = json.loads(response)
    except (ValueError, RecursionError) as exc:
        raise ValueError("Model did not produce a valid JSON proposal") from exc
    if not isinstance(proposed, dict) or set(proposed) != {"actions"}:
        raise ValueError("Model proposal must contain only actions")
    return validate_plan({"goal": goal, "actions": proposed["actions"]}, paths)


def _search(snapshot: dict[str, str], query: str) -> dict:
    matches = []
    truncated = False
    for name, source in snapshot.items():
        for number, line in enumerate(source.splitlines(), 1):
            if query.casefold() not in line.casefold():
                continue
            if len(matches) == MAX_MATCHES:
                truncated = True
                break
            matches.append({"path": name, "line": number, "text": line[:300]})
        if truncated:
            break
    return {"matches": matches, "truncated": truncated}


def _syntax(source: str) -> dict:
    try:
        ast.parse(source)
    except (SyntaxError, ValueError, RecursionError) as exc:
        return {"valid": False, "line": getattr(exc, "lineno", None),
                "message": str(getattr(exc, "msg", "Parser rejected source"))[:300]}
    return {"valid": True}


def run_plan(root: Path, paths: list[str], plan: object) -> dict:
    """Execute only validated read-only operations and return an auditable session report."""
    validated = validate_plan(plan, paths)
    snapshot = capture(root, paths)
    fingerprints = {name: hashlib.sha256(source.encode("utf-8")).hexdigest()
                    for name, source in snapshot.items()}
    observations = []
    for number, action in enumerate(validated["actions"], 1):
        tool, args = action["tool"], action["args"]
        match tool:
            case "list_files":
                result = {"files": list(snapshot)}
            case "search":
                result = _search(snapshot, args["query"])
            case "read_file":
                result = {"content": snapshot[args["path"]]}
            case "check_syntax":
                result = _syntax(snapshot[args["path"]])
            case _:
                raise ValueError("Unknown or forbidden tool")
        observations.append({"step": number, **action, "result": result})
    return {"format": "corvus-agent-report-v1", "goal": validated["goal"],
            "permissions": "read-only", "file_sha256": fingerprints,
            "actions_completed": len(observations), "observations": observations}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan")
    plan.add_argument("--goal", required=True)
    plan.add_argument("--query")
    proposal = commands.add_parser("propose")
    proposal.add_argument("--goal", required=True)
    proposal.add_argument("--checkpoint", type=Path, required=True)
    proposal.add_argument("--tokenizer", type=Path, required=True)
    proposal.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    proposal.add_argument("--seed", type=int, default=42)
    proposal.add_argument("--max-new-tokens", type=int, default=256)
    run = commands.add_parser("run")
    run.add_argument("--repo", type=Path, required=True)
    run.add_argument("--plan", type=Path, required=True)
    for command in commands.choices.values():
        command.add_argument("--file", action="append", required=True, help="Approved relative file")
    args = parser.parse_args(argv)
    if args.command == "plan":
        result = make_plan(args.goal, args.file, args.query)
    elif args.command == "propose":
        from corvusai.inference.brain import BrainSession

        session = BrainSession(args.checkpoint, tokenizer_path=args.tokenizer, device=args.device)
        result = propose_plan(session, args.goal, args.file, seed=args.seed,
                              max_new_tokens=args.max_new_tokens)
    else:
        raw = _read_bounded(args.plan, MAX_PLAN_BYTES)
        result = run_plan(args.repo, args.file, json.loads(raw))
    print(json.dumps(result, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
