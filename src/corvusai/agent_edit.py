"""Preview and explicitly approve a single-file CorvusAgent source edit."""

from __future__ import annotations

import argparse
import ast
import difflib
import hashlib
import hmac
import json
import os
import stat
import tempfile
from pathlib import Path, PurePosixPath

from corvusai.agent_runtime import MAX_FILE_BYTES, _read_bounded, approved_files, capture

FORMAT = "corvus-agent-edit-v1"
MAX_PREVIEW_BYTES = 256 * 1024


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _approval(proposal: dict) -> str:
    data = json.dumps(proposal, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return _sha(data.encode("ascii"))


def _target(root: Path, name: str) -> tuple[Path, Path, str, int]:
    name = approved_files([name])[0]
    if PurePosixPath(name).suffix != ".py":
        raise ValueError("Editing currently requires an existing Python file")
    root = root.resolve(strict=True)
    source = capture(root, [name])[name]
    path = root.joinpath(*PurePosixPath(name).parts)
    mode = stat.S_IMODE(path.stat().st_mode)
    if mode & 0o7000 or not mode & stat.S_IWUSR:
        raise ValueError("Special-mode or read-only file cannot be edited")
    return root, path, source, mode


def _replacement(source: object) -> str:
    if not isinstance(source, str):
        raise TypeError("Replacement must be a string")
    if not source.strip() or "\x00" in source:
        raise ValueError("Replacement must be nonempty UTF-8 Python source")
    try:
        data = source.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("Replacement must be UTF-8") from exc
    if len(data) > MAX_FILE_BYTES:
        raise ValueError("Replacement exceeds size limit")
    try:
        ast.parse(data)
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise ValueError("Replacement failed Python syntax parsing") from exc
    return source


def _preview(root: Path, name: str, original: str, mode: int, replacement: str) -> dict:
    replacement = _replacement(replacement)
    if replacement == original:
        raise ValueError("Replacement contains no changes")
    proposal = {
        "format": FORMAT, "root": str(root), "path": name,
        "before_sha256": _sha(original.encode("utf-8")),
        "after_sha256": _sha(replacement.encode("utf-8")),
        "mode": mode, "replacement": replacement,
    }
    # Keep line endings intact. Explicitly mark missing final newlines in the preview.
    lines = difflib.unified_diff(
        original.splitlines(keepends=True), replacement.splitlines(keepends=True),
        fromfile=f"a/{name}", tofile=f"b/{name}",
    )
    diff = "".join(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n"
                   for line in lines)
    return {"proposal": proposal, "approval_sha256": _approval(proposal), "diff": diff}


def preview_edit(root: Path, name: str, replacement: str) -> dict:
    """Prepare a replacement and approval digest without changing the checkout."""
    root, _, original, mode = _target(root, name)
    return _preview(root, name, original, mode, replacement)


def apply_edit(root: Path, name: str, preview: object, approval: str) -> dict:
    """Apply exactly one reviewed replacement; never run the replacement source."""
    if not isinstance(preview, dict):
        raise TypeError("Preview must be an object")
    if set(preview) != {"proposal", "approval_sha256", "diff"}:
        raise ValueError("Invalid preview fields")
    proposal = preview["proposal"]
    if not isinstance(proposal, dict) or set(proposal) != {
        "format", "root", "path", "before_sha256", "after_sha256", "mode", "replacement",
    }:
        raise ValueError("Invalid edit proposal")
    if not isinstance(approval, str) or len(approval) != 64:
        raise ValueError("Explicit approval SHA-256 required")
    root, path, original, mode = _target(root, name)
    if proposal["format"] != FORMAT or proposal["root"] != str(root) or proposal["path"] != name:
        raise ValueError("Proposal target does not match approved checkout and file")
    if (proposal["before_sha256"] != _sha(original.encode("utf-8"))
            or proposal["mode"] != mode):
        raise ValueError("Original file changed since preview")
    expected = _preview(root, name, original, mode, proposal["replacement"])
    if preview != expected:
        raise ValueError("Preview integrity mismatch")
    if not hmac.compare_digest(approval.encode("utf-8"),
                               expected["approval_sha256"].encode("ascii")):
        raise ValueError("Approval does not match this exact proposal")

    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".corvus-edit-",
                                         suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(proposal["replacement"].encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
        temporary.chmod(mode)
        # Revalidate immediately before replace. This is not a filesystem lock.
        _, current_path, current, current_mode = _target(root, name)
        if current_path != path or current != original or current_mode != mode:
            raise ValueError("Original file changed during apply")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return {"format": "corvus-agent-edit-result-v1", "path": name,
            "before_sha256": proposal["before_sha256"],
            "after_sha256": proposal["after_sha256"],
            "approval_sha256": approval, "applied": True}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    preview = commands.add_parser("preview")
    preview.add_argument("--replacement", type=Path, required=True,
                         help="Operator-supplied UTF-8 replacement file")
    apply = commands.add_parser("apply")
    apply.add_argument("--preview", type=Path, required=True)
    apply.add_argument("--approve", required=True, help="Reviewed proposal SHA-256")
    for command in commands.choices.values():
        command.add_argument("--repo", type=Path, required=True)
        command.add_argument("--file", required=True, help="Explicitly approved relative Python file")
    args = parser.parse_args(argv)
    if args.command == "preview":
        source = _read_bounded(args.replacement, MAX_FILE_BYTES).decode("utf-8")
        result = preview_edit(args.repo, args.file, source)
    else:
        artifact = json.loads(_read_bounded(args.preview, MAX_PREVIEW_BYTES))
        result = apply_edit(args.repo, args.file, artifact, args.approve)
    print(json.dumps(result, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
