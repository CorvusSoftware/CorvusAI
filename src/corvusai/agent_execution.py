"""Operator-approved, bounded Docker test execution for reviewed Python files."""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import re
import selectors
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path, PurePosixPath

from corvusai.agent_runtime import MAX_PLAN_BYTES, _read_bounded, approved_files, capture
from corvusai.agent_verify import MAX_JUNIT_BYTES, parse_junit

FORMAT = "corvus-agent-execution-v1"
_IMAGE = re.compile(r"sha256:[0-9a-f]{64}")
STDERR_LIMIT = 64 * 1024
POLICY = {
    "backend": "local-linux-docker", "memory_mib": 256, "cpus": 1,
    "pids": 64, "tmp_mib": 16, "network": "none", "user": "65534:65534",
    "source": "read-only-copy", "rootfs": "read-only",
}
# This fixed wrapper runs reviewed tests only. Test output is not forwarded as
# commands or advice. Only the bounded JUnit document is returned on stdout.
_WRAPPER = """
import os
import sys

out = os.dup(1)
with open(os.devnull, "wb") as sink:
    os.dup2(sink.fileno(), 1)
    os.dup2(sink.fileno(), 2)
os.environ.pop("PYTEST_ADDOPTS", None)
os.environ.pop("PYTEST_PLUGINS", None)
os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
sys.path[:0] = ["/work", "/work/src"]
import pytest
code = pytest.main(["-q", "-c", "/dev/null", "--rootdir=/work", "--noconftest",
                    "-p", "no:cacheprovider", "--junitxml=/tmp/report.xml", *sys.argv[1:]])
with open("/tmp/report.xml", "rb") as stream:
    data = stream.read(2097153)
with os.fdopen(out, "wb") as stream:
    stream.write(data)
sys.exit(int(code))
"""


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _approval(plan: dict) -> str:
    return _digest(json.dumps(plan, sort_keys=True, separators=(",", ":")).encode("ascii"))


def _plan(root: Path, sources: dict[str, str], tests: list[str], image: str, timeout: int) -> dict:
    if not isinstance(image, str) or _IMAGE.fullmatch(image) is None:
        raise ValueError("An exact local Docker image ID (sha256:...) is required")
    if type(timeout) is not int or not 1 <= timeout <= 120:
        raise ValueError("Timeout must be between 1 and 120 seconds")
    names = approved_files(list(sources))
    if any(PurePosixPath(name).suffix != ".py" for name in names):
        raise ValueError("Execution currently accepts only Python source files")
    tests = list(approved_files(tests))
    if any(name not in sources or not PurePosixPath(name).name.startswith("test_")
           or PurePosixPath(name).suffix != ".py" for name in tests):
        raise ValueError("Every test must be an explicitly approved test_*.py file")
    plan = {
        "format": FORMAT, "root": str(root), "image": image, "timeout_seconds": timeout,
        "files": {name: _digest(source.encode("utf-8")) for name, source in sources.items()},
        "tests": tests, "policy": dict(POLICY),
    }
    template = _command("CONTAINER", Path("/STAGED_SOURCE"), plan)
    plan["runner_sha256"] = _digest(json.dumps(template, separators=(",", ":")).encode("ascii"))
    return plan


def preview_execution(root: Path, paths: list[str], tests: list[str], image: str, *,
                      timeout: int = 30) -> dict:
    root = root.resolve(strict=True)
    plan = _plan(root, capture(root, paths), tests, image, timeout)
    return {"plan": plan, "approval_sha256": _approval(plan)}


def _command(name: str, source: Path, plan: dict) -> list[str]:
    return [
        "run", "--name", name, "--pull=never", "--network=none", "--read-only",
        "--cap-drop=ALL", "--security-opt=no-new-privileges", "--user=65534:65534",
        "--memory=256m", "--memory-swap=256m", "--cpus=1", "--pids-limit=64",
        "--ipc=none", "--ulimit=nofile=256:256", "--log-driver=none", "--no-healthcheck",
        "--tmpfs=/tmp:rw,noexec,nosuid,nodev,size=16m,mode=1777",
        "--mount", f"type=bind,src={source},dst=/work,readonly",
        "--workdir=/work", "--entrypoint=/usr/local/bin/python",
        plan["image"], "-I", "-B", "-c", _WRAPPER,
        *(f"/work/{path}" for path in plan["tests"]),
    ]


def _bounded(args: list[str], timeout: int, config: Path, *,
             stdout_limit: int = MAX_JUNIT_BYTES) -> tuple[int, bytes, bytes]:
    """Bound wall time and both pipes; no shell, inherited secrets or remote Docker context."""
    executable = shutil.which("docker")
    if executable is None:
        raise RuntimeError("Docker CLI unavailable; no host execution fallback")
    argv = [executable, "--host=unix:///var/run/docker.sock", "--config", str(config), *args]
    deadline = time.monotonic() + timeout
    with subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, env={"PATH": os.defpath}) as process:
        outputs = [bytearray(), bytearray()]
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ, 0)
                selector.register(process.stderr, selectors.EVENT_READ, 1)
                while selector.get_map():
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("Docker operation timed out")
                    events = selector.select(remaining)
                    if not events:
                        raise TimeoutError("Docker operation timed out")
                    for key, _ in events:
                        data = os.read(key.fd, 65536)
                        if not data:
                            selector.unregister(key.fileobj)
                            continue
                        index = key.data
                        outputs[index].extend(data)
                        limit = stdout_limit if index == 0 else STDERR_LIMIT
                        if len(outputs[index]) > limit:
                            raise ValueError("Docker output limit exceeded")
            code = process.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired as exc:
            process.kill()
            raise TimeoutError("Docker operation timed out") from exc
        except BaseException:
            process.kill()
            raise
    return code, bytes(outputs[0]), bytes(outputs[1])


def _docker(plan: dict, sources: dict[str, str]) -> tuple[int, bytes]:
    if sys.platform != "linux":
        raise RuntimeError("Execution requires a local Linux Docker daemon")
    with tempfile.TemporaryDirectory(prefix="corvus-exec-", dir="/tmp") as directory:
        workspace = Path(directory)
        config = workspace / "config"
        config.mkdir()
        source = workspace / "source"
        source.mkdir(mode=0o755)
        for name, content in sources.items():
            path = source.joinpath(*PurePosixPath(name).parts)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content.encode("utf-8"))
            path.chmod(0o644)
        source.chmod(0o755)
        for folder in source.rglob("*"):
            if folder.is_dir():
                folder.chmod(0o755)
        # Reject image-declared writable volumes; never pull missing images.
        code, raw, _ = _bounded(
            ["image", "inspect", "--format", "{{json .Config.Volumes}}", plan["image"]],
            10, config, stdout_limit=4096,
        )
        if code != 0 or json.loads(raw) not in (None, {}):
            raise RuntimeError("Local image unavailable or declares volumes")
        name = f"corvus-exec-{uuid.uuid4().hex}"
        try:
            code, raw, _ = _bounded(_command(name, source, plan), plan["timeout_seconds"], config)
        finally:
            # Killing the client is not enough to stop its container.
            try:
                cleanup, _, error = _bounded(
                    ["rm", "-f", "-v", name], 10, config, stdout_limit=4096,
                )
            except (OSError, RuntimeError, ValueError) as exc:
                raise RuntimeError(f"Container cleanup failed; inspect {name}") from exc
            if cleanup != 0 and b"No such container" not in error:
                raise RuntimeError(f"Container cleanup failed; inspect {name}")
        return code, raw


def execute(root: Path, paths: list[str], tests: list[str], image: str, artifact: object,
            approval: str, *, timeout: int = 30) -> dict:
    """Run only the exact separately reviewed snapshot; never expose this as a model tool."""
    root = root.resolve(strict=True)
    sources = capture(root, paths)
    plan = _plan(root, sources, tests, image, timeout)
    expected = {"plan": plan, "approval_sha256": _approval(plan)}
    if artifact != expected:
        raise ValueError("Execution preview mismatch or source changed")
    if (not isinstance(approval, str) or not re.fullmatch(r"[0-9a-f]{64}", approval)
            or not hmac.compare_digest(approval, expected["approval_sha256"])):
        raise ValueError("Explicit approval of this exact execution is required")
    code, raw = _docker(plan, sources)
    result = {"format": "corvus-agent-execution-result-v1", "plan": plan,
              "approval_sha256": approval, "exit_code": code, "status": "BLOCKED",
              "junit_xml": None, "junit_sha256": None, "tests": None}
    if not raw:
        return result
    statuses = parse_junit(raw)
    counts = {status: sum(value == status for value in statuses.values())
              for status in ("passed", "failed", "error", "skipped")}
    result.update({"junit_xml": raw.decode("utf-8"), "junit_sha256": _digest(raw),
                   "tests": counts})
    if code == 0 and not counts["failed"] and not counts["error"]:
        result["status"] = "PARTIAL" if counts["skipped"] else "PASS"
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("preview")
    run = commands.add_parser("run")
    run.add_argument("--preview", type=Path, required=True)
    run.add_argument("--approve", required=True)
    for command in commands.choices.values():
        command.add_argument("--repo", type=Path, required=True)
        command.add_argument("--file", action="append", required=True)
        command.add_argument("--test", action="append", required=True)
        command.add_argument("--image", required=True)
        command.add_argument("--timeout", type=int, default=30)
    args = parser.parse_args(argv)
    if args.command == "preview":
        result = preview_execution(args.repo, args.file, args.test, args.image, timeout=args.timeout)
    else:
        artifact = json.loads(_read_bounded(args.preview, MAX_PLAN_BYTES))
        result = execute(args.repo, args.file, args.test, args.image, artifact,
                         args.approve, timeout=args.timeout)
    print(json.dumps(result, indent=2, ensure_ascii=True))
    if args.command == "run" and result["status"] != "PASS":
        raise SystemExit(2 if result["status"] == "PARTIAL" else 1)


if __name__ == "__main__":
    main()
