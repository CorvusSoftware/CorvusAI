"""Execution policy, approval and optional real Docker boundary checks."""

import hashlib
import json
import os
from pathlib import Path

import pytest

from corvusai import agent_execution
from corvusai.agent_execution import execute, preview_execution
from corvusai.corvuscode import main
from corvusai.agent_runtime import run_plan

IMAGE = "sha256:" + "a" * 64
PATHS = ["main.py", "test_main.py"]
TESTS = ["test_main.py"]
PASS_XML = b'<testsuite tests="1"><testcase classname="test_main" name="test_add"/></testsuite>'


@pytest.fixture
def checkout(tmp_path: Path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "main.py").write_text("def add(x):\n    return x + 1\n", encoding="utf-8")
    (root / "test_main.py").write_text("from main import add\n\ndef test_add():\n    assert add(2) == 3\n",
                                       encoding="utf-8")
    (root / "private.py").write_text("secret = 1\n", encoding="utf-8")
    return root


def test_preview_is_read_only_and_exact(checkout):
    before = {p.name: p.read_bytes() for p in checkout.iterdir()}
    preview = preview_execution(checkout, PATHS, TESTS, IMAGE)
    assert preview == preview_execution(checkout, PATHS, TESTS, IMAGE)
    assert set(preview["plan"]["files"]) == set(PATHS)
    assert len(preview["approval_sha256"]) == 64
    assert {p.name: p.read_bytes() for p in checkout.iterdir()} == before


@pytest.mark.parametrize(("tests", "image", "timeout"), [
    (TESTS, "python:latest", 30), (["private.py"], IMAGE, 30),
    (["main.py"], IMAGE, 30), (["../test_main.py"], IMAGE, 30),
    (TESTS, IMAGE, 0), (TESTS, IMAGE, 121),
])
def test_bad_plan(checkout, tests, image, timeout):
    with pytest.raises(ValueError):
        preview_execution(checkout, PATHS, tests, image, timeout=timeout)


def test_approval_and_stale_source_fail_before_docker(checkout, monkeypatch):
    def forbidden(*_args):
        pytest.fail("Docker must not be called")

    monkeypatch.setattr(agent_execution, "_docker", forbidden)
    preview = preview_execution(checkout, PATHS, TESTS, IMAGE)
    with pytest.raises(ValueError, match="approval"):
        execute(checkout, PATHS, TESTS, IMAGE, preview, "0" * 64)
    with pytest.raises(ValueError, match="mismatch"):
        execute(checkout, PATHS, TESTS, IMAGE, preview, preview["approval_sha256"], timeout=31)
    (checkout / "main.py").write_text("x = 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="source changed"):
        execute(checkout, PATHS, TESTS, IMAGE, preview, preview["approval_sha256"])


def test_command_policy(checkout, tmp_path):
    plan = preview_execution(checkout, PATHS, TESTS, IMAGE)["plan"]
    args = agent_execution._command("example", tmp_path, plan)
    for flag in ("--pull=never", "--network=none", "--read-only", "--cap-drop=ALL",
                 "--security-opt=no-new-privileges", "--user=65534:65534",
                 "--memory=256m", "--memory-swap=256m", "--cpus=1", "--pids-limit=64",
                 "--log-driver=none", "--entrypoint=/usr/local/bin/python"):
        assert flag in args
    assert f"type=bind,src={tmp_path},dst=/work,readonly" in args
    assert args[-1] == "/work/test_main.py"
    assert "--privileged" not in args
    assert str(checkout) not in " ".join(args)


@pytest.mark.parametrize(("code", "xml", "status"), [
    (0, PASS_XML, "PASS"), (0, b"\xef\xbb\xbf" + PASS_XML, "PASS"),
    (1, PASS_XML, "BLOCKED"), (125, b"", "BLOCKED"),
    (0, PASS_XML.replace(b"/>", b"><skipped/></testcase>"), "PARTIAL"),
    (0, PASS_XML.replace(b"/>", b"><failure/></testcase>"), "BLOCKED"),
])
def test_evidence_verdict(checkout, monkeypatch, code, xml, status):
    def fake(plan, sources):
        assert set(sources) == set(PATHS)
        assert plan["image"] == IMAGE
        return code, xml

    monkeypatch.setattr(agent_execution, "_docker", fake)
    preview = preview_execution(checkout, PATHS, TESTS, IMAGE)
    result = execute(checkout, PATHS, TESTS, IMAGE, preview, preview["approval_sha256"])
    assert result["status"] == status
    if xml:
        assert result["junit_xml"].encode() == xml
        assert result["junit_sha256"] == hashlib.sha256(xml).hexdigest()
    else:
        assert result["junit_xml"] is None


def test_timeout_cleanup_and_staging(checkout, monkeypatch):
    calls = []

    def fake(args, _timeout, _config, **_kwargs):
        calls.append(args[0])
        if args[0] == "image":
            return 0, b"null\n", b""
        if args[0] == "run":
            mount = args[args.index("--mount") + 1]
            source = Path(mount.split(",")[1].removeprefix("src="))
            assert sorted(p.name for p in source.iterdir()) == sorted(PATHS)
            assert source != checkout
            raise TimeoutError("test timeout")
        return 0, b"", b""

    monkeypatch.setattr(agent_execution, "_bounded", fake)
    monkeypatch.setattr(agent_execution.sys, "platform", "linux")
    preview = preview_execution(checkout, PATHS, TESTS, IMAGE)
    with pytest.raises(TimeoutError):
        execute(checkout, PATHS, TESTS, IMAGE, preview, preview["approval_sha256"])
    assert calls == ["image", "run", "rm"]


def test_no_host_fallback(checkout, monkeypatch):
    monkeypatch.setattr(agent_execution.sys, "platform", "linux")
    monkeypatch.setattr(agent_execution.shutil, "which", lambda _name: None)
    preview = preview_execution(checkout, PATHS, TESTS, IMAGE)
    with pytest.raises(RuntimeError, match="no host execution fallback"):
        execute(checkout, PATHS, TESTS, IMAGE, preview, preview["approval_sha256"])


def test_cli_preview_and_read_only_agent(checkout, capsys):
    main(["execute", "preview", "--repo", str(checkout), "--file", "main.py",
          "--file", "test_main.py", "--test", "test_main.py", "--image", IMAGE])
    assert json.loads(capsys.readouterr().out)["plan"]["tests"] == TESTS
    plan = {"goal": "test", "actions": [{"tool": "execute", "args": {}}]}
    with pytest.raises(ValueError, match="forbidden"):
        run_plan(checkout, PATHS, plan)


@pytest.mark.skipif(not os.environ.get("CORVUS_TEST_DOCKER_IMAGE"),
                    reason="Real Docker test requires an explicit reviewed local image")
def test_real_docker_isolation(checkout, monkeypatch):
    image = os.environ["CORVUS_TEST_DOCKER_IMAGE"]
    monkeypatch.setenv("CORVUS_HOST_MARKER", "not forwarded")
    (checkout / "test_main.py").write_text(
        "import os\nfrom pathlib import Path\nfrom main import add\n\n"
        "def test_boundary():\n"
        "    assert add(2) == 3\n"
        "    assert os.getuid() == 65534\n"
        "    assert 'CORVUS_HOST_MARKER' not in os.environ\n"
        "    assert not Path('/work/private.py').exists()\n"
        "    assert not Path('/var/run/docker.sock').exists()\n"
        "    assert set(os.listdir('/sys/class/net')) == {'lo'}\n"
        "    try:\n"
        "        Path('/work/main.py').write_text('changed')\n"
        "    except OSError:\n"
        "        pass\n"
        "    else:\n"
        "        raise AssertionError('source is writable')\n"
        "    Path('/tmp/probe').write_text('ok')\n", encoding="utf-8",
    )
    before = (checkout / "main.py").read_bytes()
    preview = preview_execution(checkout, PATHS, TESTS, image, timeout=60)
    result = execute(checkout, PATHS, TESTS, image, preview, preview["approval_sha256"], timeout=60)
    assert result["status"] == "PASS", result
    assert result["tests"]["passed"] == 1
    assert (checkout / "main.py").read_bytes() == before


def test_approval_binds_command_template(checkout, monkeypatch):
    preview = preview_execution(checkout, PATHS, TESTS, IMAGE)
    command = agent_execution._command

    def changed(*args):
        return [*command(*args), "unexpected"]

    monkeypatch.setattr(agent_execution, "_command", changed)
    with pytest.raises(ValueError, match="mismatch"):
        execute(checkout, PATHS, TESTS, IMAGE, preview, preview["approval_sha256"])
