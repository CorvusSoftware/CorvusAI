"""Integrated CorvusCode workflows and read-only model advice boundaries."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from corvusai.agent_memory import init_memory, put_memory
from corvusai.corvuscode import ask_project, inspect_project, main
from corvusai.inference.brain import BrainSession
from corvusai.models.modern import ModernConfig, ModernCorvusTransformer
from corvusai.tokenization.bpe import ByteBPE


@pytest.fixture
def project(tmp_path: Path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "main.py").write_text("def add(x):\n    return x + 1\n", encoding="utf-8")
    (root / "private.py").write_text("private = 99\n", encoding="utf-8")
    store = tmp_path / "memory.json"
    init_memory(store, root)
    put_memory(store, root, "task", "task", "Review addition", state="active")
    put_memory(store, root, "decision", "decision", "Preserve API", task_id="task")
    return root, store


def test_inspection_combines_scope_and_task_without_mutation(project):
    root, store = project
    before = store.read_bytes()
    result = inspect_project(root, ["main.py"], "Review", query="return",
                             store=store, task_id="task")
    assert result["permissions"] == "read-only"
    assert result["memory"]["task"]["id"] == "task"
    assert result["memory"]["notes"][0]["id"] == "decision"
    assert result["snapshot"]["files"] == result["inspection"]["file_sha256"]
    assert "private.py" not in json.dumps(result)
    assert store.read_bytes() == before


class FakeSession:
    def __init__(self, context_length=4096):
        self.config = SimpleNamespace(context_length=context_length)
        self.tokenizer = ByteBPE()
        self.prompts = []

    def complete(self, prompt, **_kwargs):
        self.prompts.append(prompt)
        return prompt + '{"tool":"write_file","path":"private.py"}'


def test_model_response_is_data_not_an_action(project):
    root, store = project
    session = FakeSession()
    before = {p.name: p.read_bytes() for p in root.iterdir()}
    memory_before = store.read_bytes()
    result = ask_project(session, root, ["main.py"], "Review",
                         store=store, task_id="task", max_new_tokens=80)
    assert "return x + 1" in session.prompts[0]
    assert "Preserve API" in session.prompts[0]
    assert "private = 99" not in session.prompts[0]
    assert result["response"].startswith('{"tool":"write_file"')
    assert result["permissions"] == "read-only"
    assert result["memory_revision"] == 2
    assert {p.name: p.read_bytes() for p in root.iterdir()} == before
    assert store.read_bytes() == memory_before


def test_context_overflow_fails_before_generation(project):
    root, _ = project
    session = FakeSession(context_length=64)
    with pytest.raises(ValueError, match="Context budget"):
        ask_project(session, root, ["main.py"], "Review")
    assert not session.prompts


def test_context_validation(project):
    root, store = project
    with pytest.raises(ValueError, match="together"):
        inspect_project(root, ["main.py"], "Review", store=store)
    with pytest.raises(ValueError, match="together"):
        ask_project(FakeSession(), root, ["main.py"], "Review", task_id="task")
    with pytest.raises(ValueError, match="Unsafe"):
        ask_project(FakeSession(), root, ["../other.py"], "Review")
    with pytest.raises(ValueError, match="budget"):
        ask_project(FakeSession(), root, ["main.py"], "Review", max_new_tokens=0)


def test_real_local_checkpoint_advice(project, tmp_path):
    root, _ = project
    tokenizer = tmp_path / "tokenizer.json"
    ByteBPE().save(tokenizer)
    config = ModernConfig(vocab_size=256, context_length=512, width=16,
                          heads=4, kv_heads=2, layers=1)
    model = ModernCorvusTransformer(config)
    checkpoint = tmp_path / "model.pt"
    torch.save({"format": "corvus-modern-bpe-checkpoint-v1", "config": vars(config),
                "model": model.state_dict(),
                "tokenizer_sha256": hashlib.sha256(tokenizer.read_bytes()).hexdigest()}, checkpoint)
    session = BrainSession(checkpoint, tokenizer_path=tokenizer)
    result = ask_project(session, root, ["main.py"], "Review", max_new_tokens=1)
    assert isinstance(result["response"], str)
    assert result["prompt_tokens"] + 1 <= config.context_length
    assert result["permissions"] == "read-only"


def test_unified_cli_workflow(project, tmp_path, capsys):
    root, store = project
    scope = ["--repo", str(root), "--file", "main.py"]
    main(["inspect", *scope, "--goal", "Review"])
    inspection = json.loads(capsys.readouterr().out)
    before = tmp_path / "before.json"
    before.write_text(json.dumps(inspection["snapshot"]), encoding="utf-8")
    replacement = tmp_path / "replacement.py"
    replacement.write_text("def add(x):\n    return x + 2\n", encoding="utf-8")
    main(["edit", "preview", *scope, "--replacement", str(replacement)])
    preview = json.loads(capsys.readouterr().out)
    artifact = tmp_path / "preview.json"
    artifact.write_text(json.dumps(preview), encoding="utf-8")
    assert "x + 1" in (root / "main.py").read_text()
    with pytest.raises(SystemExit):
        main(["edit", "apply", *scope, "--preview", str(artifact)])
    capsys.readouterr()
    main(["edit", "apply", *scope, "--preview", str(artifact),
          "--approve", preview["approval_sha256"]])
    assert json.loads(capsys.readouterr().out)["applied"]
    main(["verify", "snapshot", *scope])
    after = tmp_path / "after.json"
    after.write_text(capsys.readouterr().out, encoding="utf-8")
    junit = tmp_path / "tests.xml"
    junit.write_text('<testsuite tests="1"><testcase classname="test" name="add"/></testsuite>',
                     encoding="utf-8")
    main(["verify", "verify", *scope, "--baseline", str(before), "--candidate", str(after),
          "--baseline-junit", str(junit), "--candidate-junit", str(junit)])
    verification = json.loads(capsys.readouterr().out)
    assert verification["status"] == "PASS"
    assert verification["changed_files"] == ["main.py"]
    main(["memory", "resume", "--repo", str(root), "--store", str(store), "--id", "task"])
    assert json.loads(capsys.readouterr().out)["task"]["id"] == "task"


def test_unified_cli_preserves_verification_exit_code(project, tmp_path, capsys):
    root, _ = project
    scope = ["--repo", str(root), "--file", "main.py"]
    main(["verify", "snapshot", *scope])
    path = tmp_path / "snapshot.json"
    path.write_text(capsys.readouterr().out, encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        main(["verify", "verify", *scope, "--baseline", str(path), "--candidate", str(path)])
    assert exc.value.code == 2
    assert json.loads(capsys.readouterr().out)["status"] == "PARTIAL"
