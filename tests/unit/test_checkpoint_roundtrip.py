"""Exercise the actual Safetensors checkpoint format and its integrity boundaries."""

import json
import random
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file, save_file

from corvusai.checkpoints import checkpoint_writer
from corvusai.checkpoints.checkpoint_loader import load_checkpoint
from corvusai.checkpoints.checkpoint_metadata import file_info
from corvusai.checkpoints.checkpoint_writer import save_checkpoint
from corvusai.core.errors import CheckpointError
from corvusai.models.configuration import ModelConfig
from corvusai.models.transformer.causal_transformer import CausalTransformer
from corvusai.training.configuration import TrainingConfig
from corvusai.training.optimizer import create_optimizer
from corvusai.training.scheduler import learning_rate_at
from corvusai.training.training_state import TrainingState

FINGERPRINTS = {"train": "a" * 64, "validation": "b" * 64, "tokenizer": "c" * 64}


@pytest.fixture(autouse=True)
def preserve_rng() -> Iterator[None]:
    python_rng = random.getstate()
    cpu_rng = torch.get_rng_state()
    try:
        yield
    finally:
        random.setstate(python_rng)
        torch.set_rng_state(cpu_rng)


def _model_and_optimizer(
    tied: bool = True,
) -> tuple[CausalTransformer, torch.optim.AdamW, TrainingConfig]:
    model = CausalTransformer(
        ModelConfig(
            vocab_size=260,
            num_layers=1,
            hidden_size=8,
            num_attention_heads=2,
            num_key_value_heads=1,
            intermediate_size=16,
            max_sequence_length=4,
            attention_dropout=0.1,
            tie_word_embeddings=tied,
        )
    )
    config = TrainingConfig(
        sequence_length=4, max_steps=3, warmup_steps=1, gradient_accumulation_steps=1
    )
    return model, create_optimizer(model, config), config


def _update(
    model: CausalTransformer, optimizer: torch.optim.AdamW, config: TrainingConfig, step: int
) -> None:
    for group in optimizer.param_groups:
        group["lr"] = learning_rate_at(config, step)
    model(torch.tensor([[1, 2, 3, 4]])).square().mean().backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)


def _write(
    path: Path, *, tied: bool = True, step: int = 1
) -> tuple[CausalTransformer, torch.optim.AdamW, TrainingConfig, TrainingState]:
    model, optimizer, config = _model_and_optimizer(tied)
    if step:
        _update(model, optimizer, config, step)
    state = TrainingState(step=step, offset=step, tokens_seen=4 * step, micro_batches=step)
    save_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
        config=config,
        state=state,
        fingerprints=FINGERPRINTS,
    )
    return model, optimizer, config, state


def _update_manifest_file(path: Path, name: str) -> None:
    manifest_path = path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"][name] = file_info(path / name)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def _tamper_json(path: Path, name: str, change: Any) -> None:
    target = path / name
    value = json.loads(target.read_text(encoding="utf-8"))
    change(value)
    target.write_text(json.dumps(value), encoding="utf-8")
    if name != "manifest.json":
        _update_manifest_file(path, name)


def _assert_same(
    model: CausalTransformer,
    optimizer: torch.optim.AdamW,
    restored_model: CausalTransformer,
    restored_optimizer: torch.optim.AdamW,
) -> None:
    for (name, p), (restored_name, q) in zip(
        model.named_parameters(), restored_model.named_parameters(), strict=True
    ):
        assert name == restored_name
        assert torch.equal(p, q)
        assert set(optimizer.state.get(p, {})) == set(restored_optimizer.state.get(q, {}))
        for field in optimizer.state.get(p, {}):
            assert torch.equal(optimizer.state[p][field], restored_optimizer.state[q][field])
    for group, restored_group in zip(
        optimizer.param_groups, restored_optimizer.param_groups, strict=True
    ):
        assert group["lr"] == restored_group["lr"]


@pytest.mark.parametrize("tied,step", [(True, 1), (False, 1), (True, 0)])
def test_checkpoint_roundtrip_and_rng(tmp_path: Path, tied: bool, step: int) -> None:
    path = tmp_path / "checkpoint"
    model, optimizer, config, state = _write(path, tied=tied, step=step)
    saved_torch_rng = torch.get_rng_state()
    saved_python_rng = random.getstate()
    torch.rand(12)
    random.random()
    before = torch.get_rng_state()
    before_python = random.getstate()
    restored = load_checkpoint(path, fingerprints=FINGERPRINTS)
    assert torch.equal(torch.get_rng_state(), before)
    assert random.getstate() == before_python
    assert restored.config == config and restored.state == state
    assert restored.model.config == model.config
    assert (restored.model.lm_head.weight is restored.model.token_embedding.weight) == tied
    assert restored.fingerprints == FINGERPRINTS
    _assert_same(model, optimizer, restored.model, restored.optimizer)
    keys = load_file(path / "model.safetensors")
    assert ("lm_head.weight" in keys) == (not tied)
    restored.restore_rng()
    assert torch.equal(torch.get_rng_state(), saved_torch_rng)
    assert random.getstate() == saved_python_rng
    _update(model, optimizer, config, step + 1)
    restored.restore_rng()
    _update(restored.model, restored.optimizer, config, step + 1)
    _assert_same(model, optimizer, restored.model, restored.optimizer)


def test_checkpoint_rejects_overwrite(tmp_path: Path) -> None:
    path = tmp_path / "checkpoint"
    model, optimizer, config, state = _write(path)
    original = (path / "manifest.json").read_bytes()
    with pytest.raises(CheckpointError, match="already exists"):
        save_checkpoint(
            path,
            model=model,
            optimizer=optimizer,
            config=config,
            state=state,
            fingerprints=FINGERPRINTS,
        )
    assert (path / "manifest.json").read_bytes() == original


def test_checkpoint_failed_write_does_not_publish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "checkpoint"
    model, optimizer, config = _model_and_optimizer()

    def fail(*args: Any, **kwargs: Any) -> None:
        raise OSError("test injected write failure")

    monkeypatch.setattr(checkpoint_writer, "save_file", fail)
    with pytest.raises(CheckpointError, match="injected"):
        save_checkpoint(
            path,
            model=model,
            optimizer=optimizer,
            config=config,
            state=TrainingState(),
            fingerprints=FINGERPRINTS,
        )
    assert not list(tmp_path.iterdir())


def test_checkpoint_rejects_concurrent_lock(tmp_path: Path) -> None:
    path = tmp_path / "checkpoint"
    model, optimizer, config = _model_and_optimizer()
    lock = tmp_path / ".checkpoint.lock"
    lock.write_text("owner", encoding="utf-8")
    with pytest.raises(CheckpointError):
        save_checkpoint(
            path,
            model=model,
            optimizer=optimizer,
            config=config,
            state=TrainingState(),
            fingerprints=FINGERPRINTS,
        )
    assert lock.read_text(encoding="utf-8") == "owner"
    assert not path.exists()


@pytest.mark.parametrize("name", ["model.safetensors", "optimizer.safetensors", "rng.safetensors"])
def test_checkpoint_detects_corruption(tmp_path: Path, name: str) -> None:
    path = tmp_path / "checkpoint"
    _write(path)
    target = path / name
    raw = target.read_bytes()
    target.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    with pytest.raises(CheckpointError, match="integrity check"):
        load_checkpoint(path)


def test_checkpoint_rejects_unknown_file_and_wrong_fingerprint(tmp_path: Path) -> None:
    path = tmp_path / "checkpoint"
    _write(path)
    with pytest.raises(CheckpointError, match="fingerprint mismatch"):
        load_checkpoint(path, fingerprints={**FINGERPRINTS, "train": "d" * 64})
    (path / "unexpected.json").write_text("{}", encoding="utf-8")
    with pytest.raises(CheckpointError, match="unexpected files"):
        load_checkpoint(path)


@pytest.mark.parametrize(
    ("name", "change", "message"),
    [
        ("manifest.json", lambda o: o.update(schema_version=True), "schema version"),
        ("manifest.json", lambda o: o["environment"].update(threads=-1), "environment"),
        ("manifest.json", lambda o: o["files"].update({"../escape": {}}), "manifest files"),
        ("training_config.json", lambda o: o.update(extra=True), "TrainingConfig fields"),
        ("training_state.json", lambda o: o["state"].update(step=999), "counters"),
        ("training_state.json", lambda o: o["python_rng"][1].__setitem__(0, -1), "random state"),
        ("training_state.json", lambda o: o["optimizer_groups"][0].update(lr=0), "learning rate"),
    ],
)
def test_checkpoint_rejects_invalid_json_schema(
    tmp_path: Path, name: str, change: Any, message: str
) -> None:
    path = tmp_path / "checkpoint"
    _write(path)
    _tamper_json(path, name, change)
    with pytest.raises(CheckpointError, match=message):
        load_checkpoint(path)


@pytest.mark.parametrize(
    ("name", "key", "value", "message"),
    [
        (
            "model.safetensors",
            "token_embedding.weight",
            torch.full((260, 8), float("nan")),
            "model parameter",
        ),
        ("optimizer.safetensors", "token_embedding.weight/step", torch.tensor(5.0), "step differs"),
        (
            "optimizer.safetensors",
            "token_embedding.weight/exp_avg_sq",
            torch.full((260, 8), -1.0),
            "second moment",
        ),
        ("rng.safetensors", "torch_cpu", torch.zeros(1, dtype=torch.uint8), "random state tensor"),
    ],
)
def test_checkpoint_rejects_invalid_tensor_payload(
    tmp_path: Path, name: str, key: str, value: torch.Tensor, message: str
) -> None:
    path = tmp_path / "checkpoint"
    _write(path)
    tensors = load_file(path / name)
    tensors[key] = value
    save_file(tensors, path / name)
    _update_manifest_file(path, name)
    with pytest.raises(CheckpointError, match=message):
        load_checkpoint(path)


def test_checkpoint_rejects_pending_gradients(tmp_path: Path) -> None:
    model, optimizer, config = _model_and_optimizer()
    model(torch.tensor([[1, 2, 3, 4]])).sum().backward()
    with pytest.raises(CheckpointError, match="cleared gradients"):
        save_checkpoint(
            tmp_path / "checkpoint",
            model=model,
            optimizer=optimizer,
            config=config,
            state=TrainingState(),
            fingerprints=FINGERPRINTS,
        )
