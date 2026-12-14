"""Data Engine contract and CPU integration tests."""

import hashlib
import json
from pathlib import Path

import pytest
import torch

from corvusai.tokenization.bpe import ByteBPE
from corvusai.tokenization.bpe import main as tokenizer_main
from corvusai.training.bpe_trainer import train_bpe
from corvusai.training.manifest import load_manifest
from corvusai.training.prepare import prepare


@pytest.fixture
def dataset(tmp_path: Path):
    root = tmp_path / "source"
    names = ["alpha/a.py", "alpha/b.py", "beta/c.py", "beta/d.py"]
    for index, name in enumerate(names):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"def function_{index}(x):\n    return x + {index}\n", encoding="utf-8")
    (root / "unapproved.py").write_text("unapproved = 99999\n" * 10, encoding="utf-8")
    licenses = tmp_path / "licenses.json"
    licenses.write_text(json.dumps(dict.fromkeys(names, "MIT")), encoding="utf-8")
    groups = tmp_path / "groups.json"
    groups.write_text(json.dumps({name: name.split("/")[0] for name in names}), encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    prepare(root, manifest, licenses=licenses, groups=groups)
    return root, manifest, licenses, groups


def test_group_split_and_v2_compatibility(dataset, tmp_path):
    root, manifest, licenses, groups = dataset
    first = json.loads(manifest.read_bytes())
    second = prepare(root, tmp_path / "again.json", licenses=licenses, groups=groups)
    assert first == second
    assert first["format"] == "corvus-dataset-manifest-v3"
    assert {r["group"] for r in first["train"]}.isdisjoint(
        r["group"] for r in first["validation"]
    )
    verified = load_manifest(root, manifest)
    assert len(verified.train) == len(verified.validation) == 2
    assert all(name != "unapproved.py" for name, _ in verified.train + verified.validation)
    old = tmp_path / "v2.json"
    prepare(root, old, licenses=licenses)
    assert len(load_manifest(root, old).train) + len(load_manifest(root, old).validation) == 4


def test_group_mapping_required(dataset):
    root, manifest, licenses, groups = dataset
    groups.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Missing repository group"):
        prepare(root, manifest, licenses=licenses, groups=groups)


@pytest.mark.parametrize("split", ["train", "validation"])
def test_changed_source_rejected(dataset, split):
    root, manifest, _, _ = dataset
    record = json.loads(manifest.read_bytes())[split][0]
    (root / record["path"]).write_text("changed = 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="integrity mismatch"):
        load_manifest(root, manifest)


@pytest.mark.parametrize("bad_path", ["../outside.py", "/tmp/file.py", "C:/file.py",
                                     "alpha/../beta/c.py", "alpha\\a.py"])
def test_unsafe_path_rejected(dataset, bad_path):
    root, manifest, _, _ = dataset
    payload = json.loads(manifest.read_bytes())
    payload["train"][0]["path"] = bad_path
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid manifest path"):
        load_manifest(root, manifest)


def test_symlink_rejected(dataset, tmp_path):
    root, manifest, _, _ = dataset
    payload = json.loads(manifest.read_bytes())
    target = tmp_path / "outside.py"
    path = root / payload["train"][0]["path"]
    target.write_bytes(path.read_bytes())
    path.unlink()
    try:
        path.symlink_to(target)
    except OSError:
        pytest.skip("Symlinks not available")
    with pytest.raises(ValueError, match="symlink"):
        load_manifest(root, manifest)


def test_cross_split_group_rejected(dataset):
    root, manifest, _, _ = dataset
    payload = json.loads(manifest.read_bytes())
    payload["validation"][0]["group"] = payload["train"][0]["group"]
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="group overlaps"):
        load_manifest(root, manifest)


def test_duplicate_content_with_valid_hash_rejected(dataset):
    root, manifest, _, _ = dataset
    payload = json.loads(manifest.read_bytes())
    train, validation = payload["train"][0], payload["validation"][0]
    data = (root / train["path"]).read_bytes()
    (root / validation["path"]).write_bytes(data)
    validation.update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate or near-duplicate"):
        load_manifest(root, manifest)


def test_invalid_license_and_empty_split_rejected(dataset):
    root, manifest, _, _ = dataset
    payload = json.loads(manifest.read_bytes())
    payload["train"][0]["license"] = "UNKNOWN"
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="license"):
        load_manifest(root, manifest)
    payload["train"] = []
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="nonempty"):
        load_manifest(root, manifest)


def test_tokenizer_only_learns_train_split(dataset, tmp_path, monkeypatch):
    root, manifest, _, _ = dataset
    output = tmp_path / "tokenizer.json"
    verified = load_manifest(root, manifest)
    expected = ByteBPE.train([data for _, data in verified.train], merges=12)
    monkeypatch.setattr("sys.argv", [
        "bpe", "--input", str(root), "--manifest", str(manifest),
        "--output", str(output), "--merges", "12",
    ])
    tokenizer_main()
    assert ByteBPE.load(output).merges == expected.merges


def test_manifest_training_resume_and_integrity(dataset, tmp_path):
    root, manifest, _, _ = dataset
    tokenizer = tmp_path / "tokenizer.json"
    ByteBPE([]).save(tokenizer)
    output = tmp_path / "run"
    options = {"manifest": manifest, "architecture": "modern", "context_length": 8,
               "batch_size": 1, "width": 16, "heads": 4, "kv_heads": 2, "layers": 1,
               "eval_every": 1}
    train_bpe(root, tokenizer, output, steps=1, **options)
    state = torch.load(output / "latest.pt", weights_only=True)
    assert state["manifest_sha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert state["validation_sha256"]
    assert (output / "best.pt").is_file()
    train_bpe(root, tokenizer, output, steps=2, resume=True, **options)
    resumed = torch.load(output / "latest.pt", weights_only=True)
    assert resumed["step"] == 2
    metrics = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
    assert all(row["validation_loss"] > 0 for row in metrics)
    assert all(row["manifest_sha256"] == state["manifest_sha256"] for row in metrics)
    with pytest.raises(ValueError, match="mutually exclusive"):
        train_bpe(root, tokenizer, output, validation_corpus=root, **options)
    manifest.write_bytes(manifest.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="manifest mismatch"):
        train_bpe(root, tokenizer, output, steps=3, resume=True, **options)
    payload = json.loads(manifest.read_bytes())
    (root / payload["validation"][0]["path"]).write_text("changed = 7\n", encoding="utf-8")
    with pytest.raises(ValueError, match="integrity mismatch"):
        train_bpe(root, tokenizer, tmp_path / "invalid", steps=1, **options)
    assert not (tmp_path / "invalid").exists()
