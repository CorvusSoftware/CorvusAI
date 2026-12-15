"""V4 source transformations, split integrity and a real recipe training run."""

import hashlib
import json
from pathlib import Path

import pytest
import torch

from corvusai.cli import main
from corvusai.project import prepare_project, train_project
from corvusai.tokenization.bpe import ByteBPE
from corvusai.training.manifest import load_manifest
from corvusai.training.prepare import prepare

FORMATS = ["py", "txt", "md", "jsonl"]


def _write(root: Path, name: str, content: str) -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


@pytest.fixture
def mixed(tmp_path):
    root = tmp_path / "corpus"
    sources = {
        "alpha/a.txt": "Clouds drift across the mountain peaks. " * 4,
        "alpha/b.jsonl": (
            json.dumps({"text": "Blue water flows under the bridge. " * 4,
                        "metadata": "DO_NOT_TRAIN_ON_ME"}) + "\n\n"
            + json.dumps({"text": "A narrow path leads into the forest. " * 4}) + "\n"
        ),
        "beta/a.md": "# Orchard\nPears and apples ripen in autumn. " * 4,
        "beta/b.jsonl": (
            json.dumps({"text": "A morning train crosses the valley. " * 4}) + "\n"
            + json.dumps({"text": "The lighthouse shines over the harbor. " * 4}) + "\n"
        ),
        "beta/c.py": "def square(value):\n    return value * value\n",
    }
    for name, content in sources.items():
        _write(root, name, content)
    _write(root, "unapproved.txt", "must never be included")
    licenses = tmp_path / "licenses.json"
    licenses.write_text(json.dumps(dict.fromkeys(sources, "AGPL-3.0-only")), encoding="utf-8")
    groups = tmp_path / "groups.json"
    groups.write_text(json.dumps({name: name.split("/")[0] for name in sources}), encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    prepare(root, manifest, licenses=licenses, groups=groups, formats=FORMATS)
    return root, manifest, licenses, groups


def test_v4_transform_and_group_split(mixed, tmp_path, capsys):
    root, manifest, licenses, groups = mixed
    payload = json.loads(manifest.read_bytes())
    assert payload["format"] == "corvus-dataset-manifest-v4"
    assert payload["formats"] == sorted(FORMATS)
    assert payload["split_by"] == "group"
    assert {row["group"] for row in payload["train"]}.isdisjoint(
        row["group"] for row in payload["validation"]
    )
    verified = load_manifest(root, manifest)
    documents = dict(verified.train + verified.validation)
    assert len(documents) == 7
    assert documents["alpha/a.txt"] == (root / "alpha/a.txt").read_bytes()
    assert documents["beta/a.md"] == (root / "beta/a.md").read_bytes()
    assert documents["beta/c.py"] == (root / "beta/c.py").read_bytes()
    assert documents["alpha/b.jsonl#L1"] == b"Blue water flows under the bridge. " * 4
    assert documents["alpha/b.jsonl#L3"] == b"A narrow path leads into the forest. " * 4
    assert all(b"DO_NOT_TRAIN_ON_ME" not in data for data in documents.values())
    assert "unapproved.txt" not in documents
    again = tmp_path / "again.json"
    main(["prepare", "--input", str(root), "--licenses", str(licenses),
          "--groups", str(groups), "--formats", *FORMATS, "--output", str(again)])
    assert again.read_bytes() == manifest.read_bytes()
    assert json.loads(capsys.readouterr().out)["rejected_counts"] == {
        "license_missing_or_not_allowlisted": 1,
    }
    ungrouped = tmp_path / "file-split.json"
    result = prepare(root, ungrouped, licenses=licenses, formats=FORMATS)
    assert result["split_by"] == "file"
    assert all("group" not in r for r in result["train"] + result["validation"])
    assert len(load_manifest(root, ungrouped).train + load_manifest(root, ungrouped).validation) == 7


@pytest.mark.parametrize("bad", [
    '{broken}', '{}', '{"text": 12}', '{"text":"  "}', '{"text":"\\u0000"}',
    '{"text":"\\ud800"}', '{"text":"first", "text":"second"}', '{"text":"ok","x":NaN}',
    '["not an object"]',
])
def test_invalid_jsonl_rejected(mixed, tmp_path, bad):
    root, _, licenses, _ = mixed
    _write(root, "bad.jsonl", bad + "\n")
    declared = json.loads(licenses.read_bytes())
    declared["bad.jsonl"] = "MIT"
    licenses.write_text(json.dumps(declared), encoding="utf-8")
    output = tmp_path / "bad-manifest.json"
    result = prepare(root, output, licenses=licenses, formats=FORMATS)
    assert result["rejected_counts"]["invalid_document"] == 1
    assert all(r["path"] != "bad.jsonl" for r in result["train"] + result["validation"])
    load_manifest(root, output)


def test_deduplication_across_files_and_records(mixed, tmp_path):
    root, _, licenses, _ = mixed
    _write(root, "a.txt", "Duplicate passage with spaces.\n")
    _write(root, "z.jsonl", '{"text":"Duplicate  passage with spaces."}\n')
    _write(root, "zz.jsonl", '{"text":"Unique line."}\n{"text":"Unique line."}\n')
    # JSON escapes must not hide a high-confidence secret in decoded text.
    _write(root, "secret.jsonl", r'{"text":"password = \u0027fake-test-secret\u0027"}' + "\n")
    declared = json.loads(licenses.read_bytes())
    declared.update(dict.fromkeys(["a.txt", "z.jsonl", "zz.jsonl", "secret.jsonl"], "MIT"))
    licenses.write_text(json.dumps(declared), encoding="utf-8")
    output = tmp_path / "filtered.json"
    result = prepare(root, output, licenses=licenses, formats=FORMATS)
    assert result["rejected_counts"]["duplicate_or_near_duplicate"] == 2
    assert result["rejected_counts"]["potential_secret"] == 1
    documents = dict(load_manifest(root, output).train + load_manifest(root, output).validation)
    assert "a.txt" in documents
    assert not any(name.startswith(("z.jsonl", "zz.jsonl", "secret.jsonl")) for name in documents)


@pytest.mark.parametrize(("problem", "error"), [
    ("format", "Formats"), ("split", "split_by"), ("count", "document count mismatch"),
    ("path", "Invalid manifest path"), ("license", "license"), ("group", "group overlaps"),
    ("raw", "integrity mismatch"), ("duplicate", "Duplicate or near-duplicate"),
    ("invalid_jsonl", "Invalid JSONL"), ("secret", "Potential secret"),
])
def test_v4_verifies_against_tampering(mixed, problem, error):
    root, manifest, _, _ = mixed
    payload = json.loads(manifest.read_bytes())
    row = next(item for item in payload["validation"] if item["path"].endswith(".jsonl"))
    if problem == "format":
        payload["formats"] = ["exe"]
    elif problem == "split":
        payload["split_by"] = "unknown"
    elif problem == "count":
        row["documents"] += 1
    elif problem == "path":
        row["path"] = "../outside.jsonl"
    elif problem == "license":
        row["license"] = "UNKNOWN"
    elif problem == "group":
        row["group"] = payload["train"][0]["group"]
    elif problem == "raw":
        (root / row["path"]).write_text('{"text":"changed"}\n', encoding="utf-8")
    else:
        if problem == "duplicate":
            duplicate = load_manifest(root, manifest).train[0][1].decode("utf-8")
            content = (json.dumps({"text": duplicate}) + "\n").encode()
        elif problem == "invalid_jsonl":
            content = b'{"missing":"text"}\n'
        else:
            content = rb'{"text":"password = \u0027fake-test-secret\u0027"}' + b"\n"
        (root / row["path"]).write_bytes(content)
        row.update(sha256=hashlib.sha256(content).hexdigest(), bytes=len(content), documents=1)
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        load_manifest(root, manifest)


def test_v4_cannot_overwrite_corpus(mixed):
    root, _, licenses, _ = mixed
    source = root / "alpha/a.txt"
    original = source.read_bytes()
    with pytest.raises(ValueError, match="must not overwrite"):
        prepare(root, source, licenses=licenses, formats=FORMATS)
    assert source.read_bytes() == original


def test_v4_cannot_overwrite_hardlinked_corpus(mixed, tmp_path):
    root, _, licenses, _ = mixed
    source = root / "alpha/a.txt"
    original = source.read_bytes()
    alias = tmp_path / "alias.json"
    try:
        alias.hardlink_to(source)
    except OSError:
        pytest.skip("Hard links not available")
    with pytest.raises(ValueError, match="must not overwrite"):
        prepare(root, alias, licenses=licenses, formats=FORMATS)
    assert source.read_bytes() == alias.read_bytes() == original


def _recipe(tmp_path):
    path = tmp_path / "project.toml"
    path.write_text("""version = 1
[data]
root = "corpus"
manifest = "manifest.json"
[tokenizer]
merges = 8
[model]
architecture = "modern"
context_length = 8
width = 16
heads = 4
kv_heads = 2
layers = 1
[training]
steps = 1
batch_size = 1
device = "cpu"
""", encoding="utf-8")
    return path


def test_manifest_recipe_trains_only_verified_documents(mixed, tmp_path, capsys):
    root, manifest, _, _ = mixed
    verified = load_manifest(root, manifest)
    expected = ByteBPE.train([data for _, data in verified.train], merges=8)
    tokenizer = tmp_path / "cli-tokenizer.json"
    main(["tokenizer", "--input", str(root), "--manifest", str(manifest),
          "--output", str(tokenizer), "--merges", "8"])
    assert ByteBPE.load(tokenizer).merges == expected.merges
    capsys.readouterr()
    config = _recipe(tmp_path)
    main(["project", "validate", "--config", str(config)])
    metadata = json.loads(capsys.readouterr().out)
    assert metadata["data"]["manifest"]["sha256"] == verified.sha256
    assert metadata["data"]["train"]["documents"] == len(verified.train)
    output = tmp_path / "project"
    main(["project", "train", "--config", str(config), "--output", str(output)])
    assert ByteBPE.load(output / "tokenizer.json").merges == expected.merges
    state = torch.load(output / "model/best.pt", weights_only=True)
    assert state["manifest_sha256"] == verified.sha256
    assert state["validation_sha256"]
    assert state["step"] == 1
    assert json.loads((output / "run.json").read_text())["data"] == metadata["data"]
    capsys.readouterr()
    main(["generate", "--checkpoint", str(output / "model/best.pt"),
          "--tokenizer", str(output / "tokenizer.json"), "--prompt", "A ", "--max-new-tokens", "1",
          "--device", "cpu"])
    assert capsys.readouterr().out.startswith("A ")


@pytest.mark.parametrize(("replacement", "error"), [
    ('root = "corpus"\ntrain = "train.txt"', "mutually exclusive"),
    ('root = ""', "Both manifest root"),
])
def test_invalid_manifest_recipe(mixed, tmp_path, replacement, error):
    recipe = _recipe(tmp_path)
    recipe.write_text(recipe.read_text().replace('root = "corpus"', replacement), encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        prepare_project(recipe)


def test_changed_manifest_corpus_rejected_before_output(mixed, tmp_path):
    root, manifest, _, _ = mixed
    recipe = _recipe(tmp_path)
    row = json.loads(manifest.read_bytes())["validation"][0]
    (root / row["path"]).write_bytes(b"modified")
    output = tmp_path / "project"
    with pytest.raises(ValueError, match="integrity mismatch"):
        train_project(recipe, output)
    assert not output.exists()

