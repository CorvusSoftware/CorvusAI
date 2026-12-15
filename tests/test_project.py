"""Versioned project recipes and the actual from-scratch model chain."""

import hashlib
import json
from pathlib import Path

import pytest
import torch

from corvusai.cli import main
from corvusai.project import prepare_project, train_project
from corvusai.tokenization.bpe import ByteBPE

RECIPE = """version = 1
[data]
train = "train.txt"
validation = "validation.txt"
[tokenizer]
merges = 8
[model]
architecture = "modern"
context_length = 16
width = 16
heads = 4
kv_heads = 2
layers = 1
[training]
steps = 1
batch_size = 1
seed = 17
eval_every = 1
device = "cpu"
"""


@pytest.fixture
def recipe(tmp_path: Path) -> Path:
    directory = tmp_path / "recipe"
    directory.mkdir()
    (directory / "train.txt").write_text("The birds sing in the garden.\n" * 8, encoding="utf-8")
    (directory / "validation.txt").write_text(
        "The flowers grow in the rain.\n" * 8, encoding="utf-8",
    )
    path = directory / "project.toml"
    path.write_text(RECIPE, encoding="utf-8")
    return path


@pytest.mark.parametrize(("old", "new", "error"), [
    ("version = 1", "version = 2", "version"),
    ("version = 1", "version = true", "version"),
    ("version = 1", "version = 1\nplugin = 'not-supported'", "Unknown recipe"),
    ("merges = 8", "merges = -1", "nonnegative"),
    ("merges = 8", "merges = true", "must be int"),
    ("width = 16", "widht = 16", "Unknown"),
    ("heads = 4", "heads = 3", "divisible"),
    ("width = 16", "width = 12", "even head dimension"),
    ("architecture = \"modern\"", "architecture = \"legacy\"", "fixed width"),
    ("steps = 1", "steps = 0", "positive"),
    ("eval_every = 1", "eval_every = 2", "cannot exceed"),
    ("seed = 17", "seed = -1", "seed"),
    ('device = "cpu"', 'device = "cpu"\nmixed_precision = true', "requires CUDA"),
    ('device = "cpu"', 'device = "cpu"\namp_dtype = "bf16"', "BF16 requires"),
    ("batch_size = 1", "batch_size = \"1\"", "must be int"),
])
def test_invalid_recipe_does_not_create_output(recipe, tmp_path, old, new, error):
    recipe.write_text(RECIPE.replace(old, new), encoding="utf-8")
    output = tmp_path / "run"
    with pytest.raises(ValueError, match=error):
        train_project(recipe, output)
    assert not output.exists()


@pytest.mark.parametrize(("problem", "error"), [
    ("same_file", "paths must differ"),
    ("same_content", "identical content"),
    ("missing", "regular file"),
    ("invalid_utf8", "UTF-8"),
    ("short", "too few BPE tokens"),
])
def test_invalid_corpus(recipe, tmp_path, problem, error):
    validation = recipe.parent / "validation.txt"
    if problem == "same_file":
        recipe.write_text(RECIPE.replace('validation = "validation.txt"',
                                        'validation = "train.txt"'), encoding="utf-8")
    elif problem == "same_content":
        validation.write_bytes((recipe.parent / "train.txt").read_bytes())
    elif problem == "missing":
        validation.unlink()
    elif problem == "invalid_utf8":
        validation.write_bytes(b"\xff")
    else:
        validation.write_bytes(b"x")
    output = tmp_path / "run"
    with pytest.raises(ValueError, match=error):
        train_project(recipe, output)
    assert not output.exists()


def test_legacy_recipe_uses_fixed_dimensions(recipe):
    legacy = RECIPE.replace('architecture = "modern"', 'architecture = "legacy"')
    for line in ("width = 16", "heads = 4", "kv_heads = 2", "layers = 1"):
        legacy = legacy.replace(line + "\n", "")
    recipe.write_text(legacy, encoding="utf-8")
    metadata, _ = prepare_project(recipe)
    assert metadata["model"] == {"architecture": "legacy", "context_length": 16}


def test_documented_example_recipe():
    path = Path(__file__).resolve().parents[1] / "examples/text/project.toml"
    metadata, _ = prepare_project(path)
    assert metadata["data"]["train"]["tokens"] > metadata["model"]["context_length"]
    assert metadata["data"]["validation"]["tokens"] > metadata["model"]["context_length"]


def test_existing_project_output_is_untouched(recipe, tmp_path):
    output = tmp_path / "run"
    output.mkdir()
    sentinel = output / "tokenizer.json"
    sentinel.write_text("existing tokenizer", encoding="utf-8")
    with pytest.raises(ValueError, match="new directory"):
        train_project(recipe, output)
    assert sentinel.read_text(encoding="utf-8") == "existing tokenizer"
    assert list(output.iterdir()) == [sentinel]


def test_recipe_cli_validation_training_and_generation(recipe, tmp_path, monkeypatch, capsys):
    # Paths inside the recipe are relative to the recipe, not the current directory.
    monkeypatch.chdir(tmp_path)
    output = tmp_path / "run"
    main(["project", "validate", "--config", str(recipe)])
    metadata = json.loads(capsys.readouterr().out)
    train_bytes = (recipe.parent / "train.txt").read_bytes()
    expected = ByteBPE.train([train_bytes], merges=8)
    assert metadata["data"]["train"]["sha256"] == hashlib.sha256(train_bytes).hexdigest()
    assert metadata["tokenizer"]["vocab_size"] == expected.vocab_size
    assert not output.exists()

    main(["project", "train", "--config", str(recipe), "--output", str(output)])
    tokenizer_path = output / "tokenizer.json"
    assert ByteBPE.load(tokenizer_path).merges == expected.merges
    run = json.loads((output / "run.json").read_text(encoding="utf-8"))
    assert run["recipe_sha256"] == hashlib.sha256(recipe.read_bytes()).hexdigest()
    assert run["tokenizer"]["sha256"] == hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    assert run["model"] == metadata["model"]
    assert run["training"] == metadata["training"]
    checkpoint = output / "model" / "best.pt"
    state = torch.load(checkpoint, weights_only=True)
    assert state["format"] == "corvus-modern-bpe-checkpoint-v1"
    assert state["config"] == {
        "vocab_size": expected.vocab_size, "context_length": 16, "width": 16,
        "heads": 4, "layers": 1, "kv_heads": 2, "rope_base": 10000.0,
    }
    assert state["step"] == 1
    assert (output / "model" / "latest.pt").is_file()
    assert (output / "model" / "metrics.jsonl").is_file()
    capsys.readouterr()
    main(["generate", "--checkpoint", str(checkpoint), "--tokenizer", str(tokenizer_path),
          "--prompt", "The ", "--max-new-tokens", "1", "--device", "cpu"])
    assert capsys.readouterr().out.startswith("The ")
