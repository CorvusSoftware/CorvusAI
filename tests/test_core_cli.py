"""Framework entry point and from-scratch plain-text model workflow."""

from pathlib import Path

import pytest
import torch

from corvusai.cli import main
from corvusai.tokenization.bpe import ByteBPE


def test_core_help_and_unknown_command(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    assert "tokenizer" in capsys.readouterr().out
    with pytest.raises(SystemExit) as exc:
        main(["interactive"])
    assert exc.value.code == 2


def test_subcommand_help(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["train", "--help"])
    assert exc.value.code == 0
    assert "--architecture" in capsys.readouterr().out


def test_plain_text_training_workflow(tmp_path: Path, capsys):
    corpus = tmp_path / "train.txt"
    validation = tmp_path / "validation.txt"
    corpus.write_text("Le jardin est calme. Les oiseaux chantent.\n" * 8, encoding="utf-8")
    validation.write_text("Le soleil brille sur le jardin.\n" * 8, encoding="utf-8")
    tokenizer = tmp_path / "tokenizer.json"
    output = tmp_path / "model"
    main(["tokenizer", "--input", str(corpus), "--output", str(tokenizer), "--merges", "8"])
    learned = ByteBPE.load(tokenizer)
    assert learned.merges == ByteBPE.train([corpus.read_bytes()], merges=8).merges
    assert learned.decode(learned.encode("Le jardin est calme.")) == "Le jardin est calme."
    main(["train", "--corpus", str(corpus), "--validation-corpus", str(validation),
          "--tokenizer", str(tokenizer), "--output", str(output), "--architecture", "modern",
          "--width", "16", "--heads", "4", "--kv-heads", "2", "--layers", "1",
          "--context-length", "16", "--steps", "1", "--batch-size", "1",
          "--eval-every", "1", "--device", "cpu"])
    checkpoint = output / "best.pt"
    state = torch.load(checkpoint, weights_only=True)
    assert state["format"] == "corvus-modern-bpe-checkpoint-v1"
    assert state["config"]["vocab_size"] == learned.vocab_size
    capsys.readouterr()
    main(["generate", "--checkpoint", str(checkpoint), "--tokenizer", str(tokenizer),
          "--prompt", "Le jardin", "--max-new-tokens", "1", "--device", "cpu"])
    assert capsys.readouterr().out.startswith("Le jardin")


def test_tokenizer_legacy_directory_mode(tmp_path: Path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    source = corpus / "sample.py"
    source.write_text("def add(x): return x + 1\n" * 4, encoding="utf-8")
    (corpus / "unselected.txt").write_text("unselected text " * 100, encoding="utf-8")
    output = tmp_path / "tokenizer.json"
    main(["tokenizer", "--input", str(corpus), "--output", str(output), "--merges", "8"])
    assert ByteBPE.load(output).merges == ByteBPE.train([source.read_bytes()], merges=8).merges
