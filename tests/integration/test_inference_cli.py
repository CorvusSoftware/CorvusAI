"""CLI validation before generation."""

import pytest

from corvusai.cli.main import main


def test_generate_invalid_config(capsys: pytest.CaptureFixture) -> None:
    assert (
        main(
            [
                "generate",
                "missing.toml",
                "--checkpoint",
                "missing",
                "--tokenizer",
                "missing.json",
                "--prompt",
                "",
            ]
        )
        == 1
    )
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Cannot read inference configuration" in captured.err


def test_generate_requires_prompt() -> None:
    with pytest.raises(SystemExit) as exc:
        main(["generate", "configs/inference.toml", "--checkpoint", "x", "--tokenizer", "y"])
    assert exc.value.code == 2
