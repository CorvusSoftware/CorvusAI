"""Fresh local corpus to trained weights to CPU text generation."""

from dataclasses import replace
from pathlib import Path

import pytest

from corvusai.cli.main import main
from corvusai.inference.configuration import load_inference_config
from corvusai.inference.inference_engine import InferenceEngine


def test_complete_llm_pipeline(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    corpus = tmp_path / "corpus"
    tokenizer = tmp_path / "tokenizer.json"
    output = tmp_path / "run"
    common = ["--corpus", str(corpus), "--tokenizer", str(tokenizer)]
    assert main(["prepare-data", "configs/data.toml", "--output", str(corpus)]) == 0
    assert (
        main(
            [
                "train-tokenizer",
                "configs/data.toml",
                "--corpus",
                str(corpus),
                "--output",
                str(tokenizer),
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "train",
                "configs/training_smoke.toml",
                "--model",
                "configs/models/training_smoke.toml",
                *common,
                "--output",
                str(output),
            ]
        )
        == 0
    )
    checkpoint = output / "checkpoints/checkpoint_00000002"
    assert main(["evaluate", str(checkpoint), *common]) == 0
    assert "Validation loss:" in capsys.readouterr().out
    for name in (
        "optimizer.safetensors",
        "rng.safetensors",
        "training_state.json",
        "training_config.json",
    ):
        (checkpoint / name).unlink()
    for path in corpus.iterdir():
        path.unlink()
    corpus.rmdir()
    config_path = "configs/inference.toml"
    config = load_inference_config(config_path)
    engine = InferenceEngine.from_checkpoint(checkpoint, tokenizer, config)
    prompt = "a"
    result = engine.generate(prompt)
    assert result.generated_tokens > 0
    assert result.text
    assert result.stop_reason in ("eos", "context_limit")
    chunks = list(engine.stream(prompt))
    assert "".join(chunk.text for chunk in chunks) == result.text
    assert chunks[-1].stop_reason == result.stop_reason
    reference = InferenceEngine(engine.model, engine.tokenizer, replace(config, use_kv_cache=False))
    assert reference.generate(prompt) == result
    args = [
        "generate",
        config_path,
        "--checkpoint",
        str(checkpoint),
        "--tokenizer",
        str(tokenizer),
        "--prompt",
        prompt,
    ]
    assert main(args) == 0
    full = capsys.readouterr()
    assert full.out == result.text
    assert f"Stop: {result.stop_reason}" in full.err
    assert main([*args, "--stream"]) == 0
    assert capsys.readouterr() == full

    tokenizer.write_bytes(tokenizer.read_bytes() + b"\n")
    assert main(args) == 1
    failure = capsys.readouterr()
    assert not failure.out
    assert "fingerprint" in failure.err
