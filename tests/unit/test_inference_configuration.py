from pathlib import Path

import pytest

from corvusai.core.errors import ConfigurationError
from corvusai.inference.configuration import InferenceConfig, load_inference_config
from corvusai.inference.generation_state import GenerationResult


def test_defaults_and_result() -> None:
    assert load_inference_config("configs/inference.toml") == InferenceConfig()
    assert GenerationResult("", (2,), 1, "eos").generated_tokens == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"device": "cuda"},
        {"precision": "bfloat16"},
        {"use_kv_cache": 1},
        {"strategy": "beam"},
        {"temperature": 0},
        {"temperature": float("inf")},
        {"temperature": 1e-20},
        {"top_k": -1},
        {"top_p": float("nan")},
        {"top_p": 1.1},
        {"max_new_tokens": 0},
        {"max_output_bytes": -1},
        {"seed": True},
    ],
)
def test_invalid_config(kwargs: dict) -> None:
    with pytest.raises(ConfigurationError):
        InferenceConfig(**kwargs)


def test_unknown_toml_field(tmp_path: Path) -> None:
    path = tmp_path / "inference.toml"
    path.write_text("[inference]\n[generation]\nunknown=1\n")
    with pytest.raises(ConfigurationError):
        load_inference_config(path)
