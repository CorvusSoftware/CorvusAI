from dataclasses import replace
from pathlib import Path

import pytest

from corvusai.core.errors import ConfigurationError
from corvusai.models.configuration import ModelConfig, load_model_config

ROOT = Path(__file__).resolve().parents[2]


def test_reference_model_configuration() -> None:
    config = load_model_config(ROOT / "configs/models/transformer.toml")
    assert config == ModelConfig()
    assert config.head_dim == 32
    assert config.expected_parameter_count() == 11_405_568
    assert replace(config, vocab_size=370).expected_parameter_count() == 3_111_680
    assert replace(config, tie_word_embeddings=False).expected_parameter_count() == 19_794_176


@pytest.mark.parametrize(
    "changes",
    [
        {"architecture": "other"},
        {"vocab_size": 259},
        {"num_layers": 0},
        {"hidden_size": True},
        {"hidden_size": 255},
        {"hidden_size": 24, "num_attention_heads": 8},
        {"num_attention_heads": 0},
        {"num_key_value_heads": 3},
        {"num_key_value_heads": 16},
        {"intermediate_size": -1},
        {"max_sequence_length": 0},
        {"rope_theta": float("inf")},
        {"rope_theta": 0.5},
        {"rms_norm_eps": 0.0},
        {"rms_norm_eps": 1e-100},
        {"initializer_range": float("nan")},
        {"initializer_range": 1e38},
        {"initializer_range": 1e10},
        {"initializer_range": 10**400},
        {"attention_dropout": 1.0},
        {"attention_dropout": -0.1},
        {"attention_dropout": True},
        {"tie_word_embeddings": 1},
        {"seed": -1},
        {"seed": 2**64},
    ],
)
def test_bad_model_config(changes: dict) -> None:
    with pytest.raises(ConfigurationError):
        replace(ModelConfig(), **changes)


@pytest.mark.parametrize("text", ["", "[model]\nunknown=1", "[runtime]\nseed=42", "[model\n"])
def test_bad_toml(tmp_path: Path, text: str) -> None:
    path = tmp_path / "model.toml"
    path.write_text(text)
    with pytest.raises(ConfigurationError):
        load_model_config(path)
