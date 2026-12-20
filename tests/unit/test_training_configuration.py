from pathlib import Path

import pytest

from corvusai.core.errors import ConfigurationError, TrainingError
from corvusai.training.configuration import TrainingConfig, load_training_config
from corvusai.training.training_state import TrainingState


def test_reference_config() -> None:
    assert load_training_config("configs/training.toml") == TrainingConfig()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"device": "cuda"},
        {"precision": "float16"},
        {"seed": True},
        {"batch_size": 0},
        {"gradient_accumulation_steps": 1.5},
        {"warmup_steps": 1000},
        {"learning_rate": float("nan")},
        {"beta1": 1},
        {"min_learning_rate": 0.01},
        {"epsilon": 0},
        {"checkpoint_interval": -1},
    ],
)
def test_invalid_config(kwargs: dict) -> None:
    with pytest.raises(ConfigurationError):
        TrainingConfig(**kwargs)


def test_unknown_toml_field(tmp_path: Path) -> None:
    path = tmp_path / "training.toml"
    path.write_text(Path("configs/training.toml").read_text() + "\nunknown = 1\n")
    with pytest.raises(ConfigurationError):
        load_training_config(path)


def test_state_validation() -> None:
    assert TrainingState().step == 0
    with pytest.raises(TrainingError):
        TrainingState(step=1)
