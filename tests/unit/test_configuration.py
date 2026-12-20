from pathlib import Path

import pytest

from corvusai.core.configuration import RuntimeConfig, load_runtime_config
from corvusai.core.errors import ConfigurationError


def test_default_config(tmp_path: Path) -> None:
    path = tmp_path / "runtime.toml"
    path.write_text("[runtime]\n", encoding="utf-8")
    assert load_runtime_config(path) == RuntimeConfig()


def test_explicit_config(tmp_path: Path) -> None:
    path = tmp_path / "runtime.toml"
    path.write_text('[runtime]\ndevice="auto"\nprecision="float16"\nseed=7\n')
    assert load_runtime_config(path) == RuntimeConfig("auto", "float16", 7)


@pytest.mark.parametrize(
    "content",
    [
        "",
        "[runtime",
        "runtime = 1",
        "[other]\nkey=1",
        "[runtime]\nunknown=1",
        '[runtime]\ndevice="invalid"',
        "[runtime]\ndevice=[]",
        '[runtime]\nprecision="int8"',
        "[runtime]\nseed=true",
        "[runtime]\nseed=-1",
        "[runtime]\nseed=18446744073709551616",
        "[runtime]\nseed=1.5",
    ],
)
def test_invalid_config(tmp_path: Path, content: str) -> None:
    path = tmp_path / "runtime.toml"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ConfigurationError):
        load_runtime_config(path)


def test_missing_config(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError):
        load_runtime_config(tmp_path / "missing.toml")
