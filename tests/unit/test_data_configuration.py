from pathlib import Path

import pytest

from corvusai.core.errors import ConfigurationError
from corvusai.data.configuration import (
    DatasetConfig,
    SplitConfig,
    TokenizerConfig,
    load_data_config,
)

VALID = """
[[sources]]
id = "original"
path = "corpus.txt"
format = "txt"
license = "Apache-2.0"
"""


def test_defaults_and_relative_path(tmp_path: Path) -> None:
    path = tmp_path / "data.toml"
    path.write_text(VALID)
    config = load_data_config(path)
    assert config.sources[0].path == tmp_path / "corpus.txt"
    assert config.tokenizer.vocab_size == 32768
    assert config.split == SplitConfig(90, 5, 5)
    assert config.dataset == DatasetConfig(512, 8)


@pytest.mark.parametrize(
    "text",
    [
        "[data]\nseed=true\n" + VALID,
        "[data]\nunknown=1\n" + VALID,
        VALID.replace("corpus.txt", "https://example.com/corpus.txt"),
        VALID.replace('license = "Apache-2.0"', 'license = ""'),
        VALID + VALID,
        "[tokenizer]\nvocab_size=259\n" + VALID,
        "[data.split]\ntrain=89\n" + VALID,
        "[dataset]\nsequence_length=0\n" + VALID,
        "[dataset]\nunknown=1\n" + VALID,
        "[[sources]]\nid='x'\n",
    ],
)
def test_bad_configuration(tmp_path: Path, text: str) -> None:
    path = tmp_path / "data.toml"
    path.write_text(text)
    with pytest.raises(ConfigurationError):
        load_data_config(path)


def test_wrong_types() -> None:
    with pytest.raises(ConfigurationError):
        TokenizerConfig(vocab_size=True)
    with pytest.raises(ConfigurationError):
        SplitConfig(100, 0, 0)
