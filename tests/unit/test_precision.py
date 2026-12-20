import pytest
import torch

from corvusai.core.errors import PrecisionNotSupportedError
from corvusai.runtime.precision import resolve_precision


@pytest.mark.parametrize("requested", ["auto", "float32"])
def test_real_cpu_precision(requested: str) -> None:
    assert resolve_precision(requested, torch.device("cpu")) == torch.float32


def test_unknown_precision() -> None:
    with pytest.raises(PrecisionNotSupportedError):
        resolve_precision("int8", torch.device("cpu"))


def test_failed_operation(monkeypatch: pytest.MonkeyPatch) -> None:
    def unavailable(*args: object, **kwargs: object) -> torch.Tensor:
        raise RuntimeError("unsupported operation")

    monkeypatch.setattr(torch, "ones", unavailable)
    with pytest.raises(PrecisionNotSupportedError):
        resolve_precision("float16", torch.device("cpu"))
