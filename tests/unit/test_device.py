import pytest
import torch

from corvusai.core.errors import DeviceUnavailableError
from corvusai.runtime import device


def test_real_cpu() -> None:
    assert "cpu" in device.detect_available_devices()
    assert device.resolve_device("cpu") == torch.device("cpu")


@pytest.mark.parametrize(
    "detected", [("cuda", "mps", "cpu"), ("mps", "cpu"), ("xpu", "cpu"), ("cpu",)]
)
def test_auto_selection(monkeypatch: pytest.MonkeyPatch, detected: tuple[str, ...]) -> None:
    monkeypatch.setattr(device, "detect_available_devices", lambda: detected)
    assert device.resolve_device("auto").type == detected[0]


def test_no_explicit_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(device, "detect_available_devices", lambda: ("cpu",))
    with pytest.raises(DeviceUnavailableError):
        device.resolve_device("cuda")


def test_rocm_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.version, "hip", "6.0")
    assert device.device_backend(torch.device("cuda")) == "rocm"
    monkeypatch.setattr(torch.version, "hip", None)
    assert device.device_backend(torch.device("cuda")) == "cuda"
