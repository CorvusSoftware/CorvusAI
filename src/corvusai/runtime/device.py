"""Device capability detection and explicit selection."""

import torch

from corvusai.core.errors import DeviceUnavailableError


def detect_available_devices() -> tuple[str, ...]:
    """Report PyTorch device types in automatic selection priority order."""
    devices: list[str] = []
    if torch.cuda.is_available():
        devices.append("cuda")
    if torch.backends.mps.is_available():
        devices.append("mps")
    if torch.xpu.is_available():
        devices.append("xpu")
    devices.append("cpu")
    return tuple(devices)


def resolve_device(requested_device: str) -> torch.device:
    """Resolve auto or reject an unavailable explicit device."""
    if requested_device == "cpu":
        return torch.device("cpu")
    available = detect_available_devices()
    if requested_device == "auto":
        return torch.device(available[0])
    if requested_device not in available:
        raise DeviceUnavailableError(f"Device unavailable: {requested_device}")
    return torch.device(requested_device)


def device_backend(device: torch.device) -> str:
    """Identify ROCm separately from CUDA despite their shared device API."""
    if device.type == "cuda":
        return "rocm" if torch.version.hip is not None else "cuda"
    return device.type
