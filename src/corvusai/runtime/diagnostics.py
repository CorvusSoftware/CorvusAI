"""Local runtime diagnostics backed by actual hardware probes."""

import platform
from dataclasses import dataclass

import torch

from corvusai.runtime.device import detect_available_devices, device_backend, resolve_device
from corvusai.runtime.precision import resolve_precision


@dataclass(frozen=True, slots=True)
class RuntimeDiagnostics:
    python_version: str
    platform: str
    architecture: str
    torch_version: str
    available_devices: tuple[str, ...]
    selected_device: str
    backend: str
    precision: str


def diagnose_runtime() -> RuntimeDiagnostics:
    """Run a CPU FP32 tensor probe and report the detected environment."""
    device = resolve_device("cpu")
    dtype = resolve_precision("float32", device)
    return RuntimeDiagnostics(
        python_version=platform.python_version(),
        platform=platform.system(),
        architecture=platform.machine(),
        torch_version=str(torch.__version__),
        available_devices=detect_available_devices(),
        selected_device=str(device),
        backend=device_backend(device),
        precision=str(dtype).removeprefix("torch."),
    )
