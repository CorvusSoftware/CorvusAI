import platform

import torch

from corvusai.runtime.diagnostics import diagnose_runtime


def test_real_diagnostics() -> None:
    report = diagnose_runtime()
    assert report.python_version == platform.python_version()
    assert report.torch_version == str(torch.__version__)
    assert report.platform == platform.system()
    assert "cpu" in report.available_devices
    assert report.selected_device == "cpu"
    assert report.precision == "float32"
