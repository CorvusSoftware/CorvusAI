import subprocess
import sys
from pathlib import Path

import pytest

from corvusai.runtime.device import detect_available_devices


def invoke(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "corvusai.cli.main", *args],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )


def test_doctor() -> None:
    result = invoke("doctor")
    assert result.returncode == 0, result.stderr
    assert "CPU tensor probe: PASS" in result.stdout
    assert "PyTorch:" in result.stdout


def test_validate(tmp_path: Path) -> None:
    path = tmp_path / "runtime.toml"
    path.write_text('[runtime]\ndevice="cpu"\nprecision="float32"\nseed=42\n')
    result = invoke("validate", str(path))
    assert result.returncode == 0, result.stderr
    assert "Runtime configuration: valid" in result.stdout


def test_invalid_config(tmp_path: Path) -> None:
    path = tmp_path / "runtime.toml"
    path.write_text("[runtime]\nseed=false\n")
    result = invoke("validate", str(path))
    assert result.returncode == 1
    assert "Error:" in result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize("args", [(), ("missing-command",), ("validate",)])
def test_bad_arguments(args: tuple[str, ...]) -> None:
    assert invoke(*args).returncode == 2


def test_help() -> None:
    result = invoke("--help")
    assert result.returncode == 0
    assert "doctor" in result.stdout
    assert "validate" in result.stdout


def test_unavailable_device(tmp_path: Path) -> None:
    available = detect_available_devices()
    missing = next((name for name in ("cuda", "mps", "xpu") if name not in available), None)
    if missing is None:
        pytest.skip("All accelerator device types are available")
    path = tmp_path / "runtime.toml"
    path.write_text(f'[runtime]\ndevice="{missing}"\n')
    result = invoke("validate", str(path))
    assert result.returncode == 1
    assert f"Device unavailable: {missing}" in result.stderr
