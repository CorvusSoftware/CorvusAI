# V1.4 Training Engine

Risk: STANDARD (training persistence and memory behavior).
Add optional checkpoint cadence, modern activation recomputation, CUDA BF16
and end-to-end telemetry without changing model weights layout or default mode.
P0: CPU gradient parity, cached inference parity, deterministic resume,
checkpoint cadence and best checkpoint preservation, invalid option rejection.
P1: Ruff and full regression suite; CUDA measurements on target hardware.
