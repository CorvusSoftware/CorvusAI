# Initial technical stack

## Accepted decisions

- CorvusAI is a universal AI construction framework. A configurable causal Transformer is the first planned model.
- Python 3.12 and PyTorch establish the initial runtime. CPU FP32 is the reference path.
- uv resolves and locks development dependencies; setuptools builds the distribution.
- Ruff, Pyright and pytest provide style, type and behavior checks.
- TOML is the configuration format. The standard library provides parsing and typed dataclasses.
- Safetensors is the accepted future model weight format. It is not a dependency before checkpoint implementation.
- Apache 2.0 is the project license.
- Python API and CLI share the same implementation. No default networking or telemetry is used by runtime commands.
- Rust, C++ and GPU kernels are deferred until measured need. No future-phase implementations are part of this foundation.

## Runtime scope

The lock uses the CPU PyTorch index on Linux and Windows and PyPI on macOS. This makes the reference environment predictable. The locked macOS wheel targets Apple Silicon on macOS 14 or newer; other architectures and Linux distributions require compatible PyTorch wheels. CUDA, ROCm, MPS and XPU detection reflects the installed PyTorch backend; real accelerator training support is not established by detection or simulated tests. Automatic device selection prefers CUDA/ROCm, MPS, XPU, then CPU. Explicit unavailable devices fail. Automatic precision is FP32.

The seed is validated as an unsigned 64-bit integer and reported; it does not mutate process-global random state. Numerical precision validation probes an actual matrix multiplication, not full training compatibility.

The validated direction also includes user-controlled local and explicitly authorized remote data, a CorvusAI byte-level BPE tokenizer, pretraining, SFT, preference and reinforcement learning, multilingual models, optional memory and retrieval, reasoning and permission-controlled tools, and future desktop and local web applications. These are roadmap scope, not implemented capabilities.

## Verification

Run the locked installation, lint, formatting, Pyright, pytest, both CLI commands and package build. CI runs the CPU validation matrix on Linux, Windows and macOS. Accelerator validation and model construction remain separate future gates.
