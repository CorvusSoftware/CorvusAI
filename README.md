# CorvusAI

CorvusAI is a framework for building artificial intelligence models from scratch, developed by [CorvusSoftware](https://github.com/CorvusSoftware).

## Purpose

CorvusAI aims to provide a coherent foundation for defining model architectures, preparing data, training randomly initialized parameters, evaluating learning outcomes and running the resulting models.

The project is designed for local experimentation, reproducible research and gradual expansion to more advanced architectures. Its first reference model will be a causal language model.

## Principles

- Build models without requiring pretrained weights or external AI inference services.
- Separate model architecture, data, training, evaluation and inference.
- Use explicit contracts, meaningful names and focused components.
- Keep a CPU reference path and introduce hardware acceleration where supported.
- Prefer proven numerical libraries over unnecessary reimplementation.
- Add native components only when a measured or documented need justifies them.
- Value correctness, reproducibility, maintainability and measured performance.

## Repository

| Path | Purpose |
| --- | --- |
| `src/` | Python library and model lifecycle |
| `configs/` | Reproducible experiment configurations |
| `docs/` | Architecture, decisions and verified guides |
| `examples/` | Small, runnable examples |
| `tests/` | Automated correctness and integration checks |
| `benchmarks/` | Performance and resource measurements |
| `crates/` | Rust components when justified |
| `native/` | Native C++ extensions when justified |
| `kernels/` | Specialized GPU kernels when justified |

## Project governance

- [AGENTS.md](AGENTS.md): mandatory engineering and repository conventions.
- [ROADMAP.md](ROADMAP.md): development phases, scope and acceptance criteria.

This README is the stable project charter. Implementation status, detailed usage and changing technical decisions belong in the roadmap and documentation. Changes to this charter require explicit maintainer approval.

The objectives above describe the intended framework, not a claim that its capabilities are already implemented.
