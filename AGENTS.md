# CorvusAI Engineering Instructions

<!-- CorvusSoftware:START -->

## 1. Mission and scope

CorvusAI is a framework for building AI models from randomly initialized parameters using user-controlled data. It must not depend on pretrained weights or external AI inference services for its core workflow.

The initial reference architecture is a causal Transformer. Broader architectures and modalities require a separate validated scope. Python with PyTorch is the initial computational approach, subject to recorded architecture decisions. CPU is the reference execution path. GPU acceleration and native components must be validated on supported hardware.

## 2. Mandatory rules

- Write concrete, working code for an accepted requirement. Do not generate speculative features, placeholder implementations, fake metrics, unused abstractions, unnecessary wrappers or duplicated logic.
- Every directory has one documented domain responsibility. Every source file has a clear responsibility and meaningful name.
- Do not use long dashes (Unicode U+2013 or U+2014) in project-authored code, comments, documentation, messages or generated texts. Use ASCII hyphens or suitable punctuation. Do not corrupt externally supplied data merely to satisfy this authoring rule.
- Keep README.md frozen as the project charter. Change it only after explicit maintainer approval. Put changing information in ROADMAP.md, docs or release notes.
- Start from the smallest implementation that meets verified acceptance criteria. Refactor when actual duplication or complexity warrants it, not in anticipation of hypothetical features.
- Do not introduce a dependency, language, toolchain, format or public API without a clear justification. Record consequential decisions in docs/decisions.
- Do not claim that a component is implemented, portable, secure, faster or production-ready without appropriate evidence.
- Keep secrets, private data, large datasets, model weights, checkpoints and local build artifacts out of Git. Do not download datasets or models without reviewing source, license and intended use.
- Do not modify unrelated files, repository settings or other repositories. Preserve user changes and do not rewrite history without explicit authorization.

## 3. Directory ownership

The initial skeleton is deliberately empty. Each directory is reserved for its documented responsibility only.

| Directory | Responsibility |
| --- | --- |
| `.github/` | GitHub repository automation. |
| `.github/workflows/` | Automated quality checks and platform verification. |
| `src/` | Python source root. |
| `src/corvusai/` | Public Python package and composition of the framework. |
| `src/corvusai/cli/` | Command parsing and presentation of public runtime, data, model inspection, training, resume, evaluation and generation operations. |
| `src/corvusai/core/` | Shared domain contracts, typed configuration primitives and errors. |
| `src/corvusai/runtime/` | Device selection, precision policy and backend execution capabilities. |
| `src/corvusai/data/` | Data pipeline contracts and coordination. |
| `src/corvusai/data/ingestion/` | Read supported source formats and track provenance. |
| `src/corvusai/data/preprocessing/` | Normalize, validate and transform input records. |
| `src/corvusai/data/datasets/` | Dataset splits, sampling, batches and reproducible loading. |
| `src/corvusai/tokenization/` | Tokenizer training, encoding, decoding and vocabulary serialization. |
| `src/corvusai/models/` | Model interfaces, configuration and architecture composition. |
| `src/corvusai/models/components/` | Reusable neural network components with explicit tensor contracts. |
| `src/corvusai/models/transformer/` | Reference causal Transformer architecture. |
| `src/corvusai/training/` | Training loop, optimization, scheduling and training state. |
| `src/corvusai/evaluation/` | Metrics, held-out evaluation and model behavior reports. |
| `src/corvusai/inference/` | Model execution, generation, sampling and inference state. |
| `src/corvusai/checkpoints/` | Versioned checkpoint format, persistence and restoration. |
| `configs/` | Version-controlled experiment configurations without secrets. |
| `configs/models/` | Model architecture configuration examples. |
| `configs/training/` | Training configuration examples. |
| `docs/` | Technical and user documentation. |
| `docs/architecture/` | Architecture specifications and component contracts. |
| `docs/decisions/` | Accepted architecture decision records and their alternatives. |
| `docs/guides/` | Verified user and developer instructions. |
| `examples/` | Small, reproducible examples that use public APIs. |
| `tests/` | Automated verification. |
| `tests/unit/` | Isolated component correctness tests. |
| `tests/integration/` | Tests of component boundaries and real data flow. |
| `tests/end_to_end/` | Complete reproducible training, checkpoint and inference scenarios. |
| `benchmarks/` | Reproducible performance and resource measurements. |
| `crates/` | Reserved Rust workspace for justified native components. |
| `native/` | Reserved C++ extensions and native interoperability. |
| `kernels/` | Reserved specialized GPU kernels, including Triton or CUDA when justified. |

Only create a new directory when an accepted task requires it. Update this ownership map when an approved architectural change affects boundaries. The reserved native directories are not implemented backends. Remove .gitkeep from a directory when it contains a real tracked file, unless it is needed to preserve an intentionally empty subdirectory.

## 4. Dependency and interface rules

- Keep shared core contracts independent of the higher-level model lifecycle.
- Model code consumes tensors and explicitly declared configuration; it does not read datasets, manage training runs or perform checkpoint filesystem operations.
- Data and tokenization do not depend on training or inference.
- Training coordinates data, models and checkpointing; evaluation must not update parameters; inference must not train the model.
- Checkpoint persistence is separate from model logic. Define schema versions, compatibility and safe loading before exposing model artifacts.
- Runtime owns device and precision selection. Do not spread backend-specific branching across unrelated modules.
- Prefer typed, narrow interfaces. Introduce abstraction only when multiple actual implementations or a stable boundary require it.
- Python orchestrates lifecycle and reference computation. Rust may accelerate data or tokenization; C++ and GPU kernels may accelerate verified hot paths. Native implementations must match reference behavior and include fallback or clear capability errors.
- Avoid circular dependencies, side effects at import time, hidden global state and duplicated responsibilities.

## 5. Naming and code conventions

- Use English for project-authored names, identifiers, comments, documentation and commits.
- Use descriptive lowercase snake_case for Python and Rust modules, directories and functions; PascalCase for types; UPPER_SNAKE_CASE for constants. Use conventional language-specific syntax where required.
- Prefer names such as checkpoint_loader.py, dataset_split.py and causal_attention.py over utils.py, misc.py, helpers.py or model_v2.py.
- Name test files after the behavior or module under verification, such as test_checkpoint_roundtrip.py.
- Do not encode version history, vague adjectives or sequence numbers into file names. Use versioned schemas for compatibility and Git for history.
- Keep files focused. Split by responsibility, not arbitrary line counts. Use comments for invariants, tradeoffs and non-obvious intent rather than restating the code.
- Handle invalid shapes, dtypes, devices, configurations and malformed inputs explicitly. Never silently swallow errors or silently change precision.

## 6. Implementation workflow

1. Read the applicable instructions, roadmap and relevant existing contracts.
2. Identify the specific user goal, scope, dependency direction and measurable acceptance criteria.
3. Propose a short plan for nontrivial changes; ask for clarification when key requirements are missing.
4. Implement the smallest complete change, with tests beside the corresponding functional scope.
5. Run targeted verification first, then relevant integration and regression checks.
6. Review naming, ownership, unnecessary code, error handling, security and compatibility.
7. Update ROADMAP.md or technical documentation only where the verified implementation changes status or behavior.
8. Report what changed, which checks ran, what failed or was not run and any remaining limitations.

Do not mark a roadmap phase complete without its acceptance criteria. Do not bypass failing tests or add false success indicators. If a change spans multiple languages, compile and test each affected component and its interface.

## 7. Verification standards

- Unit tests cover normal behavior, invalid inputs and edge cases for pure components.
- Integration tests verify real interfaces, shapes, serialization and error propagation across modules.
- End-to-end tests exercise a tiny deterministic CPU workflow from data to tokenizer, training, evaluation, checkpoint reload and inference.
- Training verification checks finite losses and gradients, updates to parameters, correct masking, held-out evaluation and reproducibility within documented numerical tolerances.
- Checkpoints verify exact or documented-tolerance round trips and resumed optimizer and random state where supported.
- Accelerator and native tests compare against the reference implementation and report unsupported or untested platforms.
- Benchmarks record hardware, software versions, workload, precision and baseline. Optimize only with evidence, and retain correctness checks.
- Establish actual build, lint, formatting and test commands when their tooling is introduced. Until then, do not claim these checks are available.

## 8. Roadmap discipline

ROADMAP.md is the ordered implementation plan. A phase depends on the acceptance gates of earlier phases. New scope requires an explicit roadmap decision, not a silent expansion. The next phase after the repository skeleton is the technical foundation, not a fully featured model or native engine.

<!-- CorvusSoftware:END -->
