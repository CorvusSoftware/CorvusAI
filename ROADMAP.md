# CorvusAI Roadmap

The roadmap tracks verified implementation milestones. It is not a release schedule or a promise of capabilities. Each phase has a gate that must be satisfied before expansion.

## Phase 0: Repository foundation

- [x] Define the stable project charter in README.md.
- [x] Establish engineering instructions and directory ownership in AGENTS.md.
- [x] Establish this ordered roadmap and reserve the agreed directory skeleton with .gitkeep files.
- [x] Keep implementation directories free of speculative code.

Gate: all documented paths exist, no implementation files are introduced, and project-authored text follows the naming and punctuation rules.

## Phase 1: Technical foundation

- [x] Record decisions for Python and PyTorch versions, dependency policy, model artifact format, supported platforms and licensing.
- [x] Add a minimal package configuration and development tooling with repeatable installation.
- [x] Define typed runtime configuration and diagnostics contracts. Model, data and training contracts belong to their respective implementation phases; do not introduce unused interfaces.
- [x] Establish a CPU reference path, descriptive errors and validated configuration.
- [x] Establish formatting, linting, type checking and unit test commands.
- [x] Implement the runtime doctor and configuration validation CLI.
- [x] Verify the complete CPU CI matrix on Linux, Windows and macOS.

Gate: a clean environment can install the package, import its public entry point and run verified tests. Unsupported device and invalid configuration cases fail clearly.

## Phase 2: Data and tokenization

- [x] Implement a minimal ingestion format and explicit data provenance.
- [x] Validate, normalize and split source data with deterministic seeds.
- [x] Train a tokenizer on the training split only; implement encoding, decoding and vocabulary persistence.
- [x] Produce correctly shaped batches with explicit targets and masks for the first language modeling objective.

Gate: a small original licensed corpus yields reproducible splits and batches; tokenizer persistence round trips; malformed inputs are rejected; held-out data does not leak into training. Verified by 118 local tests and the Linux, Windows and macOS CPU CI matrix.

## Phase 3: Reference model

- [x] Define a configurable causal Transformer with randomly initialized parameters.
- [x] Implement embeddings, masking, positional representation, attention, normalization and feed-forward components.
- [x] Evaluate RoPE, RMSNorm, SwiGLU, GQA and efficient attention as explicit configuration or design decisions, not redundant parallel modules.
- [x] Establish numerical, gradient and shape tests and a parameter-count check.

Gate: the model produces finite logits and gradients with correct shapes and causal masking on CPU. No pretrained weights are required. Verified by 194 local tests, including integration with the Phase 2 corpus, tokenizer and batch pipeline, plus an installed wheel CLI probe. The default configuration has 11405568 unique parameters.

## Phase 4: Training and checkpoints

- [x] Implement the minimal supervised next-token training loop and optimization.
- [x] Implement held-out evaluation, metrics and structured run metadata.
- [x] Add versioned checkpoint saving, loading and training resume with relevant model, optimizer and random state.
- [x] Verify deterministic behavior where supported and document numerical tolerances.

Gate: a tiny reproducible training run reduces loss on a controlled fixture, updates parameters, records held-out loss and resumes from a verified checkpoint. Verified by a 40-update controlled CPU loss reduction (5.547433 to 1.043792), exact 40 versus 20+20 resumed state equality on the shipped corpus, and an installed-wheel training, resume and evaluation probe. This validates mechanics, not general intelligence.

## Phase 5: Inference and end-to-end use

- [x] Implement validated model restoration and autoregressive generation.
- [x] Implement deterministic greedy decoding first, then justified sampling modes.
- [x] Introduce KV cache only with a reference-equivalence test.
- [x] Document a complete local procedure and runnable minimal example.

Gate: a fresh CPU run prepares data, trains a new model, saves and reloads a checkpoint and generates output through public APIs without an external AI service. Verified by 303 CPU tests, including the complete local pipeline, and an installed-wheel generation probe with identical full and streaming output (14 tokens, 42 UTF-8 bytes). The cache has numerical parity tests against the uncached reference. This verifies generation mechanics, not language quality or performance.

## Phase 6: Performance and portability

- [ ] Establish benchmarks for training throughput, inference latency and memory use.
- [ ] Validate GPU acceleration, mixed precision and compilation on available supported hardware.
- [ ] Add Rust, C++ or specialized GPU kernels only when profiling or documented operational requirements justify implementation.
- [ ] Evaluate distributed training, quantization and export formats with independent correctness gates where needed.

Gate: each optimization has a reproducible baseline, measured improvement for its target workload, reference-parity tests and a documented support matrix. Do not promise performance on untested hardware.

## Phase 7: Architecture expansion

- [ ] Review the need for additional model architectures or modalities using completed reference workflows.
- [ ] Evaluate mixture-of-experts, state-space or multimodal models as separate approved proposals.
- [ ] Extend contracts only when an actual second implementation establishes a need.

Gate: each expansion has a concrete use case, data and evaluation design, verified implementation and no unnecessary duplication of the reference pipeline.

## Scope exclusions until justified

- Full custom tensor and automatic differentiation engine.
- External AI agents, chat interfaces, hosted services or commercial products.
- Large pretrained weight distributions, unreviewed datasets and unsupported performance claims.
- Empty interfaces, fake implementations and features introduced solely to make the repository larger.
