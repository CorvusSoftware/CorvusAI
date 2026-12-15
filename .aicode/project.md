# CorvusAI

Python 3.11+, PyTorch, setuptools src layout, AGPL-3.0-only.
Mission: enable users to build and train their own AI models from scratch.
Current scope: configurable causal language models. CorvusBrain is the reference
architecture; CorvusAgent and CorvusCode are optional applications, secondary.
No pretrained weights or hosted inference APIs. IDE development suspended.
CI: install editable with dev extras; run ruff check . and python -m pytest -q.
Dataset preparation: training/prepare.py; manifest verification: training/manifest.py;
BPE: tokenization/bpe.py; pretraining: training/bpe_trainer.py.
V2 manifests split files; V3 manifests group by explicit repository ID.
Checkpoints and raw corpora stay local. Keep existing CLI and checkpoint compatibility.
V1.4 adds checkpoint cadence, modern activation checkpointing and CUDA BF16.
Defaults and checkpoint formats remain compatible; profile GPU on actual hardware.
V1.5 pilot: training/code_pilot.py and evaluation/restricted.py. Synthetic data,
fixed held-out constant ranges; never execute generated source. Functional
scores are limited to the supported integer-expression subset and finite tests.
V1.6 adds response-only SFT in training/instruction.py and a synthetic pilot.
SFT uses existing modern inference format, weights-only snapshots, explicit
prompt/answer token boundary, and fresh optimizer runs.
V2.0: agent_runtime.py validates bounded plans against operator-approved files.
No code execution or writes; model proposals are separate from execution.
V2.1: agent_edit.py previews one existing Python file and applies only with
an operator-supplied digest bound to target, bytes and mode. V2.0 stays read-only.
No code execution; stable trusted checkout required, not a race-proof sandbox.
V2.2: agent_verify.py compares scoped snapshots and operator-supplied JUnit.
No test execution or attestation; PASS is scoped, not the overall Quality Gate.
V2.3: agent_memory.py stores explicit reviewed notes and task state in a local
bounded JSON store, bound to checkout. No automatic ingestion or permissions.
V3.0: corvuscode.py combines inspection, optional bounded BPE advice and
explicit delegation to existing engines. Model responses never invoke tools.
V3.1: experiments/model_pilot.py combines verified pretraining and warm-start SFT,
using shared corvuscode.context_instruction and a 512/1024-token context.
Synthetic held-out expression-copy tasks are not general coding benchmarks.
training/model_pilot.py remains a compatibility entry point only.
V3.2: context_engine.py ranks nonoverlapping approved source ranges; optional
selection uses exact formatted prompt tokens and reserved generation budget.
Strict whole-file advice remains default; no additional reads or permissions.
V3.3: agent_execution.py previews and executes explicitly reviewed snapshots
via a fixed Docker pytest wrapper. No generated code execution or host fallback.
Local Linux daemon and trusted image required; security review remains open.
V3.4: agent_loop.py composes preview/evidence APIs without editing or execution;
resume from explicit artifacts, one non-test file change, independent approvals.
V3.5: interactive.py loads one optional local model per session, fixed file scope,
explicit single-turn follow-ups, terminal-safe JSON, confirmed task notes only.
No automatic transcript persistence or execution/edit commands in the REPL.

Foundation rework: primary corvusai CLI, explicit single-file BPE learning and
plain-text training example. Existing module CLIs/checkpoints preserved. General
architecture plugins remain open.
Project recipes: project.py accepts TOML v1, single disjoint UTF-8 files or verified
manifest root/path, learned BPE, existing modern or legacy BPE trainer; strict schema
and fresh output directories with run.json metadata. No checkpoint format changes.
V4 opt-in manifests select py/txt/md/jsonl, preserve raw source hashes; JSONL
text records are distinct documents. File or declared group splits; reject exact,
whitespace-normalized and Python token-equivalent duplicates before splitting
and again at verification. V2/V3 remain Python-only and compatible.


