# Findings

Baseline: CI #219, 110 passed and Ruff passed. Each BPE step previously saved
a full checkpoint, and compute throughput excluded validation and serialization.
Cadence is an I/O setting; activation checkpointing and precision are checked
on resume. Existing model config and state dict remain unchanged.
No GPU benchmark is available in this session.
