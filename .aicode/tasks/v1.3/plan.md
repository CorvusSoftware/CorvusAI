# V1.3 Data Engine

Risk: STANDARD (filesystem input boundary and training compatibility).
Implement optional repository-group splits and verified V2/V3 manifest consumption
for tokenizer and BPE training. Preserve raw corpus mode, validate both splits,
track manifest fingerprints on resume, add regression tests and documentation.
P0: integrity, path safety, split isolation, tokenizer training and CPU resume.
P1: existing regression suite and Ruff. Review the final diff and check GitHub CI.
