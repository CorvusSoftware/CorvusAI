# Findings

V1.5 CI #221 passed 139 tests. Separate prompt and response tokenization
prevents BPE merges across the mask boundary. Existing BrainSession can load
modern SFT weights; no change to legacy inference or pretraining is needed.
Synthetic tasks share templates; exact match is not general instruction ability.
