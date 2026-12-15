# Findings

User clarified that CorvusAI is a framework for creating one's own AI, not
primarily a coding assistant. Baseline CI #235 green (312 passed), Docker #5
34 passed; model pilot #7 0/16. Archive branch preserves 95f4030. Existing
single-file trainer accepts text; BPE CLI now also accepts a single file.
Verified manifests remain Python-only; application coupling of model pilot open.
