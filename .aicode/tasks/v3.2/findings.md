# Findings

V3.1 CI #228 passed 252 tests and pilot #1 scored 0/16 in all three phases.
Selection is heuristic, not evidence of model competence. Keep full hashes,
explicit range metadata, actual serialized token counts and unchanged permissions.
No automatic note truncation; no context expansion outside approved files.

CI #229: Ruff flagged closures over loop-local lines, path_terms and path.
Move chunk construction into a per-file helper; scoring and selection unchanged.
Use itertools.pairwise for adjacent-range assertion. Pytest was not reached.
