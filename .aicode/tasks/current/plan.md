# V2.1 Editing Engine

Risk: DEEP (filesystem mutation and explicit approval boundary).
Keep V2.0 read-only. Add separate single-file preview/apply CLI with exact
approval digest, stale-source check, bounded UTF-8 Python parsing and staged
atomic replace. P0: approval/target/diff tampering, stale content, path/link
restrictions, failure cleanup, preserved bytes/mode and no code execution.
P1: Ruff and full Pytest, independent security review.
