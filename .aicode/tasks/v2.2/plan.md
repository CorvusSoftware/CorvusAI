# V2.2 Verification Engine

Risk: STANDARD (bounded untrusted evidence parsing; no code execution).
Compare same-scope before/after snapshots and external JUnit reports; check
current hashes and compile Python without executing it. Distinguish missing
proof from failures and regressions. P0: malformed XML/DTD, count consistency,
missing/failed/skipped tests, stale snapshots, compilation and CLI exit status.
P1: Ruff and full Pytest; independent review.
