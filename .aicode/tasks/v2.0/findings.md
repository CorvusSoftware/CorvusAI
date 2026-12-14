# Findings

V1.6 CI #222 passed 151 tests. The old agent.py already offers read-only
search and diff preview. Add a separate runtime with operator-controlled
allowlist; do not extend the older interface to execute model plans.
Stable local checkout required; no hostile concurrent filesystem guarantee.
Small SFT checkpoints do not establish reliable JSON tool planning.
