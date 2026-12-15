# Findings

V3.2 CI #230 passed 263 tests; pilot #3 passed. AGENTS.md forbids generated-code
execution. Only operator-reviewed source/tests may be executed. Docker is not
available locally; clone also fails DNS. Real Docker CI is necessary evidence.
Docker shares host kernel and daemon trust; no claim of hostile-code sandbox.
