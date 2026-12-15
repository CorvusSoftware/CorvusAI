# Findings

V3.2 CI #230 passed 263 tests; pilot #3 passed. AGENTS.md forbids generated-code
execution. Only operator-reviewed source/tests may be executed. Docker is not
available locally; clone also fails DNS. Real Docker CI is necessary evidence.
Docker shares host kernel and daemon trust; no claim of hostile-code sandbox.

CI #231 failed before pytest on I001 in tests/test_agent_execution.py.
Execution isolation pilot #1 and contextual model pilot #4 both succeeded.
Correct import order only; production execution and isolation policy unchanged.
