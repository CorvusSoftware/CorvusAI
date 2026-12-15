# Findings

V3.3 CI #232 passed 282 tests plus 1 skipped; Docker pilot #2 passed 20 tests.
Keep edit and run independent; loop only prepares and checks artifacts. Reports
are not authenticated. Reject scope changes and unexpected selected file changes.
No automatic generated code execution, retry or memory write.

CI #233 failed Ruff TRY004 and I001 before pytest. Docker pilot #3 and
contextual pilot #5 succeeded. Preserve missing-evidence ValueError; reject
non-string JUnit with TypeError and test it. Format CLI imports per Ruff.
