# CorvusAgent V2.2 — Verification Engine

A read-only evidence comparator for explicitly selected source files and
externally produced JUnit XML reports. It does not execute tests, generated
code, shell commands or network requests.

## Workflow

Use a trusted stable checkout. Select the same files at each stage.
Capture the baseline before changes, and capture the candidate after an
operator-approved edit (see [Editing Engine](agent-editing.md)).

```sh
python -m corvusai.agent_verify snapshot --repo . --file src/corvusai/agent.py > before.json
```

Obtain baseline JUnit XML from an independently trusted test environment
for the exact baseline state. For example, an operator running a reviewed
test suite in their own isolated environment may configure pytest with
`--junitxml=baseline.xml`. Never execute unreviewed generated code.

After the edit:

```sh
python -m corvusai.agent_verify snapshot --repo . --file src/corvusai/agent.py > after.json
```

Obtain candidate.xml from the same tests and equivalent environment for
the candidate state. Do not edit the checkout between snapshot and tests.
Then compare:

```sh
python -m corvusai.agent_verify verify --repo . --file src/corvusai/agent.py --baseline before.json --candidate after.json --baseline-junit baseline.xml --candidate-junit candidate.xml > verification.json
```

The report contains changed-file SHA-256 fingerprints, Python compilation
checks (without executing code), counts, missing/added tests, regressions
(previously passing tests that no longer pass), recovered tests, and hashes
of the supplied reports. It also checks that the current selected files
still match the candidate snapshot. Both snapshots must refer to the same
resolved checkout and the same approved file set.

## Evidence verdict

- PASS (exit 0): current scoped files match the candidate snapshot, Python
  compilation succeeds, both nonempty reports exist, every candidate test
  passes, and no baseline test is missing.
- BLOCKED (exit 1): stale candidate, compilation failure, candidate test
  failure/error, regression or missing baseline test.
- PARTIAL (exit 2): no known failure but a report is missing or candidate
  tests were skipped. Invalid inputs are rejected with an error.

This is a scoped evidence verdict, not the overall CorvusSoftware Quality
Gate or a proof of test provenance. Reports are supplied by the operator,
not authenticated or attested by this module. The operator must ensure
the reports actually came from the corresponding checkout states and
comparable environments. Files outside the approved scope, coverage, test
adequacy, security review and actual model capability remain unverified.

## Input boundaries

The same 12-file/16 KiB-per-file snapshot policy as the read-only agent
applies. JUnit input is bounded to 2 MiB and 10,000 testcases; UTF-8 XML
with DTDs/entities declarations, unsupported structures, inconsistent
declared counts, duplicate identities or ambiguous outcomes is rejected.
Test identity is the classname/name pair; compare like-for-like suites.
Standard pytest JUnit reports are supported; arbitrary nested or
namespaced XML formats are not. Traceback text and test stdout are not
included in the verification report.

The runtime provides no sandbox and does not launch pytest. A future
execution engine must use a separately reviewed isolation boundary.
