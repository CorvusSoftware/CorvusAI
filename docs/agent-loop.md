# CorvusAgent V3.4 — operator-led correction loop

The loop uses local JSON artifacts to resume a single-file correction across
CLI invocations. It never writes source, runs tests, dispatches model output
or records memory itself. All effects remain separate operator commands.
Use a trusted stable checkout, reviewed source and tests, and trusted local
Docker image. Never execute generated code.

Example for main.py and test_main.py (substitute the actual local image ID).
Keep artifacts in a private directory outside the tracked source tree.
Repeat the same explicit scope on every command.

```sh
corvuscode loop start --repo . --file main.py --file test_main.py --target main.py --goal "Fix addition" --test test_main.py --image sha256:YOUR_IMAGE_ID > session.json
corvuscode execute preview --repo . --file main.py --file test_main.py --test test_main.py --image sha256:YOUR_IMAGE_ID > baseline-preview.json
```

The baseline preview must match session.json's baseline. Review the
source, tests, image and plan. Run with the separately reviewed digest:

```sh
corvuscode execute run --repo . --file main.py --file test_main.py --test test_main.py --image sha256:YOUR_IMAGE_ID --preview baseline-preview.json --approve BASELINE_DIGEST > baseline-result.json
```

A baseline with failing tests is allowed if the run produced consistent
JUnit evidence (exit 1). A missing or malformed report, infrastructure
failure or inconsistent outcome is rejected. Prepare replacement.py
manually. Advice from CorvusBrain is optional, untrusted and never
automatically converted into an edit or executed.

```sh
corvuscode loop propose --repo . --file main.py --file test_main.py --session session.json --baseline-result baseline-result.json --replacement replacement.py > edit-preview.json
corvuscode edit apply --repo . --file main.py --preview edit-preview.json --approve EDIT_DIGEST > edit-result.json
```

Review the full diff and replacement before apply. The next step checks
that only the designated target changed and that its bytes match the
proposal. Selected test files may not be the edit target.

```sh
corvuscode loop candidate --repo . --file main.py --file test_main.py --session session.json --baseline-result baseline-result.json --edit-preview edit-preview.json --edit-result edit-result.json > candidate-preview.json
corvuscode execute run --repo . --file main.py --file test_main.py --test test_main.py --image sha256:YOUR_IMAGE_ID --preview candidate-preview.json --approve CANDIDATE_DIGEST > candidate-result.json
corvuscode loop finish --repo . --file main.py --file test_main.py --session session.json --baseline-result baseline-result.json --edit-preview edit-preview.json --edit-result edit-result.json --candidate-result candidate-result.json > loop-result.json
```

Finish uses Verification Engine with the two JUnit reports and captured
source hashes. PASS, PARTIAL and BLOCKED exit with 0, 2 and 1 respectively.
A failing run may still produce an artifact; inspect the actual result.
No retry is automatic: review and start a fresh cycle against the current
checkout. After review, record a decision or verification using the existing
memory put command; no automatic memory writes.

The saved files are the resume state. They are operator-supplied and not
signed; hashes check consistency, not authenticity or actual approval.
The loop cannot certify who created a receipt or executed tests. The
existing edit and execution commands still enforce their own approvals.
The full project, dependency equivalence and test adequacy are not certified.
No concurrent checkout changes are supported. Only one selected non-test
file can change in a cycle. The operator must independently review results.

The execution isolation pilot also exercises this cycle using a reviewed
fixture with a failing baseline and passing candidate in real Docker.
