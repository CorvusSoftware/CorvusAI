# CorvusCode V3.0 — integrated local CLI prototype

CorvusCode combines the existing CorvusAgent engines with optional local
CorvusBrain advice. It is an operator-led research interface, not an
autonomous coding agent or a demonstration of general model competence.

Install the repository as usual:

```sh
python -m pip install -e ".[dev]"
corvuscode --help
```

The same CLI is available as `python -m corvusai.corvuscode`. Existing
module entry points remain compatible. The package version is unchanged;
V3.0 is a research milestone.

## Inspect and request advice

```sh
corvuscode inspect --repo . --file src/corvusai/agent.py --goal "Inspect search" --query "query"
```

Select files explicitly with repeated --file options. Inspection combines
a deterministic plan, read-only observations and a compatible verification
snapshot in one JSON report. Use --store and --task-id together to attach
up to five existing reviewed task notes, without changing memory.

For a trusted local BPE checkpoint with a sufficient context window:

```sh
corvuscode ask --repo . --file data/sample.py --goal "Explain this function" --checkpoint checkpoints/modern/best.pt --tokenizer checkpoints/tokenizer.json --max-new-tokens 64
```

The model receives the selected source text, goal and optional reviewed
memory. The full formatted prompt plus generation budget must fit the
checkpoint context. Long contexts are rejected rather than silently
truncated. Reserved instruction markers inside context are rejected by
the existing instruction formatter. Small demonstration checkpoints may
not have sufficient context even for short requests. No model is downloaded
or trained automatically. Model responses are untrusted text, not plans,
permissions, edits, or verification results. No response is executed.
Source data and memory can contain misleading instructions; the prompt
is not an injection-proof isolation mechanism. The runtime exposes no
tools to the advice model.

## Operator-led workflow

The unified command delegates to the existing engines, preserving their
checks, options and verification exit codes:

| Command group | Operations |
| --- | --- |
| agent | plan, propose, run |
| edit | preview, apply |
| verify | snapshot, verify |
| memory | init, put, search, resume, forget |

For example, prepare a replacement file manually and keep artifacts
outside the tracked source tree:

```sh
corvuscode verify snapshot --repo . --file src/corvusai/agent.py > before.json
corvuscode edit preview --repo . --file src/corvusai/agent.py --replacement replacement.py > preview.json
```

Review the full replacement and diff, then explicitly pass the reviewed
digest to apply. Never permit the model to invoke this operation.

```sh
corvuscode edit apply --repo . --file src/corvusai/agent.py --preview preview.json --approve REVIEWED_SHA256
corvuscode verify snapshot --repo . --file src/corvusai/agent.py > after.json
corvuscode verify verify --repo . --file src/corvusai/agent.py --baseline before.json --candidate after.json --baseline-junit baseline.xml --candidate-junit candidate.xml
```

Obtain the two JUnit reports independently from the corresponding checkout
states and equivalent trusted test environments. The CLI never launches
tests. The verification verdict covers only the selected evidence, not
overall code quality or provenance. Use memory commands explicitly to
record reviewed decisions and resume work. See the individual engine
documentation for filesystem limits, permissions and trust boundaries.

## Remaining research

Train a sufficiently capable CorvusBrain with longer context and reviewed
data; measure advice and edit quality on held-out tasks. Independent security
review, authenticated test evidence, a sandboxed execution design and
multi-file editing remain open. No autonomous tool loop, production-readiness
or model quality claim is made by this integration.

For optional token-budgeted source selection and a model-free preview, see
[Context Engine](context-engine.md). Strict whole-file mode remains the default.

For a separate, operator-approved Docker workflow over reviewed test files, see
[Execution Engine](agent-execution.md). The advice model cannot invoke it.

For a resumable single-file correction cycle using independently approved
edits and runs, see [Agent Loop](agent-loop.md).

For a continuous local terminal session with explicit task notes, see
[Interactive CLI](interactive-cli.md).
