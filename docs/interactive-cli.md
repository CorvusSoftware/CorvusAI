# CorvusCode V3.5 — Interactive CLI

Start a local terminal session with an explicitly approved file scope:

```sh
corvuscode interactive --repo . --file src/corvusai/agent.py
```

This mode needs no checkpoint. Use /inspect and /scope to explore the
selected files. With a trusted local BPE checkpoint and tokenizer:

```sh
corvuscode interactive --repo . --file data/sample.py --checkpoint checkpoints/sft/best.pt --tokenizer checkpoints/tokenizer.json --max-new-tokens 64 --select-context
```

The model is loaded once per session. Plain text asks a standalone question.
Use /follow QUESTION to explicitly include the last question and untrusted
answer. Only the last successful turn is retained in RAM; no hidden transcript
or automatic context history is created. Follow-up text must fit both the
1,000-character goal limit and the model's real token budget. /clear discards
that turn. Existing strict whole-file behavior remains the default; choose
--select-context or /mode select to enable ranked source ranges.

| Command | Operation |
| --- | --- |
| /help | List available commands |
| /scope | Show selected files and settings |
| /inspect GOAL | Read-only inspection |
| /context GOAL | Preview exact instruction and token count |
| /ask QUESTION | Local model advice |
| /follow QUESTION | Include last successful turn explicitly |
| /mode strict or /mode select | Switch context selection |
| /clear | Discard last turn |
| /task | Retrieve selected task and notes |
| /remember ID NOTE | Preview and confirm a new observation |
| /quit | Exit |

## Persistent task notes

Initialize and create a task through the existing memory CLI first, using
a private local directory that already exists:

```sh
corvuscode memory init --repo . --store .corvus-memory/project.json
corvuscode memory put --repo . --store .corvus-memory/project.json --id task-a --kind task --state active --summary "Review addition"
corvuscode interactive --repo . --file data/sample.py --store .corvus-memory/project.json --task-id task-a
```

Use /remember note-a Preserve the existing API. The terminal displays the
exact note and requests the literal confirmation SAVE. Declining, EOF or
interruption does not write a note. Existing note IDs cannot be replaced
through this interface. Notes are user-written, not automatically copied
from model output. /task retrieves up to five recent linked notes, also
available in later sessions. The full transcript and model responses are not
persisted. Use the existing memory commands for explicit update or removal.
Do not store secrets or private source dumps; the existing heuristic filter
is incomplete. Memory is unencrypted and assumes one trusted local writer.

## Trust boundaries

The file scope is fixed at startup; each inspection or inference reuses the
existing bounded capture checks. Model output, source text and memory are
untrusted data, not permissions or commands. Responses are shown as
ASCII-escaped JSON to avoid emitting terminal control sequences. No shell,
dynamic command dispatch, edits, test execution, or automatic retries are
available in this session. Use the separate approved edit/execute/loop CLI
for reviewed changes and test runs. No automatic storage or network calls.

This is an experimental interface; previous-turn context has not been
trained as a general conversational model. The short contextual model
pilot has not demonstrated successful coding tasks. Review all advice.
