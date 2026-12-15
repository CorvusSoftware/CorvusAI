# CorvusAgent V2.3 — Memory Engine

Local, explicit task and knowledge memory, separate from model weights and
the developer-facing .aicode project notes. No automatic ingestion of
source files, tool observations, conversations or logs. All records are
operator-reviewed assertions, not independently authenticated evidence.

## Initialize

Create a private local directory first (for example .corvus-memory, which
is ignored by Git), then initialize a new store:

```sh
python -m corvusai.agent_memory init --repo . --store .corvus-memory/project.json
```

The store is bound to the resolved checkout path, not a remote Git identity.
Moving or copying the checkout requires an explicit migration, not supported
by this initial version. Initialization never overwrites an existing file.

## Remember and resume

```sh
python -m corvusai.agent_memory put --repo . --store .corvus-memory/project.json --id tokenizer --kind task --state active --summary "Review tokenizer compatibility"
python -m corvusai.agent_memory put --repo . --store .corvus-memory/project.json --id tokenizer-decision --kind decision --task-id tokenizer --summary "Retain byte vocabulary compatibility" --evidence "docs/tokenizer.md"
python -m corvusai.agent_memory resume --repo . --store .corvus-memory/project.json --id tokenizer
python -m corvusai.agent_memory search --repo . --store .corvus-memory/project.json --query tokenizer
```

Kinds: task, decision, lesson, observation, verification. Tasks have states
planned, active, blocked or done. Other records may link to an existing task.
Putting the same ID replaces that record explicitly and increments the
store revision; its kind cannot change. Search is literal and case-insensitive,
ordered by most recent revision. Resume returns the task plus its latest
linked notes. Use --limit (1 to 50) to bound results.

The evidence field is a short human-supplied reference, not a path read or
an automatically verified claim. A done state is not a Quality Gate verdict.
A memory entry never grants permissions or executes a tool.

## Remove

```sh
python -m corvusai.agent_memory forget --repo . --store .corvus-memory/project.json --id tokenizer-decision
```

Removing a task with linked notes is rejected. Forget removes the current
record, not copies in backups or other files.

## Boundaries

The JSON store permits up to 500 records and 2 MiB. Summaries are limited
to 2,000 characters, evidence to 500. A small high-confidence secret pattern
filter rejects some common credential patterns; it is not complete. Do not
store secrets, personal data or raw source/log dumps. The operator controls
the store path; use a trusted private directory. The store is not encrypted.
New files use restrictive permissions on POSIX; Windows permissions depend
on the local filesystem and ACLs.

Updates stage a new file beside the old one and check the prior bytes before
atomic replacement. Ordinary failures preserve the old store. This is a
single-writer design, not a race-proof transactional database or hostile
filesystem sandbox. No automatic consolidation, vector embeddings,
model-controlled writes or cross-project retrieval are provided.
