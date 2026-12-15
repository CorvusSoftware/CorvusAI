# CorvusAgent V2.0 — read-only agent runtime

The existing `corvusai.agent` search and patch preview interface remains
unchanged. The new `corvusai.agent_runtime` module separates planning,
permission checks, tool execution and a structured session report.

## Deterministic inspection

From the repository root, explicitly select a small set of non-sensitive
source files:

```sh
python -m corvusai.agent_runtime plan --goal "Inspect model configuration" --query "ModernConfig" --file src/corvusai/models/modern.py > plan.json
python -m corvusai.agent_runtime run --repo . --plan plan.json --file src/corvusai/models/modern.py > agent-report.json
```

The plan command proposes a fixed inspection sequence, not a learned fix.
Review the plan before running it. The operator must independently specify
the approved files again at execution time. Only four tools are available:

| Tool | Arguments | Behavior |
| --- | --- | --- |
| list_files | none | List approved snapshot files |
| search | query | Case-insensitive literal search |
| read_file | path | Read an approved UTF-8 file from the snapshot |
| check_syntax | path | Parse a Python file with ast.parse; never execute |

All actions are validated before the snapshot is read. Unknown tools,
extra arguments, unapproved paths, hidden path components, symbolic links,
hard links and oversized/binary files are rejected. The limits are 12
files, 16 KiB per file, 32 actions and 20 search matches. Syntax validity
does not establish functional correctness. The report records the goal,
file hashes, tool arguments and observations. It is an explicit session
record, not autonomous cross-session memory. The CLI writes JSON to stdout;
redirection in the examples is performed by the operator.

## Experimental local model proposals

```sh
python -m corvusai.agent_runtime propose --goal "Inspect model configuration" --file src/corvusai/models/modern.py --checkpoint checkpoints/instruction-pilot/model/best.pt --tokenizer checkpoints/instruction-pilot/tokenizer.json
```

The model sees the goal and approved path names, not repository file
contents. Its single-turn output must be a JSON object with an actions
array. Every action is checked by the same validator. Invalid proposals
fail closed. The propose command never executes the plan; review and save
a valid proposal manually before using run. Current small checkpoints are
not trained for reliable tool planning, and their context can be shorter
than the planning prompt. No model planning success is claimed.

## Trust boundary

Use a trusted, stable local checkout. Do not select files containing
credentials or personal data. Path validation and bounded reads do not
provide a sandbox against concurrent filesystem changes, hostile mounts,
or every platform-specific filesystem feature. Reports contain selected
source text and should remain local. There are no network tools, arbitrary
shell commands, code execution, file writes, package installs or implicit
permission escalation in this runtime. Model-driven edits and isolated
test execution are separate future milestones requiring a reviewed design.

For a separate operator-approved single-file replacement workflow, see
[Editing Engine](agent-editing.md). It is not a tool in the read-only runtime.

For read-only comparison of source snapshots and externally produced test
reports, see [Verification Engine](agent-verification.md).
