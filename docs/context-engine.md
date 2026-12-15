# CorvusCode V3.2 — Context Engine

The optional source selector works over the existing explicitly approved,
bounded file snapshot. It does not discover additional files, follow imports,
execute source, write to the checkout or change permissions.

Preview a selected context without loading a model:

```sh
corvuscode context --repo . --file src/corvusai/agent.py --goal "Explain search" --tokenizer checkpoints/tokenizer.json --context-length 512 --max-new-tokens 64
```

Generate advice using the same selection logic and the checkpoint's real context:

```sh
corvuscode ask --repo . --file src/corvusai/agent.py --goal "Explain search" --checkpoint checkpoints/modern/best.pt --tokenizer checkpoints/tokenizer.json --max-new-tokens 64 --select-context
```

Without --select-context, ask retains the existing strict whole-file behavior.

The selector recognizes top-level Python functions, async functions and classes
(including decorators) using AST parsing, then partitions uncovered lines into
windows. Non-Python or malformed Python sources use line windows. Oversized
definitions are split, and physical lines longer than 2,048 characters are
omitted. Ranking uses literal case-folded word overlap with the goal, weighted
toward symbol names and paths. It is deterministic, not semantic retrieval.
Up to 48 ranked ranges are considered and at most eight admitted. If positive
matches exist, zero-score ranges are not added; otherwise the fallback order
is path and line number. No range is silently cut to fit the budget.

Each trial uses the actual tokenizer on the complete serialized instruction
including optional task memory and role markers. The requested generation
budget is reserved. The command fails if the fixed context or all candidate
ranges exceed the available space. Task memory is never silently truncated.
The preview returns the exact instruction, prompt token count, source hashes
and selected ranges; the advice report identifies the same ranges. Snippets
use keys such as main.py:4-8, which identify a source path and inclusive
physical line numbers, not actual filesystem paths. Source hashes cover
all approved inputs, including omitted ranges.

The selected context may omit dependencies or important definitions and
can contain misleading text. It is not a complete source representation,
permission grant or proof of correctness. Review the context and answer.
Reserved role markers are still rejected, including in omitted files.
The synthetic V3.1 pilot retains the original strict prompt format; model
quality with selected ranges has not been established.
