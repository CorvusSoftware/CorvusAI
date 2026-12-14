# CorvusBrain V1.5 — Code Intelligence

This is a research pilot for Python integer return-expression completion.
It does not use pretrained weights or third-party datasets.

## Reproduce

From the repository root with the project installed:

```sh
python -m corvusai.training.code_pilot --output checkpoints/code-pilot --steps 300 --device cpu
```

Use a new or empty output directory. The pilot writes original synthetic
source files, an integrity-checked V2 manifest, a byte tokenizer, a randomly
initialized baseline, the trained checkpoints and report.json locally.
CUDA is optional; the default CLI uses one CPU thread. Start with --steps 1
for an integration smoke test.

## Data and measurement

Eight families cover addition, subtraction, multiplication, floor division,
remainder, lower bound, upper bound and absolute distance. There are 128
training examples, 32 validation examples and 32 test examples. Constants
and function identifiers are disjoint across the three splits. The test
tasks are stored outside the training corpus and never passed to the trainer.
The templates and task families are shared across splits, so this measures
limited generalization to new constants, not unseen programming problems.

The randomly initialized model and best held-out-loss checkpoint use identical
test prompts, seeds and generation parameters. The report includes exact
matches, supported expressions, correct tasks, per-family results, and
fingerprints of the manifest, benchmark, tokenizer and both checkpoints.
No minimum functional score is assumed or enforced by the smoke test.

## Restricted functional checks

The evaluator parses only the first generated return-expression line. It
interprets a small allowlist of integer operations, names (x only),
comparisons and conditional expressions using trusted Python operators.
It rejects calls, attributes, comprehensions, statements, unknown names,
exponentiation, oversized inputs and excessive integer magnitudes. Both
branches are checked before interpretation. Each task has eight finite
input/output cases including boundaries and negative numbers.

No generated source is executed, imported, or passed to eval, exec or a
subprocess. This is not a general sandbox, and does not establish semantic
equivalence beyond the tested cases or correctness of ignored trailing text.
General Python functional execution requires a separately reviewed isolation
design. The existing offline code-evaluation interface remains unchanged.

## Next experiments

Record actual baseline and trained scores before claiming improvement. Extend
the corpus with independently authored templates and held-out task families,
then scale to the V1.4 candidate model. Do not tune against the final test set;
create a fresh benchmark for subsequent research. No GPU or quality result
is asserted by the implementation itself.
