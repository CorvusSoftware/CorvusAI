# CorvusBrain arithmetic demo

This is a small, CPU-only demonstration of training CorvusBrain from random
initialization. It learns to complete the return expression of a two-argument
Python function from its docstring: addition, subtraction, or multiplication.
It uses no pretrained weights, hosted API, or third-party training corpus.

## Reproduce

From the repository root, with the project installed:

```sh
python examples/arithmetic_demo.py --output checkpoints/arithmetic-demo
```

The example requires a new or empty output directory. It creates its own
synthetic training and validation files, trains a tokenizer on the training
split only, and trains the modern Transformer for 600 optimizer steps on one
CPU thread. It selects `best.pt` by validation loss, then writes a held-out
report to `checkpoints/arithmetic-demo/report.json`. All generated artifacts
stay local and should not be committed.

## Reference result

A CPU reference run with seed 42 and PyTorch 2.15.0+cpu used 156,992 parameters,
72 training examples and 18 validation examples. Its held-out results were:

| Operation | Exact arithmetic expression |
| --- | ---: |
| Addition | 8/8 |
| Subtraction | 8/8 |
| Multiplication | 8/8 |
| Total | 24/24 |

One observed test completion, with the supplied prefix ending after `return a `:

```python
def example_749(a, b):
    """Add the two arguments."""
    return a + b
```

The three splits use disjoint function names but share the same docstring
templates and variable names. For each held-out prompt the example samples
one completion, stops the scored text at the first newline, and checks its
syntax tree for exactly `a <expected operator> b`. It never executes generated
code. The result demonstrates this **template-completion** task, not free-form
Python generation, novel instruction following, or general coding ability.
Exact results and timing may vary with the hardware and PyTorch version.
