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

## Portable GGUF variant

Train a **new** model with the merge-free byte tokenizer. This variant
includes unwrapped completions and single-user-turn ChatML prompts
in its training inputs, and uses a 160-token context. Existing BPE weights
with learned merges are deliberately rejected by the exporter.

```sh
python examples/arithmetic_demo.py --byte-tokenizer --steps 1200 --output checkpoints/arithmetic-gguf
python examples/export_byte_gguf.py --checkpoint checkpoints/arithmetic-gguf/model/best.pt --tokenizer checkpoints/arithmetic-gguf/tokenizer.json --output checkpoints/arithmetic-gguf/CorvusBrain-Arithmetic-F32.gguf
```

The exporter writes GGUF v3 with the Llama tensor layout and F32 weights.
Its GPT-2 byte vocabulary preserves CorvusBrain's raw byte IDs because
there are no merges to cross pre-tokenization boundaries. BOS and EOS are
not inserted automatically. Byte ID 0 is an end-of-generation fallback;
NUL is not part of this text demo. The file embeds its tokenizer, so the
separate tokenizer JSON is only needed to export the weights.

### Historical interoperability results on Linux

- On `llama.cpp` revision `b10903`, all 28 tested
  prefixes matched PyTorch's token IDs. With an F32 KV cache the maximum
  absolute difference in the next-token logits was about `1.12e-5`.
- In a historical test using an external GGUF client, its Dart file inspector
  accepted the generated file. On Linux its native bridge completed **24/24**
  raw prompts and **22/24**
  single-turn ChatML prompts correctly; the two chat misses were
  multiplications predicted as addition. These are first-line AST checks,
  not execution of model output.
- Android, multi-turn chat and CUDA were not tested. No particular model
  quality is implied outside this controlled task. The historical client is
  not required to train, export or use the GGUF model.

To try the `.gguf` with a compatible local inference runtime, use raw
completion or a single-user-turn ChatML prompt without a system message
or conversation history. Use a short input with this structure (no Markdown
fences needed):

```python
def example_749(a, b):
    """Add the two arguments."""
    return a
```

The desired completion starts with `+ b`, not a natural-language answer.
