# Build your own AI from scratch

This framework currently supports configurable causal language models. You
can initialize all neural weights randomly, learn a tokenizer from your own
data, train on CPU or CUDA, validate and generate locally. No pretrained
model, agent or hosted inference service is required. PyTorch supplies
tensor operations and automatic differentiation.

## First plain-text experiment

Install the project in a Python 3.11+ virtual environment:

```sh
python -m pip install -e .
corvusai --help
```

From the repository root, create a fresh tokenizer from the original sample
training text. Never include validation or test text when learning a tokenizer.

```sh
corvusai tokenizer --input examples/text/train.txt --output checkpoints/my-ai/tokenizer.json --merges 16
corvusai train --corpus examples/text/train.txt --validation-corpus examples/text/validation.txt --tokenizer checkpoints/my-ai/tokenizer.json --output checkpoints/my-ai/model --architecture modern --width 32 --heads 4 --kv-heads 2 --layers 1 --context-length 32 --steps 20 --eval-every 5 --device cpu
corvusai generate --checkpoint checkpoints/my-ai/model/best.pt --tokenizer checkpoints/my-ai/tokenizer.json --prompt "The river" --max-new-tokens 32 --device cpu
```

Use a new output directory for each independent run. The two example files
are original demonstration data distributed under the repository license.
They are far too small for useful natural-language intelligence. The
training command measures validation loss and writes local checkpoints;
generation is not a test of general intelligence.

## Reuse a project recipe

Instead of repeating flags, use a versioned TOML file to define your
training and validation text, tokenizer, architecture and training settings:

```sh
corvusai project validate --config examples/text/project.toml
corvusai project train --config examples/text/project.toml --output checkpoints/recipe-demo
```

See [Project recipes](project-recipes.md) for all settings, the generated
run record, validation and limitations. The existing commands below remain
available independently.

## Customize your model

Select the modern Transformer to adjust width, heads, layers, context length
and KV heads. Width must be divisible by the number of heads; modern attention
also requires heads divisible by KV heads and an even head dimension. The
legacy BPE trainer uses its original fixed width, head count and layer count;
its vocabulary and context length remain configurable. Tokenizer vocabulary size is derived from the
learned tokenizer. Set seed, steps, batch size and gradient accumulation
explicitly. Choose CPU or CUDA depending on your installed PyTorch build
and available hardware. See `corvusai train --help` and
[Training Engine](training-engine.md) for resume and precision settings.

Provide your own single training file and a different validation file
that contain enough tokens for the selected context length. Review data
rights, remove sensitive information and keep held-out material separate.
The single-file route does not establish licensing or semantic deduplication.
For multiple source files use a [verified dataset manifest](dataset.md),
including optional V4 TXT, Markdown, JSONL text records and Python support.
Both manifest and single-file recipes are supported. Streaming and custom
architecture registration remain planned.

## Other operations

- `corvusai prepare`: reviewed corpus manifests, with optional V4 formats.
- `corvusai tokenizer`: train BPE from the training split or a local file.
- `corvusai train-byte`: legacy raw byte pretraining.
- `corvusai instruction train`: response-only instruction learning; see
  [Instruction Engine](instruction-engine.md).
- `corvusai instruction evaluate`: held-out instruction exact match.
- `corvusai shell`: interactive local text completion.

All original Python module commands and checkpoint formats remain available.
The experimental [GGUF exporter](arithmetic-demo.md#portable-gguf-variant)
currently requires a modern checkpoint and merge-free 256-byte tokenizer;
it does not export the learned-BPE model above. Broad export and
quantization support are future work. Keep checkpoints and raw corpora
local; load only trusted checkpoints and never execute generated code.


