# Generate text with a local model

Use the repository root with the locked Python environment. The bundled
original corpus and two-update training configuration verify mechanics only;
they do not produce a useful conversational model.

```sh
uv sync --locked
uv run --locked corvusai prepare-data configs/data.toml --output artifacts/demo-corpus
uv run --locked corvusai train-tokenizer configs/data.toml --corpus artifacts/demo-corpus --output artifacts/demo-tokenizer.json
uv run --locked corvusai train configs/training_smoke.toml --model configs/models/training_smoke.toml --corpus artifacts/demo-corpus --tokenizer artifacts/demo-tokenizer.json --output artifacts/demo-train
uv run --locked corvusai evaluate artifacts/demo-train/checkpoints/checkpoint_00000002 --corpus artifacts/demo-corpus --tokenizer artifacts/demo-tokenizer.json
uv run --locked corvusai generate configs/inference.toml --checkpoint artifacts/demo-train/checkpoints/checkpoint_00000002 --tokenizer artifacts/demo-tokenizer.json --prompt "a"
```

Append `--stream` to the final command to emit text incrementally. Standard
output contains only the generated continuation in UTF-8, without an added
newline. Stop reason and generated token count go to standard error.
Errors produce a nonzero exit status.

The same checkpoint can be used via Python:

```python
from corvusai.inference.configuration import load_inference_config
from corvusai.inference.inference_engine import InferenceEngine

config = load_inference_config("configs/inference.toml")
engine = InferenceEngine.from_checkpoint(
    "artifacts/demo-train/checkpoints/checkpoint_00000002",
    "artifacts/demo-tokenizer.json",
    config,
)
result = engine.generate("a")
print(result.text)
print(result.generated_tokens, result.stop_reason)

for chunk in engine.stream("a"):
    print(chunk.text, end="", flush=True)
```

A stream emits one chunk per generated token, possibly with empty text while
a multibyte character is incomplete, and one terminal chunk with
`token_id=None` and the stop reason. Use the terminal event to detect
successful completion. Full and streamed text use the same decoding policy.

Set `strategy = "sample"` in a local copy of the inference TOML to use
temperature, top-K and top-P sampling. Use `seed` for repeatable requests.
Set `use_kv_cache = false` for the full-prefix reference path.
The model's configured context length is an absolute limit, including BOS.
No optimizer, corpus or training state is required for generation.
