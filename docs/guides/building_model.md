# Building the reference model

Install the locked dependencies from the repository root and inspect a fresh compact model:

```sh
uv sync --locked
uv run --locked corvusai model-info configs/models/transformer.toml
```

This reports the configuration, counts the actual unique parameters, and runs a finite CPU FP32 logits probe. The default 32768-token configuration has 11405568 parameters. The weights are random; the probe does not establish language competence.

Prepare and tokenize the original local corpus as described in preparing_data.md. A model used with that tokenizer must have a matching effective vocabulary size. The example corpus produces 370 tokens, not the target 32768. Copy the model TOML and set vocab_size to 370 to inspect it with the saved tokenizer:

```sh
uv run --locked corvusai model-info configs/models/local.toml --tokenizer artifacts/tokenizer.json
```

The optional tokenizer artifact is checked for a vocabulary size match. The local TOML must be created by the caller before running this example.

## Python API

```python
from torch.utils.data import DataLoader

from corvusai.data.datasets.batch_collator import BatchCollator
from corvusai.data.datasets.corpus_storage import load_corpus_split
from corvusai.data.datasets.language_modeling_dataset import LanguageModelingDataset
from corvusai.models.configuration import ModelConfig
from corvusai.models.transformer.causal_transformer import CausalTransformer
from corvusai.tokenization.tokenizer_storage import load_tokenizer

tokenizer = load_tokenizer("artifacts/tokenizer.json")
config = ModelConfig(vocab_size=tokenizer.vocabulary.size)
documents = load_corpus_split("artifacts/corpus", "train")
dataset = LanguageModelingDataset(documents, tokenizer, config.max_sequence_length)
loader = DataLoader(
    dataset,
    batch_size=1,
    collate_fn=BatchCollator(config.max_sequence_length),
)
batch = next(iter(loader))
model = CausalTransformer(config)
logits = model(batch["input_ids"], attention_mask=batch["attention_mask"])
assert logits.shape == (*batch["input_ids"].shape, config.vocab_size)
assert model.parameter_count() == config.expected_parameter_count()
assert model.lm_head.weight is model.token_embedding.weight
```

Input IDs must be long tensors on CPU and use the model's vocabulary. Validity masks must be boolean and agree with non-PAD positions. Only right padding is supported. Sequence length must not exceed the configured context. Logits are raw FP32 vocabulary scores; padded positions are zero.

The model has no training loop, checkpoint writer or generation API in this phase. Gradient tests use an external PyTorch loss without changing parameters.
