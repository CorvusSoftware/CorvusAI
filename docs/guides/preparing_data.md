# Preparing local data

Install locked dependencies from the repository root:

```sh
uv sync --locked
```

The example corpus in examples/corpus.jsonl consists of original project-authored multilingual sentences and is licensed under Apache-2.0. It is a small verification fixture, not a useful general model training corpus.

Prepare the corpus and train the tokenizer:

```sh
uv run --locked corvusai prepare-data configs/data.toml --output artifacts/corpus
uv run --locked corvusai train-tokenizer configs/data.toml --corpus artifacts/corpus --output artifacts/tokenizer.json
```

The example produces 18 training, 1 validation and 1 test document. The actual vocabulary may be smaller than the target. Commands refuse to overwrite existing outputs; choose a different output path for a new run.

The corpus directory includes train.jsonl, validation.jsonl, test.jsonl and manifest.json. Each record contains normalized text, its SHA-256 and source provenance. The training command reads and validates only train.jsonl against the manifest; held-out text is not used to learn merges.

## Python API

```python
from torch.utils.data import DataLoader

from corvusai.data.configuration import load_data_config
from corvusai.data.datasets.batch_collator import BatchCollator
from corvusai.data.datasets.corpus_storage import load_corpus_split
from corvusai.data.datasets.language_modeling_dataset import LanguageModelingDataset
from corvusai.tokenization.tokenizer_storage import load_tokenizer

config = load_data_config("configs/data.toml")
tokenizer = load_tokenizer("artifacts/tokenizer.json")
documents = load_corpus_split("artifacts/corpus", "train")
dataset = LanguageModelingDataset(documents, tokenizer, config.dataset.sequence_length)
loader = DataLoader(
    dataset,
    batch_size=config.dataset.batch_size,
    collate_fn=BatchCollator(config.dataset.sequence_length),
    shuffle=False,
)
batch = next(iter(loader))
assert batch["input_ids"].shape == batch["labels"].shape
assert batch["attention_mask"].shape == batch["input_ids"].shape

text = "Bonjour, 日本語 🙂"
assert tokenizer.decode(tokenizer.encode(text)) == text
```

The dataset produces shifted next-token labels, not a training loop. Attention masks mark real tokens; the future causal attention mask is separate. Use the same frozen tokenizer to encode validation and test documents.

For a custom corpus, edit a copy of configs/data.toml. Each explicitly declared source must be a local UTF-8 file with a unique ID, format and declared license. Duplicate JSON keys, malformed documents, duplicate document identities, blank content and invalid UTF-8 are rejected. At least three distinct normalized documents are needed.
