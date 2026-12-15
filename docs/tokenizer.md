# CorvusBrain V0.3: from-scratch byte BPE

The tokenizer starts with 256 byte tokens and learns deterministic pair merges
from local Python files. It uses no pretrained vocabulary or external model.

```powershell
.\.venv\Scripts\python.exe -m corvusai.training.prepare --input data --licenses data-licenses.json --output checkpoints/dataset-manifest.json
.\.venv\Scripts\python.exe -m corvusai.tokenization.bpe --input data --manifest checkpoints/dataset-manifest.json --output checkpoints/tokenizer.json --merges 256
.\.venv\Scripts\python.exe -m corvusai.tokenization.benchmark --tokenizer checkpoints/tokenizer.json --input data
```

Default dataset preparation requires at least two accepted unique nonempty `.py` files; select additional formats explicitly with `--formats`.
The manifest records paths, declared licenses and SHA-256 hashes, and removes
exact and simple token-equivalent duplicates. With V1.3, `--manifest` validates
both splits and learns BPE merges from the training split only; see
[Dataset guide](dataset.md) for repository grouping and integrity checks.
The benchmark command above is a compression/roundtrip inspection of the
specified directory, not a held-out model quality evaluation.

The BPE training pipeline supports the learned vocabulary in its checkpoints;
see [BPE integration](bpe-training.md). Keep third-party data out of Git
until its usage rights have been reviewed.

The simple reference implementation is intentionally not optimized for
multi-gigabyte corpora.

The core CLI also accepts an explicitly selected single corpus file for BPE
learning (including ordinary text). Unmanifested directory discovery remains Python-only; verified V4 manifests
support TXT, Markdown, JSONL text records and Python. Use training data only; see [Build your own AI](build-your-ai.md).

