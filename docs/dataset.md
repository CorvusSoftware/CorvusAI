# CorvusBrain V0.7 — Curated code datasets

This tool builds a **deterministic, filtered train/validation manifest**
from local Python files. It does not download or redistribute code.

## Review licenses first

Create a JSON file mapping **every approved relative file path** to its
manually reviewed SPDX license identifier:

```json
{
  "project_a/module.py": "MIT",
  "project_b/util.py": "Apache-2.0"
}
```

Only explicitly listed paths with allowlisted identifiers are admitted.
**A declared identifier is not proof of permission.** Verify the actual
license, attribution requirements, provenance, and suitability for training.
The policy is intentionally conservative and excludes unreviewed files.

## Build a manifest

```powershell
python -m corvusai.training.prepare --input data --licenses data-licenses.json --output checkpoints/dataset-manifest.json --validation-fraction 0.2
```

The JSON contains file paths relative to the source root, SHA-256 hashes,
byte counts, declared license identifiers, disjoint train/validation lists,
and aggregate rejection counts. Splits are deterministic by hashed file path.
Exact duplicates and simple token-equivalent near-duplicates are removed
**before** splitting.

Files are excluded for missing/disallowed license declarations, size bounds,
non-UTF-8 or binary data, and selected high-confidence secret patterns.
The manifest intentionally does not include rejected file contents.

## Limitations and security

- Secret filtering is heuristic, **not** a substitute for dedicated scanning
  and human review. Do not upload raw unreviewed corpora to GitHub.
- Near-duplicate detection ignores comments and whitespace, not semantic
  similarity; related files may still leak between train and validation.
- Without explicit repository groups, the V2 split remains file-level.
  License declarations do not establish legal compliance or permission.

## V1.3 — Data Engine

For a project-level split, provide a second JSON file mapping every accepted
relative Python path to its reviewed source repository ID, for example:

```json
{
  "project_a/module.py": "owner/project-a",
  "project_b/util.py": "owner/project-b"
}
```

```sh
python -m corvusai.training.prepare --input data --licenses data-licenses.json --groups data-groups.json --output checkpoints/dataset-manifest.json --validation-fraction 0.2
python -m corvusai.tokenization.bpe --input data --manifest checkpoints/dataset-manifest.json --output checkpoints/tokenizer.json --merges 256
python -m corvusai.training.bpe_trainer --corpus data --manifest checkpoints/dataset-manifest.json --tokenizer checkpoints/tokenizer.json --output checkpoints/modern --architecture modern --context-length 32 --steps 20 --eval-every 5
```

The optional groups file creates a V3 manifest. At least two groups must
remain after filtering; the validation fraction applies to the number of
groups, not the number of files or tokens. Group identities are operator
declarations, not inferred or authenticated provenance. Omitting groups
preserves the V2 format and file-level split.

Both consumers accept V2 and V3. They verify both splits, relative paths,
symlinks, declared licenses, byte counts, SHA-256, UTF-8, heuristic secrets,
duplicate and token-equivalent content, and V3 group separation. Only the
verified training bytes are passed to BPE learning. Training uses the
verified validation split automatically; do not combine this mode with
`--validation-corpus`. The explicit corpus root is authoritative; the
recorded root is informational, allowing the same corpus to be relocated.

Manifest training records the manifest file SHA-256 in checkpoints and
metrics; resume requires an identical manifest and corpus/tokenizer
fingerprints. Legacy directory/file training and old checkpoints remain
supported through the existing commands. Train a fresh tokenizer with the
same manifest: a preexisting tokenizer's training provenance is not
authenticated by the trainer.

This reference implementation holds the verified source bytes in memory
and is intended for small curated corpora. Do not modify the corpus during
verification or use a directory writable by untrusted processes. The
checks are not a complete secret scanner, license audit, semantic
deduplication system or defense against concurrent filesystem mutation.
