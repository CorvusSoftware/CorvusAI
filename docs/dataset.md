# Curated datasets for from-scratch models

This tool builds a **deterministic, filtered train/validation manifest**
from explicitly reviewed local files. By default it accepts Python files;
opt in to the V4 multiformat manifest described below. It does not download data.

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

## V4 — Reviewed mixed-format datasets

Use `--formats` to explicitly select lower-case file extensions (without
dots). This creates a versioned V4 manifest without changing the existing
Python-only V2/V3 format when the option is omitted.

| Format | Training document |
| --- | --- |
| `txt` | Complete UTF-8 text file |
| `md` | Complete UTF-8 Markdown file, including its markup |
| `py` | Complete UTF-8 Python source file; never executed |
| `jsonl` | One separate UTF-8 document per nonblank JSON line's `text` field |

For JSONL, each nonblank line must be a JSON object with a nonempty string
`text` field. Other fields are not used for training. Invalid JSON, duplicate
object keys, nonstandard numeric constants, invalid Unicode or NUL in text
reject the entire source file. Each virtual document is identified by its
relative filename and physical line number (for example
`notes.jsonl#L2`). All records from one file stay in the same split; sampled
training windows do not cross document boundaries.

V4 still requires a manually reviewed license declaration for each admitted
file. It records the raw source SHA-256, byte count and extracted document
count, verifies both splits before exposing data, applies heuristic secret
checks to both raw and decoded content, and filters exact or
whitespace-normalized duplicate documents across formats. Python files also
retain the token-equivalent duplicate check. If a file contains any
duplicate document, the whole file is excluded, deterministically in sorted
path order. The loader independently rejects duplicates even if an altered
manifest records the new raw source hashes. This is not semantic similarity
detection or a complete license/secret audit.

Without `--groups`, sources are split by file, not by individual JSONL
record or token count. Supply reviewed group IDs for source-level separation
when related files share a common origin. The V4 manifest records
`split_by` (`file` or `group`) and the selected formats.

### Reproduce a small mixed-format experiment

From the repository root, prepare the bundled original example (its license
declarations cover all four source files):

```sh
corvusai prepare --input examples/mixed/corpus --licenses examples/mixed/licenses.json --formats py txt md jsonl --output checkpoints/mixed-dataset.json
corvusai project validate --config examples/mixed/project.toml
corvusai project train --config examples/mixed/project.toml --output checkpoints/mixed-model
corvusai generate --checkpoint checkpoints/mixed-model/model/best.pt --tokenizer checkpoints/mixed-model/tokenizer.json --prompt "The " --max-new-tokens 16 --device cpu
```

The [recipe](../examples/mixed/project.toml) selects the corpus root and
manifest rather than two explicit files. The tokenizer learns only from
verified training documents. Training and validation use separate verified
splits. The run record and ordinary checkpoint contain the manifest hash.
Single-file recipes, previous manifests and checkpoint formats remain
compatible. See [Project recipes](project-recipes.md) for all settings.
The existing tokenizer and BPE trainer `--manifest` commands also accept V4.

Keep these files local, unchanged and in a trusted directory during
preparation, validation and training. The implementation is memory-based,
not intended for large streamed datasets. File- and group-level splitting
do not establish independent semantic or authorship provenance; review
near-duplicates and related sources yourself.

