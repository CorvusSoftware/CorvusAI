# Reusable project recipes

A version 1 TOML recipe describes a local, from-scratch language model
experiment: its training and validation text or verified corpus manifest, learned byte BPE tokenizer,
reference neural architecture and training settings. It is an alternative
to passing all settings as command-line flags. No dependencies beyond the
existing framework and Python 3.11+ are added.

## Run the example

From the repository root, after installing CorvusAI:

```sh
corvusai project validate --config examples/text/project.toml
corvusai project train --config examples/text/project.toml --output checkpoints/recipe-demo
corvusai generate --checkpoint checkpoints/recipe-demo/model/best.pt --tokenizer checkpoints/recipe-demo/tokenizer.json --prompt "The river" --max-new-tokens 32 --device cpu
```

The [sample recipe](../examples/text/project.toml) uses original demonstration
data, a tiny modern Transformer and a CPU. It shows the full workflow, not
general intelligence or model quality.

## Define a new recipe

Copy the example and edit its settings, supplying your own disjoint
training and validation files. Paths in the recipe are relative to the
recipe file's directory (absolute paths are also accepted). Output paths
on the command line are relative to the working directory.

The top-level `version = 1` and all four tables are required. Unknown
keys, incorrect types and unsupported settings are rejected. Choose one
of the two data path pairs below; they are mutually exclusive.

| Table | Field | Default / accepted values |
| --- | --- | --- |
| data | train, validation | Nonempty paths to two separate UTF-8 files |
| data | root, manifest | Alternative: paths to a corpus directory and a verified V2/V3/V4 manifest |
| tokenizer | merges | 256, nonnegative maximum number of learned merges |
| model | architecture | modern; legacy also supported |
| model | context_length, width, heads, kv_heads, layers | 64, 128, 4, 2, 2 |
| training | steps, batch_size, seed | 20, 4, 42 |
| training | device, mixed_precision, amp_dtype | cpu, false, fp16; cuda and bf16 supported subject to device capability |
| training | eval_every, checkpoint_every | 1, 1 (positive; eval_every must not exceed steps) |
| training | gradient_accumulation | 1 |
| training | warmup_steps, decay_steps | 0, 0 (0 <= warmup_steps <= decay_steps) |
| training | activation_checkpointing | false; modern only |

The modern architecture validates divisibility of width/heads/KV heads
and requires an even head dimension. With `architecture = "legacy"`,
omit width, heads, kv_heads and layers; the legacy trainer uses its fixed
dimensions. Both architectures derive vocabulary size from the tokenizer.
The base optimizer learning rate is currently fixed by the BPE trainer.
Mixed precision requires CUDA; BF16 also requires mixed precision.
The seed is a nonnegative signed 64-bit integer.

For explicit train/validation files, identical paths or file contents are
rejected, and both files must have more BPE tokens than the context length.
Alternatively use the verified manifest mode:

```toml
[data]
root = "corpus"
manifest = "dataset-manifest.json"
```

Prepare the manifest with `corvusai prepare`; see the working
[mixed-format example](dataset.md#v4--reviewed-mixed-format-datasets).
BPE learns only from the verified training split. Each split needs at least
one document longer than the context; shorter documents still contribute
to tokenizer learning in the training split but are skipped by the model
trainer. Review data rights and remove sensitive information before use;
this is not a license audit or semantic deduplication.

## Validation and run artifacts

`validate` reads the explicit files or verifies both manifest splits and learns the tokenizer in memory to check
the corpus and model settings without creating files or allocating a neural
model. It does not check CUDA availability, GPU memory, or model quality.
Both validation and training load data in memory; use modest corpora and
merge counts. Keep the recipe and corpus files stable throughout the run.

`train` repeats validation and requires a **new output directory** (not
even a pre-existing empty directory), then writes:

- `tokenizer.json`: the newly learned tokenizer.
- `run.json`: recipe version, resolved settings, local paths, input sizes,
  token counts and SHA-256 fingerprints of the recipe, corpora and tokenizer.
  In manifest mode it records the verified manifest hash and split-level
  document/token/byte totals, including eligible document counts.
- `model/latest.pt`, `model/best.pt` and `model/metrics.jsonl`: the ordinary
  BPE trainer's checkpoints and training/validation metrics.

`run.json` is a run record, not another input recipe or a guarantee of
successful completion. A failed/interrupted run can leave partial output.
Use a fresh output directory to start again. To resume an existing trusted
checkpoint, use the existing `corvusai train --resume` command with matching
settings; recipes do not automate resume. Keep local metadata (including
absolute file paths), datasets and checkpoints out of Git.

Architecture plugins, streaming and distributed training are separate roadmap items.

