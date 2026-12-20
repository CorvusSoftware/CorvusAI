# Train a new CorvusAI model

Use the local corpus prepared in Phase 2. First install the locked package and prepare the example corpus:

```sh
uv sync --locked
uv run --locked corvusai prepare-data configs/data.toml --output artifacts/corpus
uv run --locked corvusai train-tokenizer configs/data.toml --corpus artifacts/corpus --output artifacts/tokenizer.json
```

The example tokenizer has 370 effective tokens, so use the matching small smoke model for a quick two-step demonstration. Keep the CPU thread environment identical for every command in a run. Configure OMP_NUM_THREADS=1 and MKL_NUM_THREADS=1 if desired, consistently.

```sh
uv run --locked corvusai train configs/training_smoke.toml --model configs/models/training_smoke.toml --corpus artifacts/corpus --tokenizer artifacts/tokenizer.json --output artifacts/runs/first --until-step 1
uv run --locked corvusai resume artifacts/runs/first/checkpoints/checkpoint_00000001 --corpus artifacts/corpus --tokenizer artifacts/tokenizer.json --output artifacts/runs/resumed
uv run --locked corvusai evaluate artifacts/runs/resumed/checkpoints/checkpoint_00000002 --corpus artifacts/corpus --tokenizer artifacts/tokenizer.json
```

Every output directory must be new. The resumed segment has its own metrics log and records the originating checkpoint. The optional absolute --until-step stops at a complete update and writes a checkpoint without changing max_steps. Normal completion also writes one. The evaluate command reports validation loss, perplexity and token count. The test split is not consumed. On abrupt interruption resume from the last successfully published checkpoint.

For a new experiment use configs/training.toml and a copy of configs/models/transformer.toml with vocab_size matching the effective tokenizer size. The default 128-token training sequence fits the 512-token model context. All weights start random. The data loader holds tokenized samples in memory; the CPU reference is intended for small controlled runs, not a large streaming corpus.

## Python API

Construct TrainingConfig and CausalTransformer, load the corpus with the Phase 2 APIs, and pass the training dataset to Trainer(model, dataset, config). Trainer.run accepts an absolute until_step and optional on_step callback. Evaluation uses evaluation.evaluator.evaluate. Use checkpoints.checkpoint_writer.save_checkpoint at a complete update boundary and checkpoints.checkpoint_loader.load_checkpoint to reconstruct the model and optimizer, verify fingerprints, then call restore_rng before continuing with Trainer and its saved state. Do not mix multiple trainers in the same process RNG stream.

The smoke run demonstrates training, not a useful pretrained language model. Text generation and inference remain outside this phase.
