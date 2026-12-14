# CorvusBrain V1.4 — Training Engine

The BPE training engine retains the existing legacy and modern checkpoint
formats and default behavior. Optional controls reduce checkpoint I/O or
trade compute for activation memory. No CUDA speed or VRAM improvement is
claimed without a measured run on the target GPU.

## Checkpoint frequency

`--checkpoint-every N` writes latest.pt on the first step, every N steps,
the final requested step, and whenever held-out validation improves.
The default is 1. best.pt still tracks validation improvements.
Metrics are written every step; resume discards records beyond the saved
step. An interruption between saves may require repeating up to N-1 steps.
Use a dedicated output directory per experiment. Individual checkpoint files
are atomically replaced; latest.pt and best.pt are not a joint transaction.

## Activation memory and precision

`--activation-checkpointing` applies only to modern training with gradients,
recomputing Transformer block activations during backward. This can reduce
activation storage at the cost of extra compute. It does not change model
parameter names, config, or inference/cache behavior.

`--mixed-precision` retains CUDA FP16 autocast and gradient scaling.
Add `--amp-dtype bf16` only with mixed precision and a supported CUDA device.
BF16 autocast disables the FP16 gradient scaler. CPU retains FP32 by default.
Precision and activation checkpointing must match on resume; old checkpoints
default to their historical precision and no activation checkpointing.

## Candidate ~10M parameter experiment

Start with a verified V1.3 manifest and tokenizer trained from its train
split. Use a short pilot before increasing the training duration:

```sh
python -m corvusai.training.bpe_trainer --corpus data --manifest checkpoints/dataset-manifest.json --tokenizer checkpoints/tokenizer.json --output checkpoints/modern-tiny --architecture modern --width 320 --heads 8 --kv-heads 4 --layers 6 --context-length 256 --batch-size 1 --gradient-accumulation 8 --steps 20 --eval-every 10 --checkpoint-every 10 --device cuda --mixed-precision --activation-checkpointing
```

With a 512-token vocabulary the candidate has 9,547,840 parameters.
The exact count depends on vocabulary size and is emitted in metrics.
Choose a corpus with documents longer than the configured context.
The command is a proposed pilot, not a measured RTX 4060 result. For CPU
smoke tests use a much smaller architecture and omit mixed precision.

## Measure before optimizing further

```sh
python -m corvusai.training.compare checkpoints/baseline checkpoints/modern-tiny --warmup 2
```

The existing step timing excludes validation and checkpoint writes.
V1.4 adds validation_seconds, checkpoint_seconds, checkpoint_saved,
iteration_seconds (including validation and checkpoint writes but excluding
metrics logging), and iteration_tokens_per_second. GPU telemetry reports
peak allocated and reserved memory since the run or resume began.
Precision, checkpoint frequency, activation checkpointing, device name,
PyTorch/CUDA version and manifest identity are recorded for comparisons.
Compare identical corpora, model dimensions, tokenizer, batch settings,
hardware and validation cadence; change one optimization at a time.
Compare end-to-end throughput, validation quality, and peak VRAM together.
