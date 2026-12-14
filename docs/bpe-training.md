# CorvusBrain V0.5 — BPE pretraining and inference

Train the tokenizer using only data you are permitted to use:

```powershell
.\.venv\Scripts\python.exe -m corvusai.tokenization.bpe --input data --output checkpoints/tokenizer.json --merges 64
.\.venv\Scripts\python.exe -m corvusai.training.bpe_trainer --corpus data/sample.py --tokenizer checkpoints/tokenizer.json --output checkpoints/bpe --steps 20 --context-length 32 --device cpu
.\.venv\Scripts\python.exe -m corvusai.inference.generate --checkpoint checkpoints/bpe/latest.pt --tokenizer checkpoints/tokenizer.json --prompt "def add(a, b):" --max-new-tokens 50 --device cpu
```

BPE checkpoints record the SHA-256 of the tokenizer JSON. Generation rejects
a tokenizer whose bytes do not match the training tokenizer. Older byte-level
checkpoints continue to work without a tokenizer argument.

This is a small CPU reference implementation; CUDA is supported by the training
CLI but has not been benchmarked on the RTX 4060. Later milestones add resume,
mixed precision and verified manifest loading; see the sections below.

## V0.6 — multi-file BPE training

Pass a directory containing `.py` files to `--corpus`. Documents are
sorted by relative path; sampling windows never cross file boundaries.
Documents with fewer than `context_length + 1` tokens are skipped.

```powershell
python -m corvusai.training.bpe_trainer --corpus data --tokenizer checkpoints/tokenizer.json --output checkpoints/bpe --steps 100 --batch-size 2 --context-length 128 --gradient-accumulation 8 --device cuda --mixed-precision
```

Continue to a **total** of 200 optimizer steps:

```powershell
python -m corvusai.training.bpe_trainer --corpus data --tokenizer checkpoints/tokenizer.json --output checkpoints/bpe --steps 200 --batch-size 2 --context-length 128 --gradient-accumulation 8 --device cuda --mixed-precision --resume
```

V0.6 checkpoints (`corvus-bpe-checkpoint-v2`) store optimizer, AMP scaler,
CPU/CUDA RNG states, model configuration, corpus fingerprint, tokenizer
fingerprint, batch size, and accumulation count. Resume refuses incompatible
settings or changed data. Use checkpoints from trusted local sources only.

`--mixed-precision` enables CUDA FP16 autocast and gradient scaling. It is
disabled on CPU. Gradient accumulation divides each microbatch loss by the
number of microbatches before backward; `--steps` counts optimizer updates.
The entire tokenized corpus is currently held in CPU RAM. A future release
will add streaming datasets. Held-out validation and verified manifests are
now supported; see [Data Engine](dataset.md) and [Training Engine](training-engine.md).

## V0.8 — warmup and cosine decay

Optional learning-rate scheduling helps stabilize early training and reduce
the learning rate as training progresses:

```powershell
python -m corvusai.training.bpe_trainer --corpus data --tokenizer checkpoints/tokenizer.json --output checkpoints/bpe --steps 1000 --device cuda --mixed-precision --gradient-accumulation 8 --warmup-steps 50 --decay-steps 1000
```

The schedule starts with linear warmup, then cosine-decays from 3e-4 to
3e-5 by `--decay-steps`. With both flags omitted, learning rate remains
constant, preserving V0.6 defaults. Scheduling parameters are saved and
validated on resume. JSON training logs include the learning rate.

The existing `nn.MultiheadAttention(..., need_weights=False)` already
delegates to PyTorch's optimized scaled dot-product attention when its
backend supports it. V0.8 deliberately preserves its parameter names,
checkpoint layout, and causal mask rather than replacing it with an
incompatible attention implementation. Actual speedup depends on hardware,
PyTorch backend and sequence length; no speedup is claimed without benchmarks.
