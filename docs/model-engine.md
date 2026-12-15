# CorvusBrain V3.1 — contextual model pilot

This optional CorvusCode experiment is not required for framework training.
This original synthetic experiment connects verified Python pretraining,
response-only instruction fine-tuning, and the actual CorvusCode advice path.
It trains from random initialization, without third-party weights or data.

```sh
python -m corvusai.experiments.model_pilot --output checkpoints/contextual-pilot --pretrain-steps 100 --sft-steps 300 --context-length 512 --device cpu
```

The previous `python -m corvusai.training.model_pilot` entry point remains
available for compatibility. Use a new or empty output directory. Context length 1024 is also available.
The CLI sets one CPU thread by default; CUDA is optional but not assumed.
Width defaults to 48 with two modern decoder layers, four query heads,
two KV heads, and a 256-entry raw byte vocabulary. This is a tiny model,
not the larger GPU research configuration. No model is downloaded.
Use one step per phase for a smoke run.

## Data and training

- 128 training snippets, 32 validation snippets, 16 held-out test snippets.
- Four families: addition, subtraction, multiplication and remainder.
- Original multi-function modules (four training, one validation), all
  longer than the selected context window. The existing verified V2 manifest
  keeps train and validation files separate. No test snippets enter either.
- SFT examples use the same source-context instruction builder as CorvusCode.
  The fine-tuning optimizer starts afresh from the pretraining checkpoint.
  All three phases use the same architecture and tokenizer.
- Constant ranges are disjoint, but templates are shared. The task is to
  reproduce a return expression from supplied code, not to solve unseen
  programming tasks. The tokenizer is raw bytes, so it has no learned merges.

## Measurement

After training, the pilot calls CorvusCode on the same held-out source
snippets and seeds for the random, pretrained and instruction checkpoints.
The whole generated answer is checked against the limited integer-expression
interpreter, with eight finite input/output cases, and exact match is also
reported. No generated Python is executed. Unsupported answers count as
incorrect; no score threshold is imposed on the integration test.

The local report.json records the actual scores, per-family results, model
configuration, parameter count, validation losses, input and checkpoint
hashes, and software version. Pretraining validation is measured at the
final step; SFT selects its best validation-loss checkpoint. The final
test set is not used for checkpoint selection. Do not tune against it.

A GitHub Actions contextual pilot runs a short CPU experiment for relevant
changes and exposes its score summary and JSON report, not model weights.
It is a limited integration measurement, not a general benchmark.

The larger reviewed-corpus training effort, longer contexts beyond 1024,
GPU profiling, independently authored benchmarks and model-quality targets
remain separate research tasks. Do not present this synthetic pilot as
production readiness or reliable code-generation ability.
