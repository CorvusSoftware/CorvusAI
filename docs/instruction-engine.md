# CorvusBrain V1.6 — Instruction Engine

Single-turn supervised fine-tuning (SFT) for the modern architecture, from
random initialization or trusted local CorvusBrain weights. No external
pretrained weights, hosted APIs, or new dependencies are required.

## Reproduce the synthetic pilot

```sh
python -m corvusai.training.instruction_pilot --output checkpoints/instruction-pilot --steps 300 --device cpu
```

The original synthetic corpus has 64 training, 16 validation and 16 test
examples across four families: two Python expression tasks and two short
numeric question-answer tasks. Constants and IDs are disjoint, but templates
are shared. The report compares baseline and best-validation checkpoints
using exact match on the same held-out prompts. No quality result is assumed.

## Use your own reviewed data

Each JSONL record has a unique ID, an instruction and the expected response:

```json
{"id":"example-1","instruction":"Write a Python expression adding 5 to x.","response":"x + 5"}
```

Supply separate train and validation files with distinct IDs and normalized
instructions. Independently review licensing, secrets, provenance and semantic
leakage before training. The loader rejects empty records, duplicate prompts
and IDs, split overlap, and reserved role markers. It does not certify licenses.

```sh
python -m corvusai.training.instruction train --train train.jsonl --validation validation.jsonl --tokenizer checkpoints/tokenizer.json --output checkpoints/sft --steps 100
```

Use a tokenizer trained only on approved training data. Add
`--init-checkpoint checkpoints/modern/best.pt` to initialize from your own
trusted modern checkpoint. The source architecture/context and tokenizer must
match; overlong samples are rejected rather than silently truncated.
This is a new optimizer run, not continuation of a pretraining optimizer.

The instruction prompt ends in a response marker. Prompt and response are
tokenized separately to avoid a BPE merge spanning the loss boundary.
The loss ignores prompt targets and padding; the first response token and
the explicit end marker are supervised. Padding is right-sided, so causal
attention cannot see it from earlier tokens. Validation is token-weighted.
The baseline, best and latest files use the existing modern inference format,
but SFT snapshots are weights-only (no optimizer resume support). Use new
output directories. They are not resumable pretraining checkpoints.

## Inference and evaluation

```sh
python -m corvusai.training.instruction answer --checkpoint checkpoints/sft/best.pt --tokenizer checkpoints/tokenizer.json --instruction "Write a Python expression adding 5 to x."
python -m corvusai.training.instruction evaluate --checkpoint checkpoints/sft/best.pt --tokenizer checkpoints/tokenizer.json --test test.jsonl
```

The single-turn answer wrapper strips the prompt and the first complete end
marker. Generation remains bounded by the token budget; it is not guaranteed
to emit the marker. Evaluate only on an independently held-out test file;
the pilot checks all three splits automatically. Exact match is not semantic
correctness. No generated code is executed. Multiturn chat, tool calling,
streaming large datasets, mixed precision SFT and optimizer resume remain
future work. CUDA is optional but must be measured on actual hardware.
