# Reference KV cache

Status: accepted for Phase 5.

The uncached full-prefix forward remains the reference. Cached inference stores
rotated keys and projected values for every Transformer layer, with the
original GQA key/value head count rather than the expanded query head count.

Prefill accepts the prompt in a single chunk. Subsequent requests append only
new tokens. RoPE uses absolute positions, and causal masks account for the
previous prefix even for a multi-token chunk. Layer updates are committed
together only after successful computation. Each generation owns its own
bounded cache; reuse across model instances or changes to model weights
during generation is unsupported.

Cache tensors are CPU FP32, batch size one and limited by model context.
The tests compare cached and uncached logits within numerical tolerance and
verify greedy generation on deterministic fixtures. Floating-point rounding
can change a near-tied decision, so bitwise equivalence of every generation
across both paths is not guaranteed.

The implementation appends using tensor concatenation for clarity. This is
a correctness-first optimization, not a measured latency or memory claim.
Preallocation, batching, accelerators and performance benchmarking belong
to a later approved phase.
