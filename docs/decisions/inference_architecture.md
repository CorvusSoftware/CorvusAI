# CPU reference inference

Status: accepted for Phase 5.

Use the existing PyTorch causal Transformer, the CorvusAI tokenizer and a small
autoregressive engine. CPU FP32 and batch size one are the reference scope.
No pretrained weights, additional dependency or external service is required.

The model-only loader accepts a Phase 4 checkpoint manifest, model configuration
and Safetensors model weights, plus the exact tokenizer artifact identified by
the manifest fingerprint. It does not read optimizer weights, training
configuration, training state, RNG state or corpus files. Strict training
resume continues to require the complete checkpoint and its environment checks.
Inference checks the schema, hashes, vocabulary size, parameter names, shapes,
dtype and finite values. Tied weights are restored as shared parameters.
Hashes detect corruption and inconsistency, not authenticity. Use trusted local
artifacts; this is not a sandbox for arbitrary untrusted models.

Greedy decoding is the default. Sampling applies temperature, top-K then top-P
in that order. Top-K zero and top-P one disable their respective filters.
PAD, BOS and UNK cannot be generated; EOS can. A request-local CPU generator
is initialized from the configured seed. Reproducibility is scoped to the
same weights, tokenizer, runtime, configuration and cache path, not every
platform or future PyTorch version. Model parameters and module modes must
remain fixed during a request. Concurrent model mutation is unsupported.

The prompt receives BOS and is not echoed. A prompt longer than the context
is rejected without truncation. An exactly full prompt yields no new tokens.
Stop priority is EOS, context limit, then maximum new tokens. EOS counts as
a generated token. The result contains token IDs, text, prompt token count
and stop reason.

Streaming and full generation share a single token event pipeline. Byte-level
BPE expansion is bounded and UTF-8 is decoded incrementally with replacement
for invalid sequences, including incomplete trailing bytes. Both expanded
bytes and emitted UTF-8 bytes are subject to the configured output budget.
Streaming may expose an already emitted prefix if a later error occurs.
