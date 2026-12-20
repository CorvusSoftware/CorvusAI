# Reference causal Transformer

The accepted architecture is a decoder-only pre-normalized Transformer initialized from scratch with PyTorch. The CPU FP32 path is the reference.

- Four blocks, hidden size 256, eight query heads, two key/value heads, SwiGLU dimension 768 and context 512 are the default compact configuration. Dimensions are configurable.
- The model consumes rank-two long token IDs and optional boolean validity masks. The vocabulary size must be the effective tokenizer size, not merely its target.
- Token ID 0 is PAD, consistent with the tokenizer and dataset contracts. Right padding only; empty/all-PAD sequences, invalid IDs and inconsistent masks are rejected. The combined SDPA boolean mask permits valid causal keys. Padded queries can attend earlier real tokens to avoid all-masked rows, and their final logits are zeroed.
- RMSNorm uses one learned scale vector and no bias. The default epsilon is 1e-5. Rescaling before squaring avoids RMS overflow for large finite inputs. RoPE uses adjacent pairs, base 10000, FP32 trigonometric values and zero-based absolute positions on Q and K only.
- Q, K, V and output projections have no bias. KV heads are repeated explicitly according to query groups before PyTorch SDPA. SDPA dropout is enabled only in training mode when configured (default zero). No fused GQA kernel or performance claim is required.
- SwiGLU uses three bias-free projections with SiLU on the gate. Each block has two independent RMSNorm layers and two residual paths.
- The final RMSNorm precedes the vocabulary projection. Token embedding and output projection share the actual parameter by default. PAD has no permanently frozen embedding row when weights are tied.
- The CPU generator state is preserved during construction with a scoped CPU-only seed. Each matrix is initialized from a local seeded normal generator (standard deviation 0.02); the RMSNorm scales remain ones. Reproducibility is for a fixed software and hardware environment; concurrent construction that manipulates the process RNG is not supported. Standalone linear components follow PyTorch initialization; the configured seed and matrix initialization scale apply to the complete CausalTransformer.
- Forward returns raw logits, not probabilities, with shape batch by sequence by vocabulary. No loss or optimizer is part of the model.
- Numeric options are finite and positive where required; RoPE base is at least 1, positive epsilon and initialization scale must be within normal FP32 range, and initializer_range must be at most 1 to avoid extreme matrix scales. CPU FP32 is the only validated reference precision and device.

For hidden size D, query head dimension H, KV head count K, intermediate size F, layer count L and vocabulary V, the shared-weight parameter count is:

    V*D + L*(2*D*D + 2*D*K*H + 3*D*F + 2*D) + D

Untying the output adds V*D. The reference counts for V=32768 and V=370 are 11405568 and 3111680 respectively.

The explicit dense combined mask and KV repetition are correctness-first choices. Memory and compute scale with sequence length and vocabulary. The phase does not implement training, model checkpoint persistence, generation, KV caching, mixed precision, GPU validation or performance optimizations.
