# CPU reference training

Use the causal Transformer, local document-bounded next-token dataset and BPE tokenizer from previous phases. The trainer owns the optimizer updates, not the model or the CLI. CPU FP32 is the only supported training path.

AdamW groups unique matrix parameters for weight decay and vector parameters without decay. Cross-entropy sums valid labels once; accumulation normalizes gradients by the total number of valid tokens before clipping. Padding labels use IGNORE_INDEX. The data iterator shuffles each epoch from seed plus epoch modulo 2**64, consumes every sample including a short final batch, and stores the next sample offset. A resumed cursor must agree with the completed micro-batches.

The cosine schedule uses one-based optimizer updates. Warmup starts at max_learning_rate / warmup_steps and reaches the maximum at its last step. Without warmup, the first update uses the maximum. The last update uses the minimum, except a one-step run, which uses the maximum. A resumed run preserves the original schedule horizon. Evaluation uses the validation split only, no gradients, and restores the model training mode. Perplexity is exp of token-weighted mean loss. Nonfinite numeric results stop training.

The training configuration provides a modest CPU starting profile, not a tuned recipe. The smoke configuration is only a mechanics demonstration. The fit test uses 40 updates on a tiny controlled fixture and verifies a decrease, while another test checks exact continuous versus resumed parameter, optimizer, RNG and metric equality on the shipped corpus. No language competence is claimed.

Training uses process-wide CPU and Python RNG state. Concurrent training or unrelated global RNG consumption during the run is unsupported. Exact reproducibility is tested within the same environment, not across hardware or library versions. The phase 2 tokenizer artifact has no embedded source provenance, so users must ensure it was trained on the training split only; the trainer checks its vocabulary and SHA256 bytes but cannot prove its origin.
