# CorvusAI architecture

## Mission and boundaries

CorvusAI is a framework for building locally trained AI models. Its current
scope is causal language-model research, not a general multimodal framework.

| Layer | Current implementation |
| --- | --- |
| Project | Versioned TOML recipes, validation and run metadata |
| Data | Local corpus loading, Python manifests with reviewed license declarations |
| Tokenizer | Byte and deterministic byte-level BPE |
| Neural model | Configurable reference legacy and modern CorvusBrain Transformers |
| Training | CPU/CUDA pretraining, validation, resumable checkpoints; instruction SFT |
| Inference | Local checkpoint loading and generation, modern KV cache |
| Evaluation | Held-out loss and restricted task-specific experiments |
| Export | Experimental F32 GGUF example for the modern merge-free byte model |

The intended dependency direction is applications -> model APIs -> neural,
tokenizer and data primitives. Core training and inference must not require
an agent or IDE. The contextual model pilot lives in
`corvusai.experiments.model_pilot` and uses CorvusCode explicitly. The old
`corvusai.training.model_pilot` import and module command are compatibility
entry points only; no core CLI command loads them. A clean-interpreter
regression test guards the core packages against application imports.

`corvusai` is the primary framework CLI. Existing module entry points and
checkpoint formats remain supported. `corvuscode` and the agent engines
are optional research applications maintained for compatibility. Their IDE
roadmap is suspended; see [roadmap](roadmap.md).

New weights are initialized locally; no external model is required. PyTorch
provides tensor operations and automatic differentiation. Custom model
plugins, generic data manifests, streaming, quantization and broader export
support are future work. Keep model artifacts and raw datasets out of Git.
Do not execute generated code.

## Modern KV-cache validation

The modern Transformer validates the number of cache layers, the key/value tensor shapes and their device before applying attention. A valid cache layer has shape `[batch, kv_heads, cached_tokens, head_dim]`, where `head_dim = width / heads`. All layers must share the same cached-token length. Malformed caches raise `ValueError` rather than being passed to PyTorch attention operations. CPU regression tests cover valid cached-versus-full logits and malformed cache shapes.

This hardening does not increase the model's context window or guarantee a particular GPU attention kernel. The legacy checkpoint format and the opt-in `--architecture modern` selection remain unchanged.

