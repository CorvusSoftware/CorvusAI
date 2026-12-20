# Checkpoint schema version 1

An immutable checkpoint directory contains model.safetensors, optimizer.safetensors, rng.safetensors, training_state.json, model_config.json, training_config.json and manifest.json. The manifest contains the schema version, exact required filenames, lengths and SHA256 hashes, fingerprints of the training and validation splits and tokenizer, and the Python, PyTorch, system, architecture and CPU thread settings.

The model is reconstructed from its configuration and each unique parameter is restored by name. Tied weights remain tied. AdamW moments and update tensors are keyed by stable parameter names, with group settings checked against the configured optimizer. The scheduler has no mutable state beyond the completed update counter. The checkpoint stores the CPU PyTorch generator and Python random generator. Loading does not alter the caller RNG; explicit restore is required for resume.

Only complete update boundaries are persisted. Writes use a temporary sibling directory, exclusive writer lock and publication by rename, without overwriting an existing checkpoint. Incomplete writes are rejected. Fixed names, strict JSON fields, finite tensors, shapes, dtypes, known optimizer state and file integrity are validated. Pickle is prohibited.

Safetensors is the accepted tensor container. Its installed Torch adapter also requires NumPy for writing tensor payloads; both are explicit locked dependencies. NumPy is not used as a second compute engine.

Checkpoints are intended for trusted local storage. Hashes detect corruption or mismatch, not malicious authorship; do not treat them as signed or as a resource sandbox. A process killed during a write may leave temporary files or a lock requiring manual cleanup. No concurrent training, live input modification, network filesystem durability or cross-platform exact resume is guaranteed.
