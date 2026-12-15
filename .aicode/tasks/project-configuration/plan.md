# Project configuration

Risk: STANDARD. Add versioned TOML model recipes with strict schema,
relative input paths, data disjointness and token-length validation.
Train the tokenizer and fresh model through existing APIs; write metadata,
never reuse an output folder. Keep existing module CLIs/checkpoints intact.
P0: invalid schema/data/paths reject before output; actual recipe CLI
training -> checkpoint -> generation; legacy settings; output protection.
P1: example recipe validation, core import boundary, Ruff, full CI.


