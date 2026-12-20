# Data and tokenization decisions

## Accepted scope

- Local UTF-8 JSONL and TXT only. JSONL has exactly id and text fields; TXT is one document per file.
- User-declared licenses and source IDs are required. The framework records declarations, not legal guarantees.
- Source byte hashes and normalized text hashes use SHA-256. Normalization changes line endings only and rejects blank text.
- Exact normalized duplicates are merged with all source references retained. Semantic and near-duplicate detection are outside this phase.
- Document splits default to 90/5/5 by document count, not token count. SHA-256 of the eight-byte big-endian seed followed by the normalized document fingerprint determines the ordering. Largest-remainder rounding and deterministic minimum-one adjustment keep each split nonempty.
- The corpus manifest records counts and hashes; JSONL documents carry complete provenance. Hashes detect corruption relative to the manifest, not authenticity against an adversary replacing both.
- Byte-level BPE is implemented in Python, without a pretrained vocabulary, tokenization dependency, external service, or native extension.
- The 260 initial IDs are four special tokens and all 256 bytes. BPE counts adjacent pairs within individual documents, chooses maximum frequency then lexicographically smallest ID pair, and merges nonoverlapping occurrences left to right. Training uses only the training split.
- The default target vocabulary is 32768, minimum frequency 2. Learning can stop below target without fabricating tokens.
- Tokenizer JSON schema version 1 stores the ordered merge pairs and vocabulary sizes. Special IDs are fixed. Reloading rejects forward, special, duplicate and invalid merge references.
- Decode defaults to a 16 MiB output budget. Callers may set an explicit larger budget; saturated merge lengths reject excessive expansion before allocation. Invalid UTF-8 token sequences fail explicitly.
- Next-token examples include BOS and EOS, share one boundary token between adjacent windows, and never cross documents. The collator pads CPU tensors to the configured length, uses -100 for ignored labels and a boolean validity mask.
- Artifact destinations must not exist. Corpus manifest is written last to indicate completion. Generated corpora and vocabularies remain outside Git. Concurrent external editing of an output directory is not supported.

## Limitations

This reference implementation processes corpora in memory and recomputes adjacent-pair counts each BPE iteration. It is not a streaming or distributed trainer and has no large-corpus throughput claim. No neural model, optimization, checkpoint or accelerator implementation is introduced.
