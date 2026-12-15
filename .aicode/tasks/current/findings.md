# Findings

PR #21 merged, 344 passed. Existing manifest loader returns document bytes
to both tokenizer and trainer; adding a versioned transformation here keeps
existing training code unchanged. V4 JSONL file records stay in one split,
but each text record becomes its own document. Raw file hash and document
count verified; whole source rejected if any invalid or duplicate record.

