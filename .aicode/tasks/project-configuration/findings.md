# Findings

PR #20 merged into main, CI green. Existing train_bpe API supports explicit
train and validation files; modern configuration validates dimensions, while
legacy ignores custom dimensions. Recipe v1 deliberately uses single UTF-8
files, fixed optimizer base LR and fresh runs only. Validation learns BPE
in memory, reports metadata and does not allocate a model or test hardware.


