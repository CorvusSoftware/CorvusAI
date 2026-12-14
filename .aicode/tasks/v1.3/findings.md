# Findings

V2 preparation already filters licenses, exact and token-equivalent duplicates,
and selected secrets, but the tokenizer and trainer previously ignored manifests.
Use explicit project IDs rather than assuming directory names prove origin.
Legacy checkpoints rely on corpus/tokenizer fingerprints; manifest runs add a
separate manifest fingerprint. The verifier consumes the bytes it checked.
Local GitHub clone is unavailable in this session (DNS failure); remote CI is
the available full-suite validation path.
