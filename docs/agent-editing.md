# CorvusAgent V2.1 — Editing Engine

This optional operator-driven tool previews and applies a replacement for one
existing Python file. The V2.0 read-only plan runtime remains unchanged and
does not expose this capability to the model.

## Review and apply

Prepare a UTF-8 replacement file outside the checkout, then run:

```sh
python -m corvusai.agent_edit preview --repo . --file src/corvusai/agent.py --replacement replacement.py > edit-preview.json
```

Review the JSON artifact, including the full replacement and unified diff.
It contains an approval SHA-256 bound to the exact resolved checkout, file
path, original bytes, file mode and replacement bytes. Copy the digest only
after review. Apply with the independently selected target path:

```sh
python -m corvusai.agent_edit apply --repo . --file src/corvusai/agent.py --preview edit-preview.json --approve REVIEWED_SHA256
```

Use the actual digest in place of REVIEWED_SHA256. The CLI writes JSON to
stdout. Do not redirect output over the target file or preview input.
On success it returns the old/new hashes and approval digest.

The approval digest is an integrity binding, not a signature, secret or
authentication mechanism. The operator controls the invocation. A model
or untrusted process must not be allowed to invoke apply with its own
approval. A changed target, stale original, tampered diff, incorrect
approval, invalid Python AST, oversized or non-UTF-8 replacement is rejected.
No generated code is imported or executed; syntax parsing is not a
functional or security review of the proposed code.

## Filesystem boundaries

Only an existing, explicitly selected Python file of at most 16 KiB can
be edited. V2.0 path restrictions, regular-file checks, and symlink/hard-link
rejection apply. The replacement is staged in the same directory, flushed,
and atomically replaces the target after a second source/mode check.
Ordinary permission bits and exact replacement line endings are preserved.
The original file remains intact if staging or replacement fails; temporary
files are cleaned up under ordinary error handling.

Use a trusted stable checkout with no concurrent writers. Revalidation
reduces accidental stale edits but is not a race-proof compare-and-swap
or a sandbox. Metadata such as ownership, ACLs and extended attributes
is not guaranteed to be preserved. The atomic replacement is not a
power-loss durability guarantee. Keep version control history or a backup.
No creation, deletion, batch edits, shell commands, network access or
automatic test execution is provided.

The replacement may be authored manually or supplied as text from a
local model, but must be reviewed independently before applying it.
Reliable model-generated fixes and isolated test execution remain
separate research goals.
