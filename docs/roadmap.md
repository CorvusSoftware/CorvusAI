# CorvusAI research roadmap

CorvusAI enables users to create their own AI models from scratch. The
current implementation is a language-model research foundation. Milestone
labels are not releases or claims of model intelligence.

## Core priorities

| Phase | Scope | Status |
| --- | --- | --- |
| Foundation rework | Mission, framework CLI, plain-text training quickstart | CI verified |
| Core boundaries | Isolate application-specific experiments and dependencies | CI verified |
| Project configuration | Reusable validated model, tokenizer and training recipes | CI verified |
| General data | Reviewed TXT, Markdown, JSONL and code corpora, manifest integrity | In review |
| Neural model interface | Explicit extensibility contract and reference architectures | Planned |
| Data and tokenizer scale | Streaming and efficient tokenization, reproducible splits | Planned |
| Training scale | Device profiling, memory estimates, checkpoint robustness | Planned |
| Evaluation | General held-out and user-defined safe task evaluations | Planned |
| Inference and export | Broader portability and measured quantization | Planned |
| Reference projects | Reproducible user-owned models and documented recipes | Planned |

Prioritize a working end-to-end core path over parameter targets. Choose
model dimensions and training resources based on the user's objective and
hardware. Require measurable held-out evidence before model quality claims.

## Preserved research milestones

The previous V1.3–V1.6 data, training, code and instruction work remains in
the core. The V2.0–V3.5 agent and coding-assistant work remains compatible
but is secondary; the previous state is preserved in the
[archive/corvuscode-v3.5](https://github.com/CorvusSoftware/CorvusAI/tree/archive/corvuscode-v3.5)
branch. CorvusCode IDE development is suspended.

The short contextual model pilot completed successfully but achieved 0/16
correct tasks. This is not a successful coding capability benchmark.
Independent security review and larger reviewed-data experiments remain open.


