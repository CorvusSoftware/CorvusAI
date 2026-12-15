<div align="center">

<a href="https://github.com/CorvusSoftware">
  <img src="https://github.com/CorvusSoftware.png" alt="CorvusSoftware — logo de l'organisation GitHub" width="112" height="112">
</a>

# CorvusAI

**Build and train your own AI from scratch.**

*Open-source foundations for local, independent language-model research*

[![CI](https://img.shields.io/github/actions/workflow/status/CorvusSoftware/CorvusAI/ci.yml?branch=main&style=plastic&label=CI&logo=github&logoColor=white)](https://github.com/CorvusSoftware/CorvusAI/actions)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white&style=plastic)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/Framework-PyTorch-EE4C2C?logo=pytorch&logoColor=white&style=plastic)](https://pytorch.org/)
[![Licence AGPL-3.0](https://img.shields.io/badge/Licence-AGPL--3.0-663399?style=plastic&logo=gnu&logoColor=white)](LICENSE)

[Getting started](#getting-started) · [Architecture](docs/architecture.md) · [Training](docs/training.md) · [Contributing](CONTRIBUTING.md)

</div>

---

## Why CorvusAI?

CorvusAI is an open-source research framework for developers who want to
build their own AI models from random initialization, using their own data
and locally learned tokenizers. No pretrained weights or hosted inference
API are required. PyTorch provides tensor operations and automatic
differentiation.

Today the framework supports configurable causal language models, byte and
BPE tokenizers, local CPU/CUDA training, checkpoint resume, validation,
instruction fine-tuning and local inference. CorvusBrain is the reference
model implementation, not a mandatory pretrained model or a single shared AI.
GGUF export is currently limited to the modern merge-free byte model in F32.
Reviewed manifests support TXT, Markdown, JSONL text records and Python.
Arbitrary architecture plugins and large-scale training remain research goals,
not supported features.

CorvusAgent and CorvusCode are optional experimental applications. They are
not prerequisites for training or using a model. Their development is
secondary to the framework's core mission.

The small examples demonstrate the mechanics of learning, not general
intelligence or production readiness.

## Getting started

**Requirements:** Python 3.11 or newer and a compatible PyTorch installation. For NVIDIA GPU acceleration, install a CUDA-enabled PyTorch build using the [official PyTorch instructions](https://pytorch.org/get-started/locally/).

```powershell
git clone https://github.com/CorvusSoftware/CorvusAI.git
cd CorvusAI
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest -q
```

Build a tiny language model from original plain-text example data:

```powershell
.\.venv\Scripts\corvusai.exe tokenizer --input examples/text/train.txt --output checkpoints/my-ai/tokenizer.json --merges 16
.\.venv\Scripts\corvusai.exe train --corpus examples/text/train.txt --validation-corpus examples/text/validation.txt --tokenizer checkpoints/my-ai/tokenizer.json --output checkpoints/my-ai/model --architecture modern --width 32 --heads 4 --kv-heads 2 --layers 1 --context-length 32 --steps 20 --eval-every 5 --device cpu
.\.venv\Scripts\corvusai.exe generate --checkpoint checkpoints/my-ai/model/best.pt --tokenizer checkpoints/my-ai/tokenizer.json --prompt "The river" --max-new-tokens 32 --device cpu
```

Use a new output directory for each experiment. These commands create a
tokenizer, initialize and train fresh weights, measure held-out loss, and
generate text locally. The demonstration is intentionally tiny; coherent
text is not guaranteed. On Linux/macOS, activate the virtual environment and
use `corvusai` directly. See [Build your own AI](docs/build-your-ai.md) for
the workflow, configuration options and current limitations.

For repeatable experiments, define your own settings in a TOML
[project recipe](docs/project-recipes.md). After activating the environment:

```sh
corvusai project validate --config examples/text/project.toml
corvusai project train --config examples/text/project.toml --output checkpoints/recipe-demo
```

`corvusai --help` lists the framework commands. The older module entry points
and `corvuscode` remain available. No agent, Docker or external inference
service is required for the core training workflow.

## Documentation

The README is deliberately **version-neutral**. Detailed features, experiments, and evolving commands belong in the documentation:

| Topic | Documentation |
| --- | --- |
| Build your own model | [From-scratch quickstart](docs/build-your-ai.md) · [Project recipes](docs/project-recipes.md) |
| Design and roadmap | [Architecture](docs/architecture.md) · [Roadmap](docs/roadmap.md) |
| Training and checkpoints | [Training guide](docs/training.md) · [Training Engine](docs/training-engine.md) |
| Tokenization and data preparation | [Tokenizer guide](docs/tokenizer.md) |
| Local text generation | [Inference guide](docs/inference.md) |
| Instruction training | [Instruction Engine](docs/instruction-engine.md) |
| BPE training and generation | [BPE integration](docs/bpe-training.md) |
| Modern Transformer architecture | [V1.1 architecture](docs/modern-architecture.md) |
| Modern BPE training and KV-cache inference | [V1.2 integration](docs/modern-integration.md) |
| Dataset preparation and licensing | [Dataset guide](docs/dataset.md) |
| Offline code evaluation | [Code evaluation](docs/code-evaluation.md) · [Code Intelligence](docs/code-intelligence.md) |
| Reproducible CPU model example | [Arithmetic demo](docs/arithmetic-demo.md) |

### Optional experimental applications

[CorvusAgent](docs/corvus-agent.md) and [CorvusCode](docs/corvuscode.md) remain available for research. See their documentation for the approval and execution boundaries. They are not required to create a model. The [contextual model pilot](docs/model-engine.md) is an optional application-specific experiment.

## Community and security

Contributions are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request, follow the [Code of Conduct](CODE_OF_CONDUCT.md), and report vulnerabilities according to [SECURITY.md](SECURITY.md).

## License

CorvusAI is licensed under the **GNU Affero General Public License v3.0 only** ([AGPL-3.0-only](LICENSE)). Training data, third-party dependencies, and model artifacts may have their own license obligations; verify them independently.

---

<div align="center">
  <sub>Built openly by <a href="https://github.com/CorvusSoftware">CorvusSoftware</a> · Research-first · No pretrained model weights required</sub>
</div>


