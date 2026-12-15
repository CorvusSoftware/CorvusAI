"""Reproducible multi-file BPE pretraining with resumable checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
from collections.abc import Iterable
from pathlib import Path

import torch

from corvusai.models.modern import ModernConfig, ModernCorvusTransformer
from corvusai.models.transformer import CorvusTransformer, ModelConfig
from corvusai.tokenization.bpe import ByteBPE
from corvusai.training.manifest import Document, load_manifest


def _load_documents(
    corpus: Path, tokenizer: ByteBPE, context_length: int,
) -> tuple[list[torch.Tensor], str]:
    paths = sorted(corpus.rglob("*.py")) if corpus.is_dir() else [corpus]
    if not paths or any(not path.is_file() for path in paths):
        raise ValueError("Corpus must be a file or a directory containing Python files")
    sources = (
        ((path.relative_to(corpus) if corpus.is_dir() else Path(path.name)).as_posix(),
         path.read_bytes())
        for path in paths
    )
    return _encode_documents(sources, tokenizer, context_length)


def _encode_documents(
    sources: Iterable[Document], tokenizer: ByteBPE, context_length: int,
) -> tuple[list[torch.Tensor], str]:
    digest = hashlib.sha256()
    documents: list[torch.Tensor] = []
    for relative, data in sources:
        name = relative.encode("utf-8")
        digest.update(len(name).to_bytes(8, "big"))
        digest.update(name)
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
        ids = tokenizer.encode_bytes(data)
        if len(ids) > context_length:
            documents.append(torch.tensor(ids, dtype=torch.long))
    if not documents:
        raise ValueError("Corpus has too few BPE tokens for context length")
    return documents, digest.hexdigest()



def _corpus_file_hashes(corpus: Path) -> set[str]:
    """Fingerprint individual source files, independent of their relative names."""
    paths = sorted(corpus.rglob("*.py")) if corpus.is_dir() else [corpus]
    return {hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def _check_validation_overlap(corpus: Path, validation_corpus: Path) -> None:
    """Reject exact file duplicates across training and held-out corpora."""
    overlap = _corpus_file_hashes(corpus) & _corpus_file_hashes(validation_corpus)
    if overlap:
        raise ValueError(
            f"Training and validation corpora share {len(overlap)} identical file(s)"
        )


def _sample(documents: list[torch.Tensor], batch_size: int, context_length: int,
            target: torch.device) -> torch.Tensor:
    # Choose a valid window uniformly, without crossing document boundaries.
    counts = [len(doc) - context_length for doc in documents]
    cumulative = torch.tensor(counts).cumsum(0)
    draws = torch.randint(0, int(cumulative[-1]), (batch_size,))
    rows = []
    for draw in draws.tolist():
        doc_index = int(torch.searchsorted(cumulative, draw, right=True))
        previous = int(cumulative[doc_index - 1]) if doc_index else 0
        start = draw - previous
        rows.append(documents[doc_index][start:start + context_length + 1])
    return torch.stack(rows).to(target)


def train_bpe(
    corpus: Path,
    tokenizer_path: Path,
    output: Path,
    *,
    steps: int = 20,
    context_length: int = 64,
    batch_size: int = 4,
    seed: int = 42,
    device: str = "cpu",
    resume: bool = False,
    mixed_precision: bool = False,
    gradient_accumulation: int = 1,
    warmup_steps: int = 0,
    decay_steps: int = 0,
    architecture: str = "legacy",
    width: int = 128,
    heads: int = 4,
    layers: int = 2,
    kv_heads: int = 2,
    validation_corpus: Path | None = None,
    eval_every: int = 0,
    manifest: Path | None = None,
    checkpoint_every: int = 1,
    activation_checkpointing: bool = False,
    amp_dtype: str = "fp16",
) -> list[float]:
    if architecture not in ("legacy", "modern"):
        raise ValueError("Unknown architecture")
    if checkpoint_every < 1:
        raise ValueError("checkpoint_every must be positive")
    if activation_checkpointing and architecture != "modern":
        raise ValueError("Activation checkpointing requires the modern architecture")
    if amp_dtype not in ("fp16", "bf16"):
        raise ValueError("Unknown AMP dtype")
    if steps < 1 or context_length < 2 or batch_size < 1 or gradient_accumulation < 1:
        raise ValueError("Invalid training dimensions or gradient accumulation")
    if manifest is not None and validation_corpus is not None:
        raise ValueError("Manifest and explicit validation corpus are mutually exclusive")
    if eval_every < 0 or (validation_corpus is None and manifest is None and eval_every):
        raise ValueError("Validation corpus required when eval_every is set")
    if warmup_steps < 0 or decay_steps < warmup_steps:
        raise ValueError("Invalid learning rate schedule")
    target = torch.device(device)
    if target.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    use_amp = mixed_precision and target.type == "cuda"
    if amp_dtype == "bf16":
        if not use_amp:
            raise ValueError("BF16 requires CUDA and mixed precision")
        with torch.cuda.device(target):
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError("CUDA device does not support BF16")
    precision = amp_dtype if use_amp else "fp32"
    autocast_dtype = torch.bfloat16 if amp_dtype == "bf16" else torch.float16
    tokenizer_bytes = tokenizer_path.read_bytes()
    tokenizer = ByteBPE.load(tokenizer_path)
    tokenizer_sha256 = hashlib.sha256(tokenizer_bytes).hexdigest()
    validation_documents = None
    validation_sha256 = None
    manifest_sha256 = None
    if manifest is not None:
        dataset = load_manifest(corpus, manifest)
        manifest_sha256 = dataset.sha256
        documents, corpus_sha256 = _encode_documents(dataset.train, tokenizer, context_length)
        validation_documents, validation_sha256 = _encode_documents(
            dataset.validation, tokenizer, context_length,
        )
        del dataset
    else:
        documents, corpus_sha256 = _load_documents(corpus, tokenizer, context_length)
    if validation_corpus is not None:
        if corpus.resolve() == validation_corpus.resolve():
            raise ValueError("Validation corpus must differ from training corpus")
        validation_documents, validation_sha256 = _load_documents(
            validation_corpus, tokenizer, context_length,
        )
        if validation_sha256 == corpus_sha256:
            raise ValueError("Validation corpus must differ from training corpus")
        _check_validation_overlap(corpus, validation_corpus)
    random.seed(seed)
    torch.manual_seed(seed)
    if target.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    if architecture == "modern":
        config = ModernConfig(vocab_size=tokenizer.vocab_size,
                              context_length=context_length, width=width,
                              heads=heads, layers=layers, kv_heads=kv_heads)
        model = ModernCorvusTransformer(
            config, activation_checkpointing=activation_checkpointing,
        ).to(target)
    else:
        config = ModelConfig(vocab_size=tokenizer.vocab_size,
                             context_length=context_length)
        model = CorvusTransformer(config).to(target)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    model_parameters = sum(parameter.numel() for parameter in model.parameters())

    def lr_multiplier(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return (step + 1) / warmup_steps
        if not decay_steps:
            return 1.0
        progress = min(1.0, max(0.0, (step - warmup_steps) / max(1, decay_steps - warmup_steps)))
        return 0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == "fp16")
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "latest.pt"
    metrics_path = output / "metrics.jsonl"
    completed = 0
    best_validation_loss = None
    if resume:
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        # Only resume from checkpoints produced locally and trusted by the operator.
        state = torch.load(checkpoint, map_location=target, weights_only=True)
        checkpoint_format = ("corvus-modern-bpe-checkpoint-v1" if architecture == "modern"
                             else "corvus-bpe-checkpoint-v2")
        if state.get("format") != checkpoint_format:
            raise ValueError("Resume requires a V0.6 BPE checkpoint")
        expected = {
            "config": vars(config),
            "tokenizer_sha256": tokenizer_sha256,
            "corpus_sha256": corpus_sha256,
            "batch_size": batch_size,
            "gradient_accumulation": gradient_accumulation,
            "mixed_precision": use_amp,
            "warmup_steps": warmup_steps,
            "decay_steps": decay_steps,
        }
        previous_precision = state.get(
            "amp_dtype", "fp16" if state.get("mixed_precision") else "fp32",
        )
        if previous_precision != precision:
            raise ValueError("Checkpoint AMP dtype mismatch")
        if state.get("activation_checkpointing", False) != activation_checkpointing:
            raise ValueError("Checkpoint activation checkpointing mismatch")
        if state.get("manifest_sha256") != manifest_sha256:
            raise ValueError("Checkpoint dataset manifest mismatch")
        if validation_documents is not None:
            expected["validation_sha256"] = validation_sha256
            if "eval_every" in state:
                expected["eval_every"] = eval_every or 1
            elif (eval_every or 1) != 1:
                raise ValueError("Resume validation cadence mismatch")
        elif state.get("validation_sha256") is not None:
            raise ValueError("Resume validation corpus mismatch")
        if ("warmup_steps" not in state and "decay_steps" not in state
                and warmup_steps == 0 and decay_steps == 0):
            expected = {key: value for key, value in expected.items()
                        if key not in ("warmup_steps", "decay_steps")}
        if any(state.get(key) != value for key, value in expected.items()):
            raise ValueError("Checkpoint training configuration, corpus or tokenizer mismatch")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        if "scheduler" in state:
            scheduler.load_state_dict(state["scheduler"])
        elif warmup_steps or decay_steps:
            raise ValueError("Cannot resume scheduled training from a legacy checkpoint")
        else:
            scheduler.last_epoch = int(state["step"])
            scheduler._step_count = int(state["step"]) + 1
        completed = int(state["step"])
        best_validation_loss = state.get("best_validation_loss")
        torch.set_rng_state(state["cpu_rng"].cpu())
        if target.type == "cuda" and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(state["cuda_rng"].cpu(), device=target)
    # Fresh runs reset metrics; resume drops entries beyond the committed checkpoint.
    if resume and metrics_path.is_file():
        retained = []
        for line in metrics_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            if not isinstance(entry.get("step"), int):
                raise TypeError("Invalid training metrics step")
            if entry["step"] <= completed:
                retained.append(line)
        metrics_path.write_text(
            "".join(line + "\n" for line in retained), encoding="utf-8",
        )
    elif not resume:
        metrics_path.write_text("", encoding="utf-8")
        # A fresh run must not expose a best checkpoint from an earlier run.
        (output / "best.pt").unlink(missing_ok=True)
    if target.type == "cuda":
        torch.cuda.synchronize(target)
        torch.cuda.reset_peak_memory_stats(target)
    hardware = torch.cuda.get_device_name(target) if target.type == "cuda" else "cpu"
    losses: list[float] = []
    model.train()
    for step in range(completed, steps):
        step_started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        accumulated = 0.0
        for _ in range(gradient_accumulation):
            batch = _sample(documents, batch_size, context_length, target)
            with torch.autocast(device_type=target.type, dtype=autocast_dtype, enabled=use_amp):
                loss = model.loss(batch)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at step {step + 1}")
            accumulated += float(loss.detach().cpu()) / gradient_accumulation
            scaler.scale(loss / gradient_accumulation).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        losses.append(accumulated)
        if target.type == "cuda":
            torch.cuda.synchronize(target)
        step_seconds = time.perf_counter() - step_started
        state = {
            "format": ("corvus-modern-bpe-checkpoint-v1" if architecture == "modern"
                       else "corvus-bpe-checkpoint-v2"),
            "config": vars(config),
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "scheduler": scheduler.state_dict(),
            "step": step + 1,
            "tokenizer_sha256": tokenizer_sha256,
            "corpus_sha256": corpus_sha256,
            "batch_size": batch_size,
            "gradient_accumulation": gradient_accumulation,
            "mixed_precision": use_amp,
            "amp_dtype": precision,
            "activation_checkpointing": activation_checkpointing,
            "warmup_steps": warmup_steps,
            "decay_steps": decay_steps,
            "validation_sha256": validation_sha256,
            "best_validation_loss": best_validation_loss,
            "eval_every": (eval_every or 1) if validation_documents is not None else None,
            "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(target) if target.type == "cuda" else None,
        }
        trained_tokens = batch_size * context_length * gradient_accumulation
        metrics = {"step": step + 1, "train_loss": accumulated, "device": str(target),
                   "learning_rate": optimizer.param_groups[0]["lr"],
                   "step_seconds": step_seconds,
                   "train_tokens_per_second": trained_tokens / step_seconds,
                   "model_parameters": model_parameters,
                   "architecture": architecture,
                   "context_length": context_length,
                   "batch_size": batch_size,
                   "gradient_accumulation": gradient_accumulation,
                   "mixed_precision": use_amp,
                   "corpus_sha256": corpus_sha256,
                   "tokenizer_sha256": tokenizer_sha256}
        metrics.update({
            "amp_dtype": precision,
            "activation_checkpointing": activation_checkpointing,
            "checkpoint_every": checkpoint_every,
            "hardware": hardware,
            "torch_version": str(torch.__version__),
            "cuda_version": torch.version.cuda if target.type == "cuda" else None,
        })
        validation_started = time.perf_counter()
        if manifest_sha256 is not None:
            state["manifest_sha256"] = manifest_sha256
            metrics["manifest_sha256"] = manifest_sha256
        if validation_documents is not None and (step + 1) % (eval_every or 1) == 0:
            model.eval()
            total_loss = 0.0
            total_tokens = 0
            with torch.inference_mode():
                for document in validation_documents:
                    for start in range(0, len(document) - 1, context_length):
                        window = document[start:start + context_length + 1]
                        if len(window) < 2:
                            continue
                        batch = window.unsqueeze(0).to(target)
                        count = len(window) - 1
                        total_loss += float(model.loss(batch)) * count
                        total_tokens += count
            model.train()
            metrics["validation_loss"] = total_loss / total_tokens
            metrics["validation_perplexity"] = math.exp(metrics["validation_loss"])
            metrics["validation_tokens"] = total_tokens
            metrics["validation_sha256"] = validation_sha256
        metrics["validation_seconds"] = (
            time.perf_counter() - validation_started if "validation_loss" in metrics else 0.0
        )
        improved = (
            "validation_loss" in metrics
            and (best_validation_loss is None
                 or metrics["validation_loss"] < best_validation_loss)
        )
        if improved:
            best_validation_loss = metrics["validation_loss"]
        state["best_validation_loss"] = best_validation_loss
        save_latest = (
            step == 0 or step + 1 == steps or (step + 1) % checkpoint_every == 0 or improved
        )
        checkpoint_started = time.perf_counter()
        if save_latest:
            temporary = output / "latest.tmp"
            torch.save(state, temporary)
            os.replace(temporary, checkpoint)
        if improved:
            best_temporary = output / "best.tmp"
            torch.save(state, best_temporary)
            os.replace(best_temporary, output / "best.pt")
        metrics["checkpoint_saved"] = save_latest
        metrics["checkpoint_seconds"] = (
            time.perf_counter() - checkpoint_started if save_latest else 0.0
        )
        if target.type == "cuda":
            metrics["peak_vram_mib"] = round(torch.cuda.max_memory_allocated(target) / 2**20, 1)
            metrics["peak_reserved_vram_mib"] = round(
                torch.cuda.max_memory_reserved(target) / 2**20, 1,
            )
        metrics["iteration_seconds"] = time.perf_counter() - step_started
        metrics["iteration_tokens_per_second"] = trained_tokens / metrics["iteration_seconds"]
        metrics_line = json.dumps(metrics)
        with metrics_path.open("a", encoding="utf-8") as stream:
            stream.write(metrics_line + "\n")
        print(metrics_line, flush=True)
    return losses


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train CorvusAI with a local BPE tokenizer")
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("checkpoints/bpe"))
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--context-length", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--mixed-precision", action="store_true")
    parser.add_argument("--amp-dtype", choices=["fp16", "bf16"], default="fp16")
    parser.add_argument("--activation-checkpointing", action="store_true")
    parser.add_argument("--checkpoint-every", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=1)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--decay-steps", type=int, default=0)
    parser.add_argument("--architecture", choices=["legacy", "modern"], default="legacy")
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--kv-heads", type=int, default=2)
    parser.add_argument("--validation-corpus", type=Path)
    parser.add_argument("--manifest", type=Path, help="Verified train/validation manifest")
    parser.add_argument("--eval-every", type=int, default=0)
    args = parser.parse_args(argv)
    train_bpe(args.corpus, args.tokenizer, args.output, steps=args.steps,
              context_length=args.context_length, batch_size=args.batch_size,
              seed=args.seed, device=args.device, resume=args.resume,
              mixed_precision=args.mixed_precision,
              gradient_accumulation=args.gradient_accumulation,
              warmup_steps=args.warmup_steps, decay_steps=args.decay_steps,
              architecture=args.architecture, width=args.width, heads=args.heads,
              layers=args.layers, kv_heads=args.kv_heads,
              validation_corpus=args.validation_corpus, eval_every=args.eval_every,
              manifest=args.manifest, checkpoint_every=args.checkpoint_every,
              activation_checkpointing=args.activation_checkpointing, amp_dtype=args.amp_dtype)


if __name__ == "__main__":
    main()
