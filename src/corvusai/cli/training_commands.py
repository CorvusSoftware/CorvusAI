"""Compose local data, model, trainer, evaluator and checkpoint operations."""

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path

from corvusai.checkpoints.checkpoint_loader import load_checkpoint
from corvusai.checkpoints.checkpoint_metadata import environment
from corvusai.checkpoints.checkpoint_writer import save_checkpoint
from corvusai.core.errors import TrainingError
from corvusai.data.datasets.corpus_storage import load_corpus_split
from corvusai.data.datasets.language_modeling_dataset import LanguageModelingDataset
from corvusai.data.preprocessing.deduplication import deduplicate_documents
from corvusai.evaluation.evaluator import evaluate
from corvusai.models.configuration import ModelConfig, load_model_config
from corvusai.models.transformer.causal_transformer import CausalTransformer
from corvusai.tokenization.tokenizer_storage import load_tokenizer
from corvusai.training.configuration import TrainingConfig, load_training_config
from corvusai.training.trainer import StepMetrics, Trainer
from corvusai.training.training_logger import TrainingLogger
from corvusai.training.training_state import TrainingState


@dataclass(frozen=True, slots=True)
class TrainingInputs:
    train: LanguageModelingDataset
    validation: LanguageModelingDataset
    fingerprints: dict[str, str]


def _fingerprints(corpus: Path, tokenizer: Path) -> dict[str, str]:
    paths = {
        "train": corpus / "train.jsonl",
        "validation": corpus / "validation.jsonl",
        "tokenizer": tokenizer,
    }
    try:
        result = {}
        for name, path in paths.items():
            with path.open("rb") as file:
                result[name] = hashlib.file_digest(file, "sha256").hexdigest()
        return result
    except OSError as exc:
        raise TrainingError(f"Cannot fingerprint training inputs: {exc}") from exc


def load_training_inputs(
    corpus: str | Path,
    tokenizer: str | Path,
    model: ModelConfig,
    config: TrainingConfig,
) -> TrainingInputs:
    if config.sequence_length > model.max_sequence_length:
        raise TrainingError("Training sequence length exceeds model context")
    corpus, tokenizer = Path(corpus), Path(tokenizer)
    fingerprints = _fingerprints(corpus, tokenizer)
    encoder = load_tokenizer(tokenizer)
    if encoder.vocabulary.size != model.vocab_size:
        raise TrainingError("Tokenizer vocabulary size must match model configuration")
    train = load_corpus_split(corpus, "train")
    validation = load_corpus_split(corpus, "validation")
    if len(deduplicate_documents(train + validation)) != len(train) + len(validation):
        raise TrainingError("Training and validation documents overlap")
    if fingerprints != _fingerprints(corpus, tokenizer):
        raise TrainingError("Training inputs changed during loading")
    return TrainingInputs(
        LanguageModelingDataset(train, encoder, config.sequence_length),
        LanguageModelingDataset(validation, encoder, config.sequence_length),
        fingerprints,
    )


def run_training(
    trainer: Trainer,
    inputs: TrainingInputs,
    output: str | Path,
    *,
    until_step: int | None = None,
    resumed_from: str | None = None,
) -> TrainingState:
    config = trainer.config
    target = config.max_steps if until_step is None else until_step
    if type(target) is not int or not trainer.state.step < target <= config.max_steps:
        raise TrainingError("Training target must advance within the original horizon")
    logger = TrainingLogger(
        output,
        {
            "schema_version": 1,
            "model": asdict(trainer.model.config),
            "training": asdict(config),
            "fingerprints": inputs.fingerprints,
            "environment": environment(),
            "initial_step": trainer.state.step,
            "resumed_from": resumed_from,
        },
    )

    def on_step(state: TrainingState, metrics: StepMetrics) -> None:
        final = state.step == target
        validation = None
        if final or state.step % config.evaluation_interval == 0:
            validation = evaluate(trainer.model, inputs.validation, config.evaluation_batch_size)
        if final or validation is not None or state.step % config.log_interval == 0:
            logger.log(state, metrics, validation)
        if final or state.step % config.checkpoint_interval == 0:
            save_checkpoint(
                logger.path / "checkpoints" / f"checkpoint_{state.step:08d}",
                model=trainer.model,
                optimizer=trainer.optimizer,
                config=config,
                state=state,
                fingerprints=inputs.fingerprints,
            )

    return trainer.run(until_step=target, on_step=on_step)


def train_command(
    config_path: str,
    model_path: str,
    corpus: str,
    tokenizer: str,
    output: str,
    *,
    until_step: int | None = None,
) -> None:
    config = load_training_config(config_path)
    model_config = load_model_config(model_path)
    inputs = load_training_inputs(corpus, tokenizer, model_config, config)
    trainer = Trainer(CausalTransformer(model_config), inputs.train, config)
    run_training(trainer, inputs, output, until_step=until_step)


def resume_command(
    checkpoint: str,
    corpus: str,
    tokenizer: str,
    output: str,
    *,
    until_step: int | None = None,
) -> None:
    restored = load_checkpoint(checkpoint)
    inputs = load_training_inputs(corpus, tokenizer, restored.model.config, restored.config)
    if inputs.fingerprints != restored.fingerprints:
        raise TrainingError("Checkpoint data or tokenizer fingerprint mismatch")
    trainer = Trainer(
        restored.model,
        inputs.train,
        restored.config,
        optimizer=restored.optimizer,
        state=restored.state,
    )
    restored.restore_rng()
    run_training(trainer, inputs, output, until_step=until_step, resumed_from=checkpoint)


def evaluate_command(checkpoint: str, corpus: str, tokenizer: str) -> None:
    restored = load_checkpoint(checkpoint)
    inputs = load_training_inputs(corpus, tokenizer, restored.model.config, restored.config)
    if inputs.fingerprints != restored.fingerprints:
        raise TrainingError("Checkpoint data or tokenizer fingerprint mismatch")
    metrics = evaluate(restored.model, inputs.validation, restored.config.evaluation_batch_size)
    print(f"Validation loss: {metrics.loss:.6f}")
    print(f"Perplexity: {metrics.perplexity:.6f}")
    print(f"Validation tokens: {metrics.tokens}")
