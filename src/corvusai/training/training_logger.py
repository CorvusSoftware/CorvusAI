"""Exclusive local run directory and structured JSONL metrics."""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from corvusai.core.errors import TrainingError
from corvusai.evaluation.metrics import EvaluationMetrics
from corvusai.training.trainer import StepMetrics
from corvusai.training.training_state import TrainingState


class TrainingLogger:
    def __init__(self, path: str | Path, metadata: dict[str, Any]) -> None:
        self.path = Path(path)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.mkdir()
            (self.path / "checkpoints").mkdir()
            (self.path / "run.json").write_text(
                json.dumps(metadata, allow_nan=False, sort_keys=True, indent=2) + "\n",
                encoding="utf-8",
            )
            (self.path / "metrics.jsonl").touch(exist_ok=False)
        except (OSError, ValueError, TypeError) as exc:
            raise TrainingError(f"Cannot create run directory: {exc}") from exc

    def log(
        self,
        state: TrainingState,
        metrics: StepMetrics,
        validation: EvaluationMetrics | None = None,
    ) -> None:
        record = {**asdict(state), **asdict(metrics)}
        if validation is not None:
            record.update(
                validation_loss=validation.loss,
                validation_perplexity=validation.perplexity,
                validation_tokens=validation.tokens,
            )
        try:
            with (self.path / "metrics.jsonl").open("a", encoding="utf-8") as file:
                file.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
        except (OSError, ValueError) as exc:
            raise TrainingError(f"Cannot write training metrics: {exc}") from exc
        message = (
            f"Step {state.step} | loss {metrics.train_loss:.6f} | "
            f"lr {metrics.learning_rate:.6g} | tokens {state.tokens_seen}"
        )
        if validation is not None:
            message += f" | validation loss {validation.loss:.6f}"
        print(message, flush=True)
