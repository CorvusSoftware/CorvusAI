"""CPU FP32 reference trainer with complete-update boundaries."""

import random
from collections.abc import Callable
from dataclasses import dataclass

import torch

from corvusai.core.errors import TrainingError
from corvusai.data.datasets.batch_iterator import BatchIterator
from corvusai.data.datasets.language_modeling_dataset import LanguageModelingDataset
from corvusai.evaluation.metrics import summarize_loss
from corvusai.models.transformer.causal_transformer import CausalTransformer
from corvusai.training.configuration import TrainingConfig
from corvusai.training.loss import token_loss
from corvusai.training.optimizer import create_optimizer
from corvusai.training.scheduler import learning_rate_at
from corvusai.training.training_state import TrainingState


@dataclass(frozen=True, slots=True)
class StepMetrics:
    train_loss: float
    gradient_norm: float
    learning_rate: float
    tokens: int


class Trainer:
    def __init__(
        self,
        model: CausalTransformer,
        dataset: LanguageModelingDataset,
        config: TrainingConfig,
        *,
        optimizer: torch.optim.AdamW | None = None,
        state: TrainingState | None = None,
    ) -> None:
        self.model = model
        self.config = config
        self.state = state if state is not None else TrainingState()
        self._fresh = state is None
        if (
            config.sequence_length != dataset.sequence_length
            or config.sequence_length > model.config.max_sequence_length
            or self.state.step > config.max_steps
            or self.state.micro_batches != self.state.step * config.gradient_accumulation_steps
            or (self.state.step > 0 and optimizer is None)
        ):
            raise TrainingError("Incompatible model, dataset or training state")
        batches_per_epoch = (len(dataset) + config.batch_size - 1) // config.batch_size
        if (
            self.state.offset >= len(dataset)
            or self.state.offset % config.batch_size
            or self.state.micro_batches
            != self.state.epoch * batches_per_epoch + self.state.offset // config.batch_size
            or self.state.tokens_seen
            > self.state.micro_batches * config.batch_size * config.sequence_length
        ):
            raise TrainingError("Training cursor does not match completed micro-batches")
        self.optimizer = optimizer if optimizer is not None else create_optimizer(model, config)
        parameters = [p for group in self.optimizer.param_groups for p in group["params"]]
        expected = [p for p in model.parameters() if p.requires_grad]
        if len(parameters) != len(expected) or {id(p) for p in parameters} != {
            id(p) for p in expected
        }:
            raise TrainingError("Optimizer parameters must match the model")
        self.batches = BatchIterator(
            dataset,
            config.batch_size,
            config.seed,
            epoch=self.state.epoch,
            offset=self.state.offset,
        )
        self._failed = False

    def _update(self) -> StepMetrics:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        tokens = 0
        for _ in range(self.config.gradient_accumulation_steps):
            batch = self.batches.next_batch()
            logits = self.model(batch["input_ids"], batch["attention_mask"])
            loss, count = token_loss(logits, batch["labels"])
            loss.backward()
            total_loss += float(loss.detach().item())
            tokens += count
        parameters = [p for p in self.model.parameters() if p.requires_grad]
        for parameter in parameters:
            if parameter.grad is None:
                raise TrainingError("Missing gradient")
            parameter.grad.div_(tokens)
        try:
            norm = torch.nn.utils.clip_grad_norm_(
                parameters,
                self.config.max_gradient_norm,
                error_if_nonfinite=True,
            )
        except RuntimeError as exc:
            raise TrainingError("Nonfinite gradient norm") from exc
        mean_loss = summarize_loss(total_loss, tokens).loss
        step = self.state.step + 1
        rate = learning_rate_at(self.config, step)
        for group in self.optimizer.param_groups:
            group["lr"] = rate
        self.optimizer.step()
        if any(not bool(torch.isfinite(p).all()) for p in parameters):
            raise TrainingError("Nonfinite model parameter after AdamW update")
        for state in self.optimizer.state.values():
            if any(
                isinstance(value, torch.Tensor) and not bool(torch.isfinite(value).all())
                for value in state.values()
            ):
                raise TrainingError("Nonfinite optimizer state after AdamW update")
        self.optimizer.zero_grad(set_to_none=True)
        self.state = TrainingState(
            step,
            self.batches.epoch,
            self.batches.offset,
            self.state.tokens_seen + tokens,
            self.state.micro_batches + self.config.gradient_accumulation_steps,
        )
        return StepMetrics(mean_loss, float(norm.item()), rate, tokens)

    def run(
        self,
        *,
        until_step: int | None = None,
        on_step: Callable[[TrainingState, StepMetrics], None] | None = None,
    ) -> TrainingState:
        """Run to an absolute update boundary without changing the configured horizon.

        A restored trainer requires its checkpoint RNG to be restored before this call.
        """
        target = self.config.max_steps if until_step is None else until_step
        if (
            self._failed
            or type(target) is not int
            or not self.state.step <= target <= self.config.max_steps
        ):
            raise TrainingError(
                "Invalid training target or failed trainer; restart from checkpoint"
            )
        if self._fresh and self.state.step == 0:
            torch.set_rng_state(
                torch.Generator(device="cpu").manual_seed(self.config.seed).get_state()
            )
            random.seed(self.config.seed)
            self._fresh = False
        try:
            while self.state.step < target:
                metrics = self._update()
                if on_step is not None:
                    on_step(self.state, metrics)
        except BaseException:
            self._failed = True
            self.optimizer.zero_grad(set_to_none=True)
            raise
        return self.state
