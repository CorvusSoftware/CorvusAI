"""Counters at complete optimizer update boundaries."""

from dataclasses import dataclass, fields

from corvusai.core.errors import TrainingError


@dataclass(frozen=True, slots=True)
class TrainingState:
    step: int = 0
    epoch: int = 0
    offset: int = 0
    tokens_seen: int = 0
    micro_batches: int = 0

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if type(value) is not int or value < 0:
                raise TrainingError(f"{field.name} must be a nonnegative integer")
        if self.step > self.micro_batches or self.micro_batches > self.tokens_seen:
            raise TrainingError("Inconsistent training counters")
