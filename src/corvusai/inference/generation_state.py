"""Immutable public generation results and streaming events."""

from dataclasses import dataclass
from typing import Literal

StopReason = Literal["eos", "max_new_tokens", "context_limit"]


@dataclass(frozen=True, slots=True)
class GenerationResult:
    text: str
    token_ids: tuple[int, ...]
    prompt_tokens: int
    stop_reason: StopReason

    @property
    def generated_tokens(self) -> int:
        return len(self.token_ids)


@dataclass(frozen=True, slots=True)
class GenerationChunk:
    text: str
    token_id: int | None
    stop_reason: StopReason | None = None
