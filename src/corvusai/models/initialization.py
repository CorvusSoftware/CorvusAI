"""CPU initialization that preserves the caller's random state."""

from collections.abc import Iterator
from contextlib import contextmanager

import torch


@contextmanager
def seeded_cpu_initialization(seed: int) -> Iterator[None]:
    # Only the CPU generator is seeded; no accelerator is initialized.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        yield
