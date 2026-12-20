"""Session-local, bounded key/value state for cached reference inference."""

import torch

from corvusai.core.errors import ModelError
from corvusai.models.configuration import ModelConfig

LayerKV = tuple[torch.Tensor, torch.Tensor]


class KVCache:
    """Store only original GQA heads, with one entry per Transformer layer.

    A cache belongs to one generation and one model instance with fixed weights.
    """

    def __init__(self, config: ModelConfig, capacity: int | None = None) -> None:
        if capacity is None:
            capacity = config.max_sequence_length
        if type(capacity) is not int or not 1 <= capacity <= config.max_sequence_length:
            raise ModelError("KV cache capacity must be within the model context")
        self._config = config
        self._capacity = capacity
        self._length = 0
        self._owner: object | None = None
        self._layers: tuple[LayerKV, ...] = ()

    @property
    def length(self) -> int:
        return self._length

    @property
    def capacity(self) -> int:
        return self._capacity

    def begin(self, owner: object, config: ModelConfig, length: int) -> None:
        """Validate a new chunk before any layer computation."""
        if config != self._config or (self._owner is not None and owner is not self._owner):
            raise ModelError("KV cache belongs to a different model")
        if type(length) is not int or not 1 <= length <= self.capacity - self.length:
            raise ModelError("KV cache context capacity exceeded")

    def layer(self, index: int) -> LayerKV | None:
        if type(index) is not int or not 0 <= index < self._config.num_layers:
            raise ModelError("Invalid KV cache layer index")
        return self._layers[index] if self._layers else None

    def commit(self, owner: object, layers: tuple[LayerKV, ...], length: int) -> None:
        """Publish all layers only after their successful computation."""
        self.begin(owner, self._config, length)
        if len(layers) != self._config.num_layers:
            raise ModelError("KV cache layer count mismatch")
        expected = (
            1,
            self._config.num_key_value_heads,
            self.length + length,
            self._config.head_dim,
        )
        for key, value in layers:
            if any(
                tensor.shape != expected
                or tensor.device.type != "cpu"
                or tensor.dtype != torch.float32
                or tensor.requires_grad
                for tensor in (key, value)
            ):
                raise ModelError("Invalid KV cache tensor shape, device or dtype")
        self._layers = layers
        self._length += length
        self._owner = owner
