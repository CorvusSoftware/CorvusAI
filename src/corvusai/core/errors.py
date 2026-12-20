"""Expected framework errors."""


class CorvusAIError(Exception):
    """Base error for recoverable framework failures."""


class ConfigurationError(CorvusAIError):
    """Invalid or unreadable configuration."""


class DeviceUnavailableError(CorvusAIError):
    """Requested device cannot be used."""


class PrecisionNotSupportedError(CorvusAIError):
    """Requested precision cannot be used."""


class DataError(CorvusAIError):
    """Invalid source, corpus or dataset."""


class TokenizerError(CorvusAIError):
    """Invalid tokenizer input or artifact."""


class ModelError(CorvusAIError):
    """Invalid model input or unsupported reference execution."""


class TrainingError(CorvusAIError):
    """Invalid training state or numerical failure."""


class CheckpointError(CorvusAIError):
    """Invalid or unreadable training checkpoint."""


class InferenceError(CorvusAIError):
    """Invalid generation request or inference state."""
