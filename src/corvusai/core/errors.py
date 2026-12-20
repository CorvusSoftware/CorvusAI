"""Expected framework errors."""


class CorvusAIError(Exception):
    """Base error for recoverable framework failures."""


class ConfigurationError(CorvusAIError):
    """Invalid or unreadable configuration."""


class DeviceUnavailableError(CorvusAIError):
    """Requested device cannot be used."""


class PrecisionNotSupportedError(CorvusAIError):
    """Requested precision cannot be used."""
