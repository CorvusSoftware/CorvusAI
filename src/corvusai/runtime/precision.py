"""Numerical precision selection with a small real operation probe."""

import torch

from corvusai.core.errors import PrecisionNotSupportedError

_DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def resolve_precision(requested_precision: str, device: torch.device) -> torch.dtype:
    """Use FP32 for auto and require an actual finite matmul for explicit types.

    Passing the operation probe does not establish full training compatibility.
    """
    name = "float32" if requested_precision == "auto" else requested_precision
    if name not in _DTYPES:
        raise PrecisionNotSupportedError(f"Unknown precision: {requested_precision}")
    dtype = _DTYPES[name]
    try:
        sample = torch.ones((2, 2), dtype=dtype, device=device)
        result = sample @ sample
        if result.dtype != dtype or not bool(torch.all(result == 2).item()):
            raise PrecisionNotSupportedError(f"Incorrect {name} calculation on {device}")
    except (RuntimeError, NotImplementedError, TypeError) as exc:
        raise PrecisionNotSupportedError(f"Precision {name} is unavailable on {device}") from exc
    return dtype
