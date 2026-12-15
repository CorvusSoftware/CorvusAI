"""Original example code for a tiny local training corpus."""

def average_measurements(values: list[float]) -> float:
    """Return the arithmetic mean of a nonempty list of measurements."""
    if not values:
        raise ValueError("At least one measurement is required")
    return sum(values) / len(values)

