"""Compatibility entry point for the optional contextual model experiment.

New code should import corvusai.experiments.model_pilot.
"""

from corvusai.experiments.model_pilot import (
    FAMILIES,
    GOAL,
    SPLITS,
    Task,
    build_dataset,
    build_tasks,
    evaluate,
    main,
    run_pilot,
)

__all__ = [
    "FAMILIES", "GOAL", "SPLITS", "Task", "build_dataset", "build_tasks",
    "evaluate", "main", "run_pilot",
]


if __name__ == "__main__":
    main()
