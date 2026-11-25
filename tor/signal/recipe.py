"""Training recipes for the exploratory phase-one pilot."""

from __future__ import annotations

import math

from tor.models.base import Recipe

PILOT_LR = {
    "head": 1e-3,
    "lora": 5e-4,
    "full": 1e-4,
    "scratch": 1e-4,
}
PILOT_WD = 0.01
PILOT_WARMUP = 0.1
MIN_STEPS = 500
MIN_EPOCHS = 10
MAX_EPOCHS = 100


def floor_epochs(n_train: int, batch_size: int) -> int:
    """Pilot epoch floor: min(100, max(10, ceil(500 / steps_per_epoch)))."""
    if n_train <= 0:
        raise ValueError("n_train must be positive")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    steps_per_epoch = math.ceil(n_train / batch_size)
    return min(MAX_EPOCHS, max(MIN_EPOCHS, math.ceil(MIN_STEPS / steps_per_epoch)))


def pilot_recipe(mode: str, n_train: int, batch_size: int) -> tuple[Recipe, int]:
    """Return the pilot optimizer recipe and epoch count for a fine-tuning mode."""
    try:
        lr = PILOT_LR[mode]
    except KeyError:
        raise ValueError(f"unknown pilot training mode: {mode!r}") from None
    epochs = floor_epochs(n_train, batch_size)
    recipe = Recipe(
        lr=lr,
        weight_decay=PILOT_WD,
        epochs=epochs,
        batch_size=batch_size,
        warmup_frac=PILOT_WARMUP,
        schedule="warmup_cosine",
    )
    return recipe, epochs
