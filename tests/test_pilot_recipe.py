import math

import pytest
import torch

from tor.models.base import Recipe
from tor.signal.recipe import pilot_recipe
from tor.train import train_epochs


def test_epochs_small_support():
    recipe, epochs = pilot_recipe("full", n_train=10, batch_size=128)
    assert epochs == 100
    assert recipe.lr == 1e-4
    assert recipe.weight_decay == 0.01
    assert recipe.schedule == "warmup_cosine"
    assert recipe.warmup_frac == 0.1


def test_epochs_large_pool():
    _, epochs = pilot_recipe("lora", n_train=6249, batch_size=16)
    assert math.ceil(6249 / 16) == 391
    assert epochs == 10


def test_epochs_mid():
    _, epochs = pilot_recipe("head", n_train=320, batch_size=16)
    assert epochs == 25


def test_lr_by_mode():
    assert [
        pilot_recipe(mode, 10, 8)[0].lr
        for mode in ("head", "lora", "full", "scratch")
    ] == [1e-3, 5e-4, 1e-4, 1e-4]


def test_unknown_mode_raises():
    with pytest.raises(ValueError):
        pilot_recipe("probe", 10, 8)


def test_warmup_cosine_lr_trace():
    torch.manual_seed(0)
    model = torch.nn.Linear(3, 2)
    X = torch.randn(10, 3, generator=torch.Generator().manual_seed(1))
    y = torch.randint(0, 2, (10,), generator=torch.Generator().manual_seed(2))
    base_lr = 1e-2
    recipe = Recipe(
        lr=base_lr,
        weight_decay=0.0,
        epochs=4,
        batch_size=2,
        warmup_frac=0.1,
        schedule="warmup_cosine",
    )

    result = train_epochs(model, X, y, recipe, 4, "cpu", amp=False, seed=3)

    assert len(result.lrs) == 20
    assert result.lrs[1] == pytest.approx(base_lr)
    assert all(a >= b for a, b in zip(result.lrs[1:], result.lrs[2:]))
    assert result.lrs[-1] < 0.01 * base_lr


def test_constant_schedule_unchanged():
    torch.manual_seed(0)
    model = torch.nn.Linear(3, 2)
    X = torch.randn(10, 3, generator=torch.Generator().manual_seed(1))
    y = torch.randint(0, 2, (10,), generator=torch.Generator().manual_seed(2))
    base_lr = 1e-2
    recipe = Recipe(lr=base_lr, weight_decay=0.0, epochs=2, batch_size=2)

    result = train_epochs(model, X, y, recipe, 2, "cpu", amp=False, seed=3)

    assert recipe.schedule == "constant"
    assert result.lrs == pytest.approx([base_lr] * 10)
