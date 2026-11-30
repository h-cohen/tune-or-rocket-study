import json
import math

import numpy as np
import pytest
import torch
from torch import nn

from tor.models.base import Recipe
from tor.runlog import RunRecord, append, new_record, read_all
from tor.train import TrainResult


class FakeClassifier(nn.Module):
    """Predicts the class code stored in x[:, 0, 0] (so inner-val accuracy is deterministic)."""

    def forward(self, x):
        labels = x[:, 0, 0].long()
        logits = torch.full((len(x), 2), -10.0, device=x.device)
        return logits.scatter(1, labels[:, None], 10.0)


class FakeAdapter:
    name = "fake"
    supports_grad_ckpt = True

    def __init__(self):
        self.load_calls = []
        self.classifier_args = None
        self.backbone = nn.Identity()

    def load(self, init):
        self.load_calls.append(init)

    def preprocess(self, X):
        return torch.as_tensor(np.asarray(X), dtype=torch.float32)

    def classifier(self, n_classes, mode, n_channels, seq_len, grad_ckpt=False, seed=0):
        self.classifier_args = (n_classes, mode, n_channels, seq_len, grad_ckpt, seed)
        model = FakeClassifier()
        model.backbone = self.backbone
        return model

    def default_recipe(self):
        return Recipe(lr=1e-3, weight_decay=0.0, epochs=10, batch_size=128)

    def embed(self, X):
        feats = X[:, 0, :2].clone()
        feats[:, 1] += 1.0  # a per-row non-constant second feature
        return feats


def _fixture_data():
    """16 rows, 8 per class; held-out rows 14-15; x[:, 0, 0] carries the class code."""
    labels = np.array(["a"] * 8 + ["b"] * 8)
    codes = np.where(labels == "a", 0, 1)
    X = np.zeros((len(labels), 1, 2), dtype=np.float32)
    X[:, 0, 0] = codes
    X[:, 0, 1] = np.arange(len(labels))
    return X, labels


def _install_fakes(monkeypatch):
    from tor.signal import signal2

    X, y = _fixture_data()
    adapter = FakeAdapter()
    adapter.train_calls = []
    monkeypatch.setattr(signal2, "load_train", lambda _dataset: (X, y))
    monkeypatch.setattr(signal2, "_load_split",
                        lambda _dataset: (np.arange(14), np.arange(14, 16)))
    monkeypatch.setattr(signal2, "make_adapter", lambda _model: adapter)

    def train(model, X_fit, y_fit, recipe, epochs, device, amp=True, on_epoch=None, seed=None,
              accum_steps=1, micro_batch=None):
        adapter.train_calls.append({"accum_steps": accum_steps, "micro_batch": micro_batch,
                                    "batch_size": recipe.batch_size})
        result = TrainResult([], [], False)
        for _ in range(epochs):
            result.epoch_times_s.append(0.01)
            if on_epoch is not None:
                on_epoch(result)
            result.losses.append(math.log(2))
        return result

    monkeypatch.setattr(signal2, "train_epochs", train)
    return signal2, adapter


# ---------------------------------------------------------------- splits

def test_inner_split_is_deterministic_and_disjoint_from_heldout_30():
    from tor.signal.signal2 import inner_split
    from tor.signal.split import holdout_split
    from tor.splits import support_draw

    labels = np.repeat([f"c{i}" for i in range(3)], 20)
    pool, held = holdout_split(labels, "Car")
    support = pool[support_draw(labels[pool], ("fraction", 1.0), 0, "Car")]
    fit, val = inner_split(labels[support], "Car")

    fit2, val2 = inner_split(labels[support], "Car")
    assert np.array_equal(fit, fit2) and np.array_equal(val, val2)
    assert len(np.intersect1d(fit, val)) == 0
    assert len(fit) + len(val) == len(support)
    # Rows of both inner parts come from the training portion only.
    support_rows, held_rows = set(support.tolist()), set(held.tolist())
    assert set(support[fit].tolist()) <= support_rows
    assert set(support[val].tolist()) <= support_rows
    assert not (set(support[val].tolist()) & held_rows)
    assert not (set(support[fit].tolist()) & held_rows)
    # Every class keeps rows on both sides.
    for label in np.unique(labels[support]):
        members = np.flatnonzero(labels[support] == label)
        assert len(np.intersect1d(members, fit)) > 0
        assert len(np.intersect1d(members, val)) > 0


def test_random_init_seed_is_derived_from_cell_seed():
    from tor.signal.signal2 import random_init_seed

    assert random_init_seed(0) == random_init_seed(0)
    assert random_init_seed(0) != random_init_seed(1)
    assert 0 <= random_init_seed(0) < 2 ** 64


# ---------------------------------------------------------------- selection

def test_select_config_tie_breaks_smaller_lr_then_fewer_epochs():
    from tor.signal.signal2 import select_config

    candidates = [
        {"lr": 3e-5, "epochs": 10, "best_epoch": 7, "best_inner_val_accuracy": 0.60},
        {"lr": 3e-5, "epochs": 30, "best_epoch": 9, "best_inner_val_accuracy": 0.60},
        {"lr": 1e-4, "epochs": 10, "best_epoch": 7, "best_inner_val_accuracy": 0.60},
        {"lr": 1e-4, "epochs": 30, "best_epoch": 7, "best_inner_val_accuracy": 0.70},
    ]
    assert select_config(candidates)["lr"] == 1e-4
    assert select_config(candidates)["epochs"] == 30
    assert select_config(candidates[:3])["lr"] == 3e-5
    assert select_config(candidates[:3])["epochs"] == 10
    with pytest.raises(ValueError):
        select_config([{"lr": 1e-4, "epochs": 10, "best_epoch": 1,
                        "best_inner_val_accuracy": float("nan")}])
    with pytest.raises(ValueError):
        select_config([])


def test_grid_cells_have_six_configs_per_model_and_dataset():
    from tor.signal.signal2 import GRID_LRS, MODELS_E1, grid_cells

    cells = grid_cells(MODELS_E1[:1], ["A"], ("fraction", 1.0), "E1")
    assert len(cells) == 6
    assert len(grid_cells(MODELS_E1, ["A"], ("fraction", 1.0), "E1")) == 12
    assert {cell["lr"] for cell in cells} == set(GRID_LRS)
    assert {cell["epoch_multiplier"] for cell in cells} == {1, 3}
    assert all(cell["arm"] == "grid" and cell["experiment"] == "E1" for cell in cells)


def test_config_rejects_wrong_arm_or_seed():
    from tor.signal.signal2 import signal2_config

    with pytest.raises(ValueError):
        signal2_config("mantisv2", "Car", ("fraction", 1.0), "probe", 0, "E1")
    with pytest.raises(ValueError):
        signal2_config("mantisv2", "Car", ("fraction", 1.0), "tuned", 1, "E1",
                       selected_lr=1e-4, selected_epochs=10)
    with pytest.raises(ValueError):
        signal2_config("mantisv2", "Car", ("fraction", 1.0), "grid", 0, "E1")
    assert signal2_config("mantisv2", "Car", ("fraction", 1.0), "probe_random", 2, "E3")


def test_e1b_config_accepts_only_the_missing_grid_combinations():
    from tor.signal.signal2 import signal2_config

    grid = dict(lr=1e-4, epoch_multiplier=1)
    assert signal2_config("chronos-bolt-base", "Car", ("fraction", 1.0), "grid", 0, "E1b",
                          **grid)
    assert signal2_config("chronos-bolt-base", "Car", ("per_class", 5), "grid", 0, "E1b",
                          **grid)
    for model in ("moment-large", "unishape"):
        assert signal2_config(model, "Car", ("per_class", 5), "grid", 0, "E1b", **grid)
        # fraction_1.0 grid of these models already exists as E2 records: never rerun.
        with pytest.raises(ValueError):
            signal2_config(model, "Car", ("fraction", 1.0), "grid", 0, "E1b", **grid)
    with pytest.raises(ValueError):
        signal2_config("mantisv2", "Car", ("per_class", 5), "grid", 0, "E1b", **grid)
    with pytest.raises(ValueError):
        signal2_config("chronos-bolt-base", "Car", ("per_class", 5), "tuned", 0, "E1b",
                       selected_lr=1e-4, selected_epochs=10)


def test_e1b_plan_has_exact_cells_and_no_e1_e2_collisions(tmp_path):
    from tor.signal import signal2

    status = {"moment-large": {"available": True, "reason": ""},
              "unishape": {"available": True, "reason": ""}}
    datasets = ["A", "B"]
    cells = signal2.e1b_cells(datasets, status)

    # 24 per dataset: chronos 6 at fraction_1.0 + 6 at per_class_5, E2 models 6 at per_class_5.
    assert len(cells) == 48
    assert len({signal2._config_key(cell) for cell in cells}) == len(cells)
    assert all(cell["experiment"] == "E1b" and cell["arm"] == "grid" and cell["seed"] == 0
               for cell in cells)
    per_cell = {}
    for cell in cells:
        key = (cell["model"], cell["budget"])
        per_cell[key] = per_cell.get(key, 0) + 1
    assert per_cell == {("chronos-bolt-base", "fraction_1.0"): 12,
                        ("chronos-bolt-base", "per_class_5"): 12,
                        ("moment-large", "per_class_5"): 12,
                        ("unishape", "per_class_5"): 12}

    e1 = signal2.first_pass_cells(datasets, ("E1",), status)
    e2 = signal2.first_pass_cells(datasets, ("E2",), status)
    existing = {signal2._config_key(cell) for cell in e1 + e2}
    assert not existing & {signal2._config_key(cell) for cell in cells}
    assert not any(cell["model"] in ("moment-large", "unishape")
                   and cell["budget"] == "fraction_1.0" for cell in cells)
    # E1b has no retrain arm and no dependent cells.
    assert signal2.dependent_cells(datasets, ("E1b",), tmp_path / "absent.jsonl", status) == []
    assert signal2.first_pass_cells(datasets, ("E1b",), status) == cells


def test_e1c_config_accepts_only_full_data_grid():
    from tor.signal.signal2 import signal2_config

    grid = dict(lr=1e-4, epoch_multiplier=1)
    for model in ("mantisv2", "moment-base", "moment-large", "unishape"):
        assert signal2_config(model, "Car", ("fraction", 1.0), "grid", 0, "E1c", **grid)
        with pytest.raises(ValueError):
            signal2_config(model, "Car", ("per_class", 5), "grid", 0, "E1c", **grid)
    with pytest.raises(ValueError):
        signal2_config("chronos-bolt-base", "Car", ("fraction", 1.0), "grid", 0, "E1c", **grid)
    with pytest.raises(ValueError):
        signal2_config("mantisv2", "Car", ("fraction", 1.0), "tuned", 0, "E1c",
                       selected_lr=1e-4, selected_epochs=10)


def test_e1c_plan_is_full_data_grid_without_key_collisions(tmp_path):
    from tor.signal import signal2

    status = {"moment-large": {"available": True, "reason": ""},
              "unishape": {"available": True, "reason": ""}}
    datasets = ["A", "B"]
    cells = signal2.e1c_cells(datasets, status)

    # 24 per dataset: 4 models x 6 configs at fraction_1.0 only.
    assert len(cells) == 48
    assert len({signal2._config_key(cell) for cell in cells}) == len(cells)
    assert all(cell["experiment"] == "E1c" and cell["arm"] == "grid" and cell["seed"] == 0
               and cell["budget"] == "fraction_1.0" for cell in cells)
    assert {cell["model"] for cell in cells} == {"mantisv2", "moment-base", "moment-large",
                                                "unishape"}

    existing = set()
    for only in (("E1",), ("E2",), ("E1b",)):
        for cell in signal2.first_pass_cells(datasets, only, status):
            existing.add(signal2._config_key(cell))
    assert not existing & {signal2._config_key(cell) for cell in cells}
    assert signal2.first_pass_cells(datasets, ("E1c",), status) == cells
    assert signal2.dependent_cells(datasets, ("E1c",), tmp_path / "absent.jsonl", status) == []

    # An unavailable E2 adapter cannot yield a cell (E1b/E2 convention).
    partial = signal2.e1c_cells(datasets, {"moment-large": {"available": False, "reason": "x"},
                                           "unishape": {"available": True, "reason": ""}})
    assert len(partial) == 36
    assert not any(cell["model"] == "moment-large" for cell in partial)


# ---------------------------------------------------------------- E2b (pilot arms / seeds)

def _e2b_records(datasets, status, *, budgets=("fraction_1.0", "per_class_5"), ok=True):
    """Seed-0 probe/full records for every E2b (model, dataset, budget)."""
    records = []
    for model in signal2_e2b_models(status):
        for dataset in datasets:
            for budget in budgets:
                for arm in ("probe", "full"):
                    cfg = {
                        "model": model, "dataset": dataset, "budget": budget, "arm": arm,
                        "seed": 0, "grad_ckpt": False, "heldout_frac": 0.3,
                        "experiment": "E2",
                    }
                    records.append(new_record(f"e2-{len(records)}", "signal2", cfg,
                                              "ok" if ok else "oom",
                                              extra={"accuracy": 0.5}))
    return records


def signal2_e2b_models(status):
    return [model for model, info in status.items() if info.get("available")]


def test_e2b_plan_has_exact_cells_and_reuses_seed0_probe_full():
    from tor.signal import signal2

    status = {"moment-large": {"available": True, "reason": ""},
              "unishape": {"available": True, "reason": ""}}
    datasets = ["A", "B"]

    fresh = signal2.e2b_cells(datasets, status, [])
    # Per model x dataset x budget: head/lora/full x 3 seeds + probe x 2 seeds = 11.
    assert len(fresh) == 2 * 2 * 2 * 11
    assert all(cell["experiment"] == "E2b" for cell in fresh)
    assert {cell["arm"] for cell in fresh} == {"head", "lora", "full", "probe"}
    assert {(cell["arm"], cell["seed"]) for cell in fresh if cell["arm"] == "probe"} == {
        ("probe", 1), ("probe", 2)}
    assert len({signal2._config_key(cell) for cell in fresh}) == len(fresh)

    reused = signal2.e2b_cells(datasets, status, _e2b_records(datasets, status))
    # Probe seed 0 is never planned (seeds 1-2 only); full seed 0 of every group is reused.
    assert len(reused) == len(fresh) - 2 * 2 * 2
    assert not any(cell["arm"] in ("probe", "full") and cell["seed"] == 0 for cell in reused)
    assert any(cell["dataset"] == "A" and cell["arm"] == "head" and cell["seed"] == 0
               for cell in reused)
    assert {(cell["arm"], cell["seed"]) for cell in reused if cell["arm"] == "full"} == {
        ("full", 1), ("full", 2)}  # seed 0 of every group is reused
    assert len({signal2._config_key(cell) for cell in reused}) == len(reused)

    # A failed seed-0 cell is not reused: it stays in the plan.
    failed = signal2.e2b_cells(datasets, status, _e2b_records(datasets, status, ok=False))
    assert len(failed) == len(fresh)


def test_e2b_plan_never_collides_with_other_experiments(tmp_path):
    from tor.signal import signal2

    status = {"moment-large": {"available": True, "reason": ""},
              "unishape": {"available": True, "reason": ""}}
    datasets = ["A"]
    cells = signal2.e2b_cells(datasets, status, [])
    keys = {signal2._config_key(cell) for cell in cells}

    other = []
    for only in (("E1",), ("E2",), ("E1b",), ("E1c",)):
        other += signal2.first_pass_cells(datasets, only, status)
    other += signal2.dependent_cells(datasets, ("E2",), tmp_path / "absent.jsonl", status)
    assert keys.isdisjoint({signal2._config_key(cell) for cell in other})
    # E2b is planned as dependent cells; the first pass adds nothing.
    assert signal2.first_pass_cells(datasets, ("E2b",), status) == []
    assert signal2.dependent_cells(datasets, ("E2b",), tmp_path / "absent.jsonl",
                                   status) == cells


def test_e2b_config_requires_pilot_arms_and_seeds():
    from tor.signal.signal2 import signal2_config

    assert signal2_config("moment-large", "Car", ("fraction", 1.0), "head", 2, "E2b")
    assert signal2_config("unishape", "Car", ("per_class", 5), "lora", 1, "E2b")
    assert signal2_config("unishape", "Car", ("per_class", 5), "probe", 2, "E2b")
    with pytest.raises(ValueError):
        signal2_config("unishape", "Car", ("per_class", 5), "probe", 0, "E2b")
    with pytest.raises(ValueError):
        signal2_config("mantisv2", "Car", ("per_class", 5), "head", 0, "E2b")
    with pytest.raises(ValueError):
        signal2_config("unishape", "Car", ("per_class", 5), "head", 3, "E2b")
    with pytest.raises(ValueError):
        signal2_config("unishape", "Car", ("per_class", 5), "grid", 0, "E2b")


# ---------------------------------------------------------------- cells

def test_grid_cell_records_inner_val_every_epoch(monkeypatch):
    signal2, adapter = _install_fakes(monkeypatch)
    cfg = signal2.signal2_config("mantisv2", "Car", ("fraction", 1.0), "grid", 0, "E1",
                                 lr=1e-4, epoch_multiplier=1)

    rec = signal2.run_cell(cfg, "cpu")

    assert rec.status == "ok" and rec.kind == "signal2"
    assert rec.run_id.startswith("signal2-Car-fraction_1.0-grid-")
    assert rec.config == cfg
    assert rec.extra["recipe"]["epochs"] == signal2.floor_epochs(14, 128)
    assert len(rec.extra["inner_val_accuracy"]) == rec.extra["epochs"]
    assert rec.extra["best_inner_val_accuracy"] == 1.0
    assert rec.extra["best_epoch"] == 1
    assert rec.extra["inner_val"]["n_train"] == 11 and rec.extra["inner_val"]["n_val"] == 3
    assert rec.extra["accuracy"] == 1.0
    assert adapter.classifier_args[1] == "full"


def test_per_class_grid_cell_has_no_inner_validation(monkeypatch):
    signal2, _ = _install_fakes(monkeypatch)
    cfg = signal2.signal2_config("moment-base", "Car", ("per_class", 5), "grid", 0, "E1",
                                 lr=3e-5, epoch_multiplier=3)

    rec = signal2.run_cell(cfg, "cpu")

    assert rec.status == "ok"
    assert "inner_val_accuracy" not in rec.extra and "inner_val" not in rec.extra
    assert rec.extra["n_train"] == 10
    assert rec.extra["epochs"] == 3 * signal2.floor_epochs(10, 128)


def test_e1b_fraction_grid_cell_skips_inner_validation(monkeypatch):
    signal2, _ = _install_fakes(monkeypatch)
    cfg = signal2.signal2_config("chronos-bolt-base", "Car", ("fraction", 1.0), "grid", 0,
                                 "E1b", lr=3e-5, epoch_multiplier=3)

    rec = signal2.run_cell(cfg, "cpu")

    assert rec.status == "ok"
    assert "inner_val_accuracy" not in rec.extra and "inner_val" not in rec.extra
    assert "best_inner_val_accuracy" not in rec.extra and "best_epoch" not in rec.extra
    assert rec.extra["n_train"] == 14  # the full training portion, no 80/20 hold-out
    assert rec.extra["epochs"] == 3 * signal2.floor_epochs(14, 128)


def test_e1c_fraction_grid_cell_skips_inner_validation(monkeypatch):
    signal2, _ = _install_fakes(monkeypatch)
    cfg = signal2.signal2_config("mantisv2", "Car", ("fraction", 1.0), "grid", 0,
                                 "E1c", lr=3e-5, epoch_multiplier=3)

    rec = signal2.run_cell(cfg, "cpu")

    assert rec.status == "ok"
    assert "inner_val_accuracy" not in rec.extra and "inner_val" not in rec.extra
    assert "best_inner_val_accuracy" not in rec.extra and "best_epoch" not in rec.extra
    assert rec.extra["n_train"] == 14  # 100% of the training pool, no 80/20 hold-out
    assert rec.extra["epochs"] == 3 * signal2.floor_epochs(14, 128)


def test_e2b_head_and_lora_cells_use_the_pilot_recipe(monkeypatch):
    signal2, adapter = _install_fakes(monkeypatch)

    head = signal2.run_cell(signal2.signal2_config("moment-large", "Car", ("fraction", 1.0),
                                                   "head", 1, "E2b"), "cpu")
    assert head.status == "ok"
    assert head.extra["recipe"]["lr"] == 1e-3
    assert head.extra["recipe"]["epochs"] == signal2.floor_epochs(14, 128)
    assert adapter.classifier_args[1] == "head"
    assert "ft_tabpfn" not in head.extra

    adapter.classifier_args = None
    lora = signal2.run_cell(signal2.signal2_config("unishape", "Car", ("per_class", 5),
                                                   "lora", 2, "E2b"), "cpu")
    assert lora.status == "ok"
    assert lora.extra["recipe"]["lr"] == 5e-4
    assert lora.extra["recipe"]["epochs"] == signal2.floor_epochs(10, 128)
    assert adapter.classifier_args[1] == "lora"


def test_e2b_full_cell_derives_signal2_ft_tabpfn(monkeypatch):
    signal2, adapter = _install_fakes(monkeypatch)
    seen = {}

    def fake_ft(adapter_, model, Xtr, ytr, Xho, yho, n_classes, dev, extra, batch=None):
        seen["batch"] = batch
        extra["ft_tabpfn"] = {"status": "ok", "accuracy": 0.75, "wall_s": 0.1}

    monkeypatch.setattr(signal2, "_run_ft_tabpfn", fake_ft)
    cfg = signal2.signal2_config("moment-large", "Car", ("fraction", 1.0), "full", 2, "E2b")

    rec = signal2.run_cell(cfg, "cpu")

    assert rec.status == "ok" and rec.kind == "signal2"
    assert rec.extra["recipe"]["lr"] == 1e-4
    assert rec.extra["ft_tabpfn"]["accuracy"] == 0.75
    assert seen["batch"] == signal2.EVAL_BATCH
    assert adapter.classifier_args[1] == "full"

    records = signal2.split_ft_tabpfn(rec, kind="signal2")
    assert [item.config["arm"] for item in records] == ["full", "ft_tabpfn"]
    ft = records[1]
    assert ft.kind == "signal2" and ft.status == "ok"
    assert ft.config == {**cfg, "arm": "ft_tabpfn"}
    assert ft.extra["from_full_run_id"] == rec.run_id


def test_e2b_probe_cell_uses_the_seed_matched_probe(monkeypatch):
    signal2, adapter = _install_fakes(monkeypatch)
    cfg = signal2.signal2_config("unishape", "Car", ("fraction", 1.0), "probe", 2, "E2b")

    rec = signal2.run_cell(cfg, "cpu")

    assert rec.status == "ok"
    assert adapter.load_calls == ["pretrained"]
    assert rec.extra["support_draw"] == 2
    assert rec.extra["probe"] == signal2.PROBE_TEXT


def test_tuned_cell_uses_selected_lr_and_epochs(monkeypatch):
    signal2, adapter = _install_fakes(monkeypatch)
    cfg = signal2.signal2_config("mantisv2", "Car", ("per_class", 5), "tuned", 0, "E1",
                                 selected_lr=3e-4, selected_epochs=3)

    rec = signal2.run_cell(cfg, "cpu")

    assert rec.status == "ok"
    assert rec.extra["recipe"]["lr"] == 3e-4
    assert rec.extra["recipe"]["epochs"] == 3
    assert rec.extra["selection"] == {"lr": 3e-4, "epochs": 3, "source_budget": "fraction_1.0"}
    assert adapter.load_calls == ["pretrained"]


def test_oom_accum_cell_keeps_config_and_uses_micro_batches(monkeypatch):
    from tor.runlog import config_hash

    signal2, adapter = _install_fakes(monkeypatch)
    cfg = signal2.signal2_config("unishape", "Car", ("fraction", 1.0), "grid", 0, "E2",
                                 lr=1e-4, epoch_multiplier=1)

    rec = signal2.run_cell(cfg, "cpu", oom_accum={"k": 2})

    assert rec.status == "ok"
    # A recovery, not a new config: same config object and same hash/key as the OOM record.
    assert rec.config == cfg and rec.config_hash == config_hash(cfg)
    assert rec.extra["oom_accum"] == {
        "k": 2, "batch_size": 128, "micro_batch": 64, "eval_batch": 128, "grad_ckpt": True,
        "method": signal2.OOM_ACCUM_METHOD, "note": signal2.OOM_ACCUM_NOTE,
    }
    assert adapter.classifier_args[4] is True  # grad checkpointing switched on
    assert adapter.train_calls == [{"accum_steps": 2, "micro_batch": 64, "batch_size": 128}]
    # Effective batch and schedule length are those of the original cell.
    assert rec.extra["recipe"]["batch_size"] == 128
    assert rec.extra["recipe"]["epochs"] == signal2.floor_epochs(14, 128)
    assert len(rec.extra["losses"]) == rec.extra["recipe"]["epochs"]


def test_oom_accum_without_grad_ckpt_support_uses_chunking_only(monkeypatch):
    signal2, adapter = _install_fakes(monkeypatch)
    adapter.supports_grad_ckpt = False
    cfg = signal2.signal2_config("mantisv2", "Car", ("fraction", 1.0), "grid", 0, "E1",
                                 lr=1e-4, epoch_multiplier=1)

    rec = signal2.run_cell(cfg, "cpu", oom_accum={"k": 2})

    # The adapter cannot checkpoint: the recovery is chunking only and never claims otherwise.
    assert rec.status == "ok"
    assert adapter.classifier_args[4] is False
    assert rec.extra["oom_accum"]["grad_ckpt"] is False
    assert adapter.train_calls == [{"accum_steps": 2, "micro_batch": 64, "batch_size": 128}]


def test_oom_accum_probe_arm_records_true_fields(monkeypatch):
    signal2, _adapter = _install_fakes(monkeypatch)
    cfg = signal2.signal2_config("unishape", "Car", ("fraction", 1.0), "probe", 0, "E2")

    rec = signal2.run_cell(cfg, "cpu", oom_accum={"k": 4})

    assert rec.status == "ok"
    # The probe arm builds no module: nothing is checkpointed, and the eval batch shrank.
    assert rec.extra["oom_accum"] == {"k": 4, "eval_batch": 64, "grad_ckpt": False}


def test_oom_accum_probe_random_records_true_fields(monkeypatch):
    signal2, _adapter = _install_fakes(monkeypatch)
    cfg = signal2.signal2_config("chronos-bolt-base", "Car", ("fraction", 1.0),
                                 "probe_random", 1, "E3")

    rec = signal2.run_cell(cfg, "cpu", oom_accum={"k": 2})

    assert rec.status == "ok"
    assert rec.extra["oom_accum"] == {"k": 2, "eval_batch": 128, "grad_ckpt": False}


def test_oom_accum_batches_shrink_training_and_eval_batches(monkeypatch):
    from tor.signal.signal2 import ACCUM_KS, _accum_batches

    # The ladder extends to 64: the k-independent retained activations of the split
    # step (~5.1 GiB for unishape/HandOutlines) leave only micro-batch-sized headroom,
    # so cells whose chunked transformer stage still OOMs at k=8 escalate further.
    assert ACCUM_KS == (2, 4, 8, 16, 32, 64)
    assert _accum_batches(None, 512) == (1, None, 256)
    assert _accum_batches({"k": 2}, 512) == (2, 256, 128)
    assert _accum_batches({"k": 4}, 512) == (4, 128, 64)
    assert _accum_batches({"k": 8}, 512) == (8, 64, 32)
    assert _accum_batches({"k": 16}, 512) == (16, 32, 16)
    assert _accum_batches({"k": 32}, 512) == (32, 16, 8)
    assert _accum_batches({"k": 64}, 512) == (64, 8, 4)
    with pytest.raises(ValueError):
        _accum_batches({"k": 1}, 512)


def test_probe_random_cell_reinitialises_and_records_seed(monkeypatch):
    signal2, adapter = _install_fakes(monkeypatch)
    cfg = signal2.signal2_config("chronos-bolt-base", "Car", ("fraction", 1.0), "probe_random",
                                 1, "E3")

    rec = signal2.run_cell(cfg, "cpu")

    assert rec.status == "ok"
    assert adapter.load_calls == [("random", signal2.random_init_seed(1))]
    assert rec.extra["random_init_seed"] == signal2.random_init_seed(1)
    assert 0.0 <= rec.extra["accuracy"] <= 1.0


def test_embed_checked_rejects_constant_and_non_finite(monkeypatch):
    signal2, _ = _install_fakes(monkeypatch)
    X = torch.zeros(4, 1, 2)

    class Constant:
        _backbone = None

        def embed(self, batch):
            return torch.zeros(len(batch), 4)

    class NonFinite:
        _backbone = None

        def embed(self, batch):
            out = torch.zeros(len(batch), 4)
            out[:, 1] = float("nan")
            return out

    with pytest.raises(ValueError, match="constant"):
        signal2._embed_checked(Constant(), X, torch.device("cpu"), "Car")
    with pytest.raises(ValueError, match="non-finite"):
        signal2._embed_checked(NonFinite(), X, torch.device("cpu"), "Car")


# ---------------------------------------------------------------- random re-init

def _inception_state(seed: int) -> dict:
    from tor.models.inceptiontime import InceptionTime

    adapter = InceptionTime()
    adapter.load(("random", seed))
    model = adapter.classifier(3, "scratch", 1, 32, seed=seed)
    return {name: value.detach().clone() for name, value in model.state_dict().items()}


def test_random_reinit_changes_weights_and_is_seed_deterministic():
    same = _inception_state(11)
    again = _inception_state(11)
    other = _inception_state(12)

    assert same and same.keys() == other.keys()
    for name in same:
        assert torch.equal(same[name], again[name]), name
    assert any(not torch.equal(same[name], other[name]) for name in same)


# ---------------------------------------------------------------- driver

def test_oom_retry_cells_are_scoped_to_signal2(tmp_path):
    from tor.signal.signal2 import oom_retry_cells, signal2_config

    log = tmp_path / "runlog.jsonl"
    candidates = [
        signal2_config("mantisv2", "Car", ("per_class", 5), "grid", 0, "E1",
                       lr=1e-4, epoch_multiplier=1),
        signal2_config("mantisv2", "Car", ("per_class", 5), "tuned", 0, "E1",
                       selected_lr=1e-4, selected_epochs=10),
    ]
    append(new_record("s2-oom", "signal2", candidates[0], "oom"), log)
    append(new_record("pilot-oom", "pilot",
                      {**candidates[1], "arm": "full", "heldout_frac": 0.3}, "oom"), log)

    retries = oom_retry_cells(log)

    assert len(retries) == 1 and retries[0]["grad_ckpt"] is True
    assert retries[0]["arm"] == "grid" and retries[0]["lr"] == 1e-4
    append(new_record("s2-retry-ok", "signal2", retries[0], "ok"), log)
    assert oom_retry_cells(log) == []


def test_oom_accum_retry_cells_only_latest_oom(tmp_path):
    from tor.runlog import config_hash
    from tor.signal.signal2 import oom_accum_retry_cells, signal2_config

    log = tmp_path / "runlog.jsonl"
    full_a = signal2_config("unishape", "A", ("fraction", 1.0), "full", 0, "E2")
    grid_b = signal2_config("unishape", "B", ("fraction", 1.0), "grid", 0, "E2",
                            lr=1e-4, epoch_multiplier=1)
    tuned_c = signal2_config("moment-large", "C", ("fraction", 1.0), "tuned", 0, "E2",
                             selected_lr=3e-5, selected_epochs=7)
    full_d = signal2_config("unishape", "D", ("fraction", 1.0), "full", 0, "E2")
    probe_e = signal2_config("unishape", "E", ("fraction", 1.0), "probe", 0, "E2")
    probe_f = signal2_config("unishape", "F", ("fraction", 1.0), "probe", 0, "E2")

    append(new_record("a1", "signal2", full_a, "oom"), log)
    append(new_record("a2", "signal2", {**full_a, "grad_ckpt": True}, "ok"), log)
    append(new_record("b1", "signal2", grid_b, "oom"), log)
    append(new_record("b2", "signal2", {**grid_b, "grad_ckpt": True}, "oom"), log)
    append(new_record("c1", "signal2", tuned_c, "oom"), log)
    append(new_record("d1", "signal2", full_d, "ok"), log)
    append(new_record("e1", "signal2", probe_e, "oom", extra={"oom_accum": {"k": 2}}), log)
    append(new_record("e2", "signal2", {**probe_e, "grad_ckpt": True}, "oom",
                      extra={"oom_accum": {"k": 8}}), log)
    append(new_record("f1", "signal2", probe_f, "oom", extra={"oom_accum": {"k": 64}}), log)
    append(new_record("p1", "pilot", {**full_a, "heldout_frac": 0.3}, "oom"), log)

    tasks = oom_accum_retry_cells(log)
    by_dataset = {task["config"]["dataset"]: task for task in tasks}

    # A healed, D ok, F exhausted (k=64 is the ladder's top), pilot ignored; E tried
    # only k=8, so the extended ladder still offers it 16/32/64.
    assert set(by_dataset) == {"B", "C", "E"}
    # The recovery keeps the ORIGINAL cell's config (the earliest plain attempt), so its
    # config_hash equals the superseded record's and the report dedups them into one cell.
    assert by_dataset["B"]["config"] == grid_b
    assert config_hash(by_dataset["B"]["config"]) == config_hash(grid_b)
    assert by_dataset["C"]["config"] == tuned_c
    assert by_dataset["B"]["ks"] == [2, 4, 8, 16, 32, 64]
    assert by_dataset["C"]["ks"] == [2, 4, 8, 16, 32, 64]
    assert by_dataset["E"]["ks"] == [16, 32, 64]


def test_oom_accum_retry_supersedes_the_original_oom_cell_in_report_dedup(tmp_path):
    """End to end: a recovered record with the original config replaces the OOM record's
    failure in the signal2 report's per-config dedup (one cell, no stale oom count)."""
    from tor.signal.signal2 import oom_accum_retry_cells, signal2_config
    from tor.signal.signal2_report import load_cells, summarise

    log = tmp_path / "runlog.jsonl"
    cfg = signal2_config("unishape", "Car", ("fraction", 1.0), "grid", 0, "E2",
                         lr=1e-4, epoch_multiplier=1)

    append(new_record("b1", "signal2", cfg, "oom"), log)
    append(new_record("b2", "signal2", {**cfg, "grad_ckpt": True}, "oom"), log)

    before = summarise(*load_cells(log))["counts"]
    assert before["records"] == 2 and before["failed_by_status"]["oom"] == 2

    task = oom_accum_retry_cells(log)[0]
    append(new_record("b3", "signal2", task["config"], "ok",
                      extra={"accuracy": 0.9, "oom_accum": {"k": 2}}), log)

    s2, _pilot = load_cells(log)
    rows = {row["grad_ckpt"]: row for row in s2.to_dict("records")}
    # The original cell's group now resolves to the ok recovery record (it was oom before).
    assert rows[False]["status"] == "ok" and rows[False]["accuracy"] == 0.9
    assert (rows[False]["extra"] or {}).get("oom_accum", {}).get("k") == 2
    # The checkpointed retry stays its own cell (pre-existing report design); the original
    # cell no longer contributes to the oom failure count.
    counts = summarise(s2, _pilot)["counts"]
    assert counts["oom_accum_cells"] == 1
    assert counts["failed_by_status"].get("oom") == 1


def test_run_oom_accum_escalates_until_success_and_keeps_key(tmp_path):
    from tor.runlog import config_hash
    from tor.signal.signal2 import run_oom_accum, signal2_config

    log = tmp_path / "log.jsonl"
    cfg = signal2_config("unishape", "C", ("fraction", 1.0), "tuned", 0, "E2",
                         selected_lr=3e-5, selected_epochs=7)
    seen = []

    def runner_for_k(k):
        def run(one):
            seen.append(k)
            return new_record(f"run-{k}", "signal2", one,
                              "oom" if k < 4 else "ok", extra={"oom_accum": {"k": k}})
        return run

    recs = run_oom_accum([{"config": cfg, "ks": [2, 4, 8]}], runner_for_k, log, jobs=1)

    assert seen == [2, 4]  # stops at the first non-OOM attempt
    assert [r.status for r in recs] == ["oom", "ok"]
    assert all(r.config == cfg and r.config_hash == config_hash(cfg) for r in recs)
    assert [r.status for r in read_all(log)] == ["oom", "ok"]


def test_run_oom_accum_derives_ft_tabpfn_sibling(tmp_path):
    from functools import partial

    from tor.signal.pilot import split_ft_tabpfn
    from tor.signal.signal2 import KIND, run_oom_accum, signal2_config

    log = tmp_path / "log.jsonl"
    cfg = signal2_config("unishape", "C", ("fraction", 1.0), "full", 1, "E2b")

    def runner_for_k(k):
        def run(one):
            if k < 4:
                return new_record(f"run-{k}", KIND, one, "oom")
            return new_record(f"run-{k}", KIND, one, "ok",
                              extra={"ft_tabpfn": {"status": "ok", "accuracy": 0.8,
                                                   "wall_s": 0.2}})
        return run

    recs = run_oom_accum([{"config": cfg, "ks": [2, 4]}], runner_for_k, log, jobs=1,
                         kind=KIND, post=partial(split_ft_tabpfn, kind=KIND))

    # The recovered full cell emits the derived arm exactly as the non-accum path does.
    assert [(r.config["arm"], r.status) for r in recs] == [
        ("full", "oom"), ("full", "ok"), ("ft_tabpfn", "ok")]
    assert recs[-1].config == {**cfg, "arm": "ft_tabpfn"}
    assert recs[-1].kind == KIND
    assert recs[-1].extra == {"from_full_run_id": "run-4", "accuracy": 0.8}
    assert [(r.config["arm"], r.status) for r in read_all(log)] == [
        ("full", "oom"), ("full", "ok"), ("ft_tabpfn", "ok")]


def test_main_oom_retry_accum_reruns_latest_oom_cells(monkeypatch, tmp_path):
    from tor.config import Settings
    from tor.signal import signal2

    split_dir = tmp_path / "splits"
    split_dir.mkdir()
    (split_dir / "datasets.json").write_text(json.dumps({"datasets": ["D"]}))
    monkeypatch.setattr(signal2, "PILOT_SPLIT_DIR", split_dir)
    monkeypatch.setattr(signal2, "get_settings", lambda: Settings(
        phase="0", cache_dir=tmp_path, repo_root=tmp_path,
        runlog_path=tmp_path / "default.jsonl", max_gpus=1, max_cores=1,
    ))
    monkeypatch.setattr(signal2, "e2_status", lambda: {
        "moment-large": {"available": True, "reason": ""},
        "unishape": {"available": True, "reason": ""},
    })
    runlog = tmp_path / "runlog.jsonl"
    results = tmp_path / "results.jsonl"
    status_path = tmp_path / "model_status.json"
    cfg = signal2.signal2_config("unishape", "D", ("fraction", 1.0), "grid", 0, "E2",
                                 lr=1e-4, epoch_multiplier=1)
    append(new_record("s2-oom", "signal2", cfg, "oom"), runlog)

    seen = []

    def fake_isolated(*_args, **kwargs):
        run_cfg = kwargs.get("run_cfg")
        info = getattr(run_cfg, "keywords", {}).get("oom_accum")
        if info is None:  # the ordinary (non-accumulating) runner built before the branch
            return lambda one: new_record("plain", "signal2", one, "ok")
        k = info["k"]

        def runner(one):
            seen.append((k, one))
            return new_record(f"rec-{k}", "signal2", one, "ok",
                              extra={"oom_accum": {"k": k}})
        return runner

    monkeypatch.setattr(signal2, "isolated_runner", fake_isolated)

    assert signal2.main(["--oom-retry-accum", "--jobs", "1", "--runlog", str(runlog),
                         "--results", str(results), "--status", str(status_path)]) == 0

    assert seen == [(2, cfg)]
    lines = [json.loads(line) for line in results.read_text().splitlines()]
    assert len(lines) == 1 and lines[0]["params"] == cfg


def test_main_oom_retry_accum_derives_ft_tabpfn_for_e2b_full(monkeypatch, tmp_path):
    from tor.config import Settings
    from tor.signal import signal2

    split_dir = tmp_path / "splits"
    split_dir.mkdir()
    (split_dir / "datasets.json").write_text(json.dumps({"datasets": ["D"]}))
    monkeypatch.setattr(signal2, "PILOT_SPLIT_DIR", split_dir)
    monkeypatch.setattr(signal2, "get_settings", lambda: Settings(
        phase="0", cache_dir=tmp_path, repo_root=tmp_path,
        runlog_path=tmp_path / "default.jsonl", max_gpus=1, max_cores=1,
    ))
    monkeypatch.setattr(signal2, "e2_status", lambda: {
        "moment-large": {"available": True, "reason": ""},
        "unishape": {"available": True, "reason": ""},
    })
    runlog = tmp_path / "runlog.jsonl"
    results = tmp_path / "results.jsonl"
    cfg = signal2.signal2_config("unishape", "D", ("fraction", 1.0), "full", 1, "E2b")
    append(new_record("s2-e2b-oom", "signal2", cfg, "oom"), runlog)

    def fake_isolated(*_args, **kwargs):
        info = getattr(kwargs.get("run_cfg"), "keywords", {}).get("oom_accum")
        if info is None:  # the ordinary runner built before the branch
            return lambda one: new_record("plain", "signal2", one, "ok")
        k = info["k"]

        def runner(one):
            return new_record(f"rec-{k}", "signal2", one, "ok",
                              extra={"oom_accum": {"k": k},
                                     "ft_tabpfn": {"status": "ok", "accuracy": 0.8,
                                                   "wall_s": 0.2}})
        return runner

    monkeypatch.setattr(signal2, "isolated_runner", fake_isolated)

    assert signal2.main(["--oom-retry-accum", "--only", "E2b", "--jobs", "1",
                         "--runlog", str(runlog), "--results", str(results),
                         "--status", str(tmp_path / "status.json")]) == 0

    # The accumulation-recovery path runs the E2b split hook: the recovered full cell and its
    # derived ft_tabpfn arm are both logged and both written to the results file.
    assert [(rec.config["arm"], rec.status) for rec in read_all(runlog)] == [
        ("full", "oom"), ("full", "ok"), ("ft_tabpfn", "ok")]
    lines = [json.loads(line) for line in results.read_text().splitlines()]
    assert [line["params"]["arm"] for line in lines] == ["full", "ft_tabpfn"]
    assert lines[1]["params"] == {**cfg, "arm": "ft_tabpfn"}
    assert lines[1]["metrics"] == {"accuracy": 0.8}


def test_append_result_schema(tmp_path):
    from tor.signal.signal2 import append_result

    path = tmp_path / "results.jsonl"
    cfg = {"model": "moment-large", "dataset": "Car", "budget": "fraction_1.0",
           "arm": "probe", "seed": 0, "grad_ckpt": False, "heldout_frac": 0.3,
           "experiment": "E2"}
    rec = new_record("signal2-run-1", "signal2", cfg, "not_run: timeout",
                     cost={"wall_s": 4.0, "gpu_model": "Example GPU"},
                     extra={"accuracy": None})
    append_result(rec, path)

    line = json.loads(path.read_text())
    assert set(line) == {"run_id", "exp_id", "timestamp", "gpu", "models", "params", "metrics",
                         "duration_sec", "status", "notes"}
    assert line["exp_id"] == "phase1-signal2"
    assert line["params"] == cfg and line["metrics"] == {"accuracy": None}
    assert line["status"] == "error" and "not_run: timeout" in line["notes"]
    assert line["models"] == {"impl": "opencode-go/deepseek-v4.1-flash",
                              "review": "opencode-go/mimo-v2.6-pro"}


def test_dry_run_plans_all_experiments_and_builds_tuned_cells(monkeypatch, tmp_path):
    from tor.config import Settings
    from tor.signal import signal2

    split_dir = tmp_path / "splits"
    split_dir.mkdir()
    (split_dir / "datasets.json").write_text(json.dumps({"datasets": ["Small", "Large"]}))
    (split_dir / "Small.json").write_text(json.dumps({"pool": [0, 1], "heldout": [2]}))
    (split_dir / "Large.json").write_text(json.dumps({"pool": [0, 1, 2, 3], "heldout": [4]}))
    monkeypatch.setattr(signal2, "PILOT_SPLIT_DIR", split_dir)
    monkeypatch.setattr(signal2, "get_settings", lambda: Settings(
        phase="0", cache_dir=tmp_path, repo_root=tmp_path,
        runlog_path=tmp_path / "default.jsonl", max_gpus=1, max_cores=1,
    ))
    monkeypatch.setattr(signal2, "e2_status", lambda: {
        "moment-large": {"available": True, "reason": ""},
        "unishape": {"available": False, "reason": "clone missing"},
    })
    seen = []

    def fake_isolated(*_args, **kwargs):
        def runner(cfg):
            seen.append(cfg)
            extra = {"accuracy": 0.6}
            if cfg["arm"] == "grid":
                extra.update(epochs=10 * cfg["epoch_multiplier"], best_epoch=5,
                             best_inner_val_accuracy=0.5 + cfg["lr"])
            return new_record(f"dry-{len(seen)}", "signal2", cfg, "ok", extra=extra)
        return runner

    monkeypatch.setattr(signal2, "isolated_runner", fake_isolated)
    runlog = tmp_path / "runlog.jsonl"
    results = tmp_path / "results.jsonl"
    status_path = tmp_path / "model_status.json"

    assert signal2.main([
        "--dry-run", "--jobs", "1", "--runlog", str(runlog), "--results", str(results),
        "--status", str(status_path),
    ]) == 0

    assert {cfg["dataset"] for cfg in seen} == {"Large"}
    # E1: 2 models x (6 fraction + 6 per_class grid + 2 tuned) = 28
    # E2: 1 loaded model x (6 grid + 2 tuned + 2 probe + 2 full) = 12
    # E3: 3 base models + 1 loaded E2 model, 2 budgets, seed 0 = 8
    assert len(seen) == 48
    assert {cfg["experiment"] for cfg in seen} == {"E1", "E2", "E3"}
    tuned = [cfg for cfg in seen if cfg["arm"] == "tuned"]
    assert tuned and all(cfg["selected_epochs"] == 5 for cfg in tuned)
    assert not any(cfg["model"] == "unishape" for cfg in seen)
    status = json.loads(status_path.read_text())
    assert status["models"]["unishape"] == {"available": False, "reason": "clone missing"}
    assert len(results.read_text().splitlines()) == 48


def test_dry_run_only_e1b_plans_grid_cells_without_retrain(monkeypatch, tmp_path):
    from tor.config import Settings
    from tor.signal import signal2

    split_dir = tmp_path / "splits"
    split_dir.mkdir()
    (split_dir / "datasets.json").write_text(json.dumps({"datasets": ["Large"]}))
    (split_dir / "Large.json").write_text(json.dumps({"pool": [0, 1, 2, 3], "heldout": [4]}))
    monkeypatch.setattr(signal2, "PILOT_SPLIT_DIR", split_dir)
    monkeypatch.setattr(signal2, "get_settings", lambda: Settings(
        phase="0", cache_dir=tmp_path, repo_root=tmp_path,
        runlog_path=tmp_path / "default.jsonl", max_gpus=1, max_cores=1,
    ))
    monkeypatch.setattr(signal2, "e2_status", lambda: {
        "moment-large": {"available": True, "reason": ""},
        "unishape": {"available": True, "reason": ""},
    })
    seen = []

    def fake_isolated(*_args, **kwargs):
        def runner(cfg):
            seen.append(cfg)
            return new_record(f"dry-e1b-{len(seen)}", "signal2", cfg, "ok",
                              extra={"accuracy": 0.6, "epochs": 10})
        return runner

    monkeypatch.setattr(signal2, "isolated_runner", fake_isolated)
    runlog = tmp_path / "runlog.jsonl"

    assert signal2.main([
        "--dry-run", "--only", "E1b", "--jobs", "1", "--runlog", str(runlog),
        "--results", str(tmp_path / "results.jsonl"), "--status", str(tmp_path / "status.json"),
    ]) == 0

    # 6 chronos fraction + 6 chronos per_class + 6 moment-large + 6 unishape.
    assert len(seen) == 24
    assert {cfg["experiment"] for cfg in seen} == {"E1b"}
    assert {cfg["arm"] for cfg in seen} == {"grid"}


def test_dry_run_only_e2b_plans_pilot_arms_and_splits_ft_tabpfn(monkeypatch, tmp_path):
    from tor.config import Settings
    from tor.signal import signal2

    split_dir = tmp_path / "splits"
    split_dir.mkdir()
    (split_dir / "datasets.json").write_text(json.dumps({"datasets": ["Large"]}))
    (split_dir / "Large.json").write_text(json.dumps({"pool": [0, 1, 2, 3], "heldout": [4]}))
    monkeypatch.setattr(signal2, "PILOT_SPLIT_DIR", split_dir)
    monkeypatch.setattr(signal2, "get_settings", lambda: Settings(
        phase="0", cache_dir=tmp_path, repo_root=tmp_path,
        runlog_path=tmp_path / "default.jsonl", max_gpus=1, max_cores=1,
    ))
    monkeypatch.setattr(signal2, "e2_status", lambda: {
        "moment-large": {"available": True, "reason": ""},
        "unishape": {"available": True, "reason": ""},
    })
    runlog = tmp_path / "runlog.jsonl"
    results = tmp_path / "results.jsonl"
    # One completed E2 seed-0 full cell is reused, never rerun. It predates the derived arm and
    # carries no nested ft_tabpfn, so it yields no ft_tabpfn record (that cell is recorded as
    # missing for the derived arm; only cells E2b itself runs derive it).
    reused_cfg = {
        "model": "moment-large", "dataset": "Large", "budget": "fraction_1.0", "arm": "full",
        "seed": 0, "grad_ckpt": False, "heldout_frac": 0.3, "experiment": "E2",
    }
    append(new_record("e2-full-0", "signal2", reused_cfg, "ok", extra={"accuracy": 0.5}),
           runlog)
    seen = []

    def fake_isolated(*_args, **kwargs):
        def runner(cfg):
            seen.append(cfg)
            extra = {"accuracy": 0.6}
            if cfg["arm"] == "full":
                extra["ft_tabpfn"] = {"status": "ok", "accuracy": 0.7, "wall_s": 0.1}
            return new_record(f"dry-e2b-{len(seen)}", "signal2", cfg, "ok", extra=extra)
        return runner

    monkeypatch.setattr(signal2, "isolated_runner", fake_isolated)

    assert signal2.main([
        "--dry-run", "--only", "E2b", "--jobs", "1", "--runlog", str(runlog),
        "--results", str(results), "--status", str(tmp_path / "status.json"),
    ]) == 0

    # 2 models x 2 budgets x (head 3 + lora 3 + full 3 + probe 2) = 44, minus the one reused
    # full seed-0 cell = 43.
    assert len(seen) == 2 * 2 * 11 - 1
    assert {cfg["experiment"] for cfg in seen} == {"E2b"}
    assert {cfg["arm"] for cfg in seen} == {"head", "lora", "full", "probe"}
    assert {(cfg["arm"], cfg["seed"]) for cfg in seen if cfg["arm"] == "probe"} == {
        ("probe", 1), ("probe", 2)}
    assert {cfg["arm"] for cfg in seen if cfg["seed"] == 0} == {"head", "lora", "full"}
    identities = {(cfg["model"], cfg["budget"], cfg["arm"], cfg["seed"]) for cfg in seen}
    assert ("moment-large", "fraction_1.0", "full", 0) not in identities  # reused E2 cell
    assert ("unishape", "fraction_1.0", "full", 0) in identities  # nothing to reuse

    lines = [json.loads(line) for line in results.read_text().splitlines()]
    planned_full = {(cfg["model"], cfg["budget"], cfg["seed"]) for cfg in seen
                    if cfg["arm"] == "full"}
    derived = {(line["params"]["model"], line["params"]["budget"], line["params"]["seed"])
               for line in lines if line["params"]["arm"] == "ft_tabpfn"}
    # main() wires the split hook: every full cell run by E2b yields its ft_tabpfn sibling,
    # and nothing else does.
    assert len(planned_full) == 11
    assert derived == planned_full
    assert ("moment-large", "fraction_1.0", 0) not in derived
    assert len(lines) == len(seen) + len(planned_full)
    assert all(line["exp_id"] == "phase1-signal2" for line in lines)
    # The reused E2 record is untouched and unrerun.
    logged = read_all(runlog)
    assert logged[0].run_id == "e2-full-0" and logged[0].config == reused_cfg
    assert not any(cfg.get("experiment") == "E2" for cfg in seen)



# ---------------------------------------------------------------- --retry-failed / run_plan force

def _retry_cfg(arm="lora", seed=0, experiment="E2b", model="unishape", dataset="D",
               budget="fraction_1.0", grad_ckpt=False):
    from tor.signal.signal2 import signal2_config

    return signal2_config(model, dataset, (("fraction", 1.0) if budget == "fraction_1.0"
                                           else ("per_class", 5)), arm, seed, experiment,
                          grad_ckpt=grad_ckpt)


def test_retry_failed_targets_latest_error_and_oom_cells_with_the_original_config(tmp_path):
    from tor.signal import signal2

    runlog = tmp_path / "runlog.jsonl"
    # A cell whose latest record is `error` after an earlier `oom`: unreachable by both the
    # plain plan (the `oom` record's hash counts as done) and `--oom-retry-accum`.
    errored = _retry_cfg(arm="head", seed=0)
    append(new_record("a1", "signal2", errored, "oom"), runlog)
    append(new_record("a2", "signal2", errored, "error",
                      extra={"oom_accum": {"k": 2}}), runlog)
    # Latest `oom` at k=4: the ladder continues, it does not restart.
    oomed = _retry_cfg(arm="lora", seed=2)
    append(new_record("b1", "signal2", oomed, "oom",
                      extra={"oom_accum": {"k": 4}}), runlog)
    # Finished and non-retryable states stay out.
    append(new_record("c1", "signal2", _retry_cfg(arm="full", seed=1), "ok"), runlog)
    append(new_record("d1", "signal2", _retry_cfg(arm="probe", seed=1), "diverged"), runlog)
    # A derived arm is not a cell of its own, and another experiment is out of scope.
    full = _retry_cfg(arm="full", seed=2)
    append(new_record("e1", "signal2", {**full, "arm": "ft_tabpfn"}, "error",
                      extra={"from_full_run_id": "x"}), runlog)
    append(new_record("f1", "signal2", _retry_cfg(arm="probe", seed=0, experiment="E2"),
                      "error"), runlog)

    tasks = signal2.retry_failed_tasks(runlog, ("E2b",))

    by_arm = {task["config"]["arm"]: task for task in tasks}
    assert len(tasks) == 2 and set(by_arm) == {"head", "lora"}
    # The original (planned, non-checkpointed) config is retried, never the failed retry's.
    assert by_arm["head"]["config"] == errored and not by_arm["head"]["config"]["grad_ckpt"]
    assert by_arm["head"]["ks"] == list(signal2.ACCUM_KS)  # `error`: restart the ladder
    assert by_arm["lora"]["config"] == oomed
    assert by_arm["lora"]["ks"] == [k for k in signal2.ACCUM_KS if k > 4]  # `oom`: escalate
    assert all(task["config"]["experiment"] == "E2b" for task in tasks)


def test_main_retry_failed_reruns_through_the_accumulation_ladder(monkeypatch, tmp_path):
    from tor.config import Settings
    from tor.signal import signal2

    split_dir = tmp_path / "splits"
    split_dir.mkdir()
    (split_dir / "datasets.json").write_text(json.dumps({"datasets": ["D"]}))
    monkeypatch.setattr(signal2, "PILOT_SPLIT_DIR", split_dir)
    monkeypatch.setattr(signal2, "get_settings", lambda: Settings(
        phase="0", cache_dir=tmp_path, repo_root=tmp_path,
        runlog_path=tmp_path / "default.jsonl", max_gpus=1, max_cores=1,
    ))
    monkeypatch.setattr(signal2, "e2_status", lambda: {
        "moment-large": {"available": True, "reason": ""},
        "unishape": {"available": True, "reason": ""},
    })
    runlog = tmp_path / "runlog.jsonl"
    results = tmp_path / "results.jsonl"
    cfg = _retry_cfg(arm="full", seed=1)
    append(new_record("s2-oom", "signal2", cfg, "oom"), runlog)
    append(new_record("s2-err", "signal2", cfg, "error",
                      extra={"oom_accum": {"k": 2}}), runlog)

    seen = []

    def fake_isolated(*_args, **kwargs):
        info = getattr(kwargs.get("run_cfg"), "keywords", {}).get("oom_accum")
        if info is None:  # the ordinary runner built before the branch must not be used
            return lambda one: new_record("plain", "signal2", one, "ok")
        k = info["k"]

        def runner(one):
            seen.append((k, one))
            return new_record(f"rec-{k}", "signal2", one, "ok",
                              extra={"oom_accum": {"k": k},
                                     "ft_tabpfn": {"status": "ok", "accuracy": 0.8,
                                                   "wall_s": 0.2}})
        return runner

    monkeypatch.setattr(signal2, "isolated_runner", fake_isolated)

    assert signal2.main(["--retry-failed", "--only", "E2b", "--jobs", "1",
                         "--runlog", str(runlog), "--results", str(results),
                         "--status", str(tmp_path / "status.json")]) == 0

    # The error cell restarts at k=2 with its original config, and the chain's stage-2 recipe
    # is what runs (accumulation + the E2b split hook for the derived arm).
    assert seen == [(2, cfg)]
    logged = [(rec.config["arm"], rec.status) for rec in read_all(runlog)]
    assert logged == [("full", "oom"), ("full", "error"), ("full", "ok"), ("ft_tabpfn", "ok")]
    lines = [json.loads(line) for line in results.read_text().splitlines()]
    assert [line["params"]["arm"] for line in lines] == ["full", "ft_tabpfn"]


def test_retry_failed_dry_run_prints_the_plan_and_runs_nothing(monkeypatch, tmp_path, capsys):
    from tor.config import Settings
    from tor.signal import signal2

    split_dir = tmp_path / "splits"
    split_dir.mkdir()
    (split_dir / "datasets.json").write_text(json.dumps({"datasets": ["D"]}))
    monkeypatch.setattr(signal2, "PILOT_SPLIT_DIR", split_dir)
    monkeypatch.setattr(signal2, "get_settings", lambda: Settings(
        phase="0", cache_dir=tmp_path, repo_root=tmp_path,
        runlog_path=tmp_path / "default.jsonl", max_gpus=1, max_cores=1,
    ))
    monkeypatch.setattr(signal2, "e2_status", lambda: {
        "moment-large": {"available": True, "reason": ""},
        "unishape": {"available": True, "reason": ""},
    })
    runlog = tmp_path / "runlog.jsonl"
    append(new_record("s2-err", "signal2", _retry_cfg(arm="full", seed=1), "error",
                      extra={"oom_accum": {"k": 2}}), runlog)
    seen = []

    def fake_isolated(*_args, **kwargs):
        return lambda one: seen.append(one)

    monkeypatch.setattr(signal2, "isolated_runner", fake_isolated)
    results = tmp_path / "results.jsonl"

    assert signal2.main(["--dry-run", "--retry-failed", "--only", "E2b", "--jobs", "1",
                         "--runlog", str(runlog), "--results", str(results),
                         "--status", str(tmp_path / "status.json")]) == 0

    out = capsys.readouterr().out
    assert seen == []  # a plan, not a GPU pass
    assert "plan (retry-failed): 1 primary cell(s), 1 derived ft_tabpfn record(s)" in out
    assert "ladder k=[2, 4, 8, 16, 32, 64]" in out
    assert not results.exists()


def test_retry_failed_and_oom_retry_accum_are_exclusive(tmp_path):
    from tor.signal import signal2

    with pytest.raises(SystemExit):
        signal2.main(["--retry-failed", "--oom-retry-accum", "--runlog",
                      str(tmp_path / "runlog.jsonl"), "--status", str(tmp_path / "s.json")])


def test_run_plan_force_reruns_done_cells(tmp_path):
    from tor.signal.run import run_plan

    runlog = tmp_path / "runlog.jsonl"
    cfg = {"dataset": "D", "budget": "per_class_5", "arm": "full", "seed": 0}
    append(new_record("done", "signal2", cfg, "ok"), runlog)
    calls = []

    def runner(one):
        calls.append(dict(one))
        return new_record(f"again-{len(calls)}", "signal2", one, "ok")

    assert run_plan([cfg], lambda _arm: runner, runlog, kind="signal2") == []
    assert calls == []
    forced = run_plan([cfg], lambda _arm: runner, runlog, kind="signal2", force=True)
    assert calls == [cfg] and len(forced) == 1
    assert [rec.run_id for rec in read_all(runlog)] == ["done", "again-1"]


# ---------------------------------------------------------------- E2c (full seed-0 rerun)

def test_e2c_plan_is_exactly_the_e2_full_seed0_configs():
    from tor.signal import signal2

    status = {"moment-large": {"available": True, "reason": ""},
              "unishape": {"available": True, "reason": ""}}
    datasets = ["A", "B"]

    cells = signal2.e2c_cells(datasets, status)

    # 2 models x 2 datasets x 2 budgets x seed 0, full arm only.
    assert len(cells) == 8
    assert {(cell["arm"], cell["seed"], cell["experiment"], cell["grad_ckpt"])
            for cell in cells} == {("full", 0, "E2", False)}
    assert len({signal2._config_key(cell) for cell in cells}) == len(cells)
    # Identical to the E2 full seed-0 cell, so the rerun supersedes it instead of adding a cell.
    for cell in cells:
        budget = ("fraction", 1.0) if cell["budget"] == "fraction_1.0" else ("per_class", 5)
        assert cell == signal2.signal2_config(cell["model"], cell["dataset"], budget, "full", 0,
                                              "E2")
    # The derived arm is a new identity (no seed-0 ft_tabpfn record exists), never a collision.
    assert not any(cell["arm"] == "ft_tabpfn" for cell in cells)
    # Only the loaded E2 models are planned, as in E1b/E1c/E2.
    assert signal2.e2c_cells(datasets, {"moment-large": {"available": False, "reason": "x"},
                                        "unishape": {"available": True,
                                                     "reason": ""}}) == [
        cell for cell in cells if cell["model"] == "unishape"]


def test_e2c_plan_never_collides_with_probe_or_tuned_cells(tmp_path):
    from tor.signal import signal2

    status = {"moment-large": {"available": True, "reason": ""},
              "unishape": {"available": True, "reason": ""}}
    datasets = ["A"]
    keys = {signal2._config_key(cell) for cell in signal2.e2c_cells(datasets, status)}

    others = []
    for only in (("E1",), ("E2",), ("E1b",), ("E1c",), ("E2b",), ("E3",)):
        others += signal2.first_pass_cells(datasets, only, status)
        others += signal2.dependent_cells(datasets, only, tmp_path / "absent.jsonl", status)
        others += signal2.probe_random_cells(datasets, only, status)
    other = {signal2._config_key(cell) for cell in others}
    # The E2c cells are the E2 full seed-0 cells: exactly those keys are shared, nothing else.
    shared = keys & other
    assert all(json.loads(key)["experiment"] == "E2" and json.loads(key)["arm"] == "full"
               for key in shared)
    assert len(shared) == len(keys)
    # E2c is planned only by its forced pass, never as a first-pass or dependent cell.
    assert signal2.first_pass_cells(datasets, ("E2c",), status) == []
    assert signal2.dependent_cells(datasets, ("E2c",), tmp_path / "absent.jsonl", status) == []


def test_dry_run_only_e2c_prints_the_plan_and_runs_nothing(monkeypatch, tmp_path, capsys):
    from tor.config import Settings
    from tor.signal import signal2

    split_dir = tmp_path / "splits"
    split_dir.mkdir()
    (split_dir / "datasets.json").write_text(json.dumps({"datasets": ["Small", "Large"]}))
    monkeypatch.setattr(signal2, "PILOT_SPLIT_DIR", split_dir)
    monkeypatch.setattr(signal2, "get_settings", lambda: Settings(
        phase="0", cache_dir=tmp_path, repo_root=tmp_path,
        runlog_path=tmp_path / "default.jsonl", max_gpus=1, max_cores=1,
    ))
    monkeypatch.setattr(signal2, "e2_status", lambda: {
        "moment-large": {"available": True, "reason": ""},
        "unishape": {"available": True, "reason": ""},
    })
    runlog = tmp_path / "runlog.jsonl"
    existing = signal2.signal2_config("unishape", "Small", ("fraction", 1.0), "full", 0, "E2")
    append(new_record("e2-full", "signal2", existing, "ok"), runlog)
    seen = []

    def fake_isolated(*_args, **kwargs):
        return lambda one: seen.append(one)

    monkeypatch.setattr(signal2, "isolated_runner", fake_isolated)

    assert signal2.main(["--dry-run", "--only", "E2c", "--jobs", "1", "--runlog", str(runlog),
                         "--results", str(tmp_path / "results.jsonl"),
                         "--status", str(tmp_path / "status.json")]) == 0

    out = capsys.readouterr().out
    assert seen == []  # a plan only: E2c would force-rerun real cells
    assert "plan (E2c): 8 primary cell(s), 8 derived ft_tabpfn record(s)" in out
    assert "superseded: 1 of 8 planned cell(s) have an existing ok record" in out


def test_e2c_forced_pass_reruns_ok_cells_and_derives_ft_tabpfn(monkeypatch, tmp_path):
    from tor.config import Settings
    from tor.signal import signal2

    split_dir = tmp_path / "splits"
    split_dir.mkdir()
    (split_dir / "datasets.json").write_text(json.dumps({"datasets": ["D"]}))
    monkeypatch.setattr(signal2, "PILOT_SPLIT_DIR", split_dir)
    monkeypatch.setattr(signal2, "get_settings", lambda: Settings(
        phase="0", cache_dir=tmp_path, repo_root=tmp_path,
        runlog_path=tmp_path / "default.jsonl", max_gpus=1, max_cores=1,
    ))
    monkeypatch.setattr(signal2, "e2_status", lambda: {
        "moment-large": {"available": True, "reason": ""},
        "unishape": {"available": True, "reason": ""},
    })
    runlog = tmp_path / "runlog.jsonl"
    results = tmp_path / "results.jsonl"
    # Every planned cell already has an ok E2 record: a non-forced plan would skip all of them.
    old = []
    for cell in signal2.e2c_cells(["D"], {"moment-large": {"available": True, "reason": ""},
                                          "unishape": {"available": True, "reason": ""}}):
        rec = new_record(f"e2-{len(old)}", "signal2", cell, "ok", extra={"accuracy": 0.1})
        append(rec, runlog)
        old.append(rec.run_id)
    seen = []

    def fake_isolated(*_args, **kwargs):
        def runner(cfg):
            seen.append(cfg)
            return new_record(f"e2c-{len(seen)}", "signal2", cfg, "ok",
                              extra={"accuracy": 0.9,
                                     "ft_tabpfn": {"status": "ok", "accuracy": 0.8,
                                                   "wall_s": 0.1}})
        return runner

    monkeypatch.setattr(signal2, "isolated_runner", fake_isolated)

    assert signal2.main(["--only", "E2c", "--jobs", "1", "--runlog", str(runlog),
                         "--results", str(results), "--status", str(tmp_path / "status.json")]) == 0

    assert len(seen) == 4  # 2 models x 2 budgets, every one of them rerun
    assert {cfg["experiment"] for cfg in seen} == {"E2"} and {cfg["arm"] for cfg in seen} == {
        "full"}
    logged = read_all(runlog)
    assert [rec.run_id for rec in logged[:4]] == old  # append-only: old records untouched
    assert [(rec.config["arm"], rec.status) for rec in logged[4:]] == [
        ("full", "ok"), ("ft_tabpfn", "ok")] * 4
    # The derived arm carries the same config as the parent plus the arm name.
    derived = [rec.config for rec in logged if rec.config["arm"] == "ft_tabpfn"]
    assert len(derived) == 4 and all(cfg["seed"] == 0 for cfg in derived)
    assert all(cfg["experiment"] == "E2" for cfg in derived)
