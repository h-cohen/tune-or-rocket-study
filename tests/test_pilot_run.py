import math

import numpy as np
import pytest
import torch
from torch import nn

from tor.train import TrainResult


class FakeClassifier(nn.Module):
    def forward(self, x):
        labels = x[:, 0, 0].long()
        logits = torch.full((len(x), 2), -10.0, device=x.device)
        return logits.scatter(1, labels[:, None], 10.0)


class FakeAdapter:
    name = "fake"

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
        return type("Recipe", (), {"batch_size": 128})()

    def embed(self, X):
        return X[:, 0, :1]


class FakeTabPFN:
    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        return np.asarray(X[:, 0], dtype=int)


def _fixture_data():
    # The support rows begin with class b, but global sorted classes are [a, b].
    labels = np.array(["b"] * 5 + ["a"] * 5 + ["b", "a"])
    codes = np.where(labels == "a", 0, 1)
    X = np.zeros((len(labels), 1, 2), dtype=np.float32)
    X[:, 0, 0] = codes
    return X, labels


def _install_fakes(monkeypatch, *, train_error=None):
    from tor.signal import pilot

    X, y = _fixture_data()
    adapter = FakeAdapter()
    monkeypatch.setattr(pilot, "load_train", lambda _dataset: (X, y))
    monkeypatch.setattr(pilot, "_load_split", lambda _dataset: (np.arange(10), np.arange(10, 12)))
    monkeypatch.setattr(pilot, "make_adapter", lambda _model: adapter)
    monkeypatch.setattr(pilot, "_make_pfn_classifier", lambda *_args: FakeTabPFN())

    def train(model, *args, **kwargs):
        if train_error is not None:
            raise train_error
        return TrainResult([math.log(2)], [0.01], False)

    monkeypatch.setattr(pilot, "train_epochs", train)
    return pilot, adapter


def test_config_keys_and_free_arm():
    from tor.signal.pilot import pilot_config

    cfg = pilot_config("mantisv2", "Car", ("per_class", 5), "full", 0)
    assert set(cfg) == {
        "model", "dataset", "budget", "arm", "seed", "grad_ckpt", "heldout_frac"
    }
    assert cfg["budget"] == "per_class_5"
    assert cfg["grad_ckpt"] is False
    free = pilot_config("none", "Car", ("fraction", 1.0), "mr_hydra", 1)
    assert free["model"] == "none"


def test_full_cell_emits_ft_tabpfn(monkeypatch):
    pilot, _ = _install_fakes(monkeypatch)
    cfg = pilot.pilot_config("mantisv2", "Car", ("per_class", 5), "full", 0)

    records = pilot.split_ft_tabpfn(pilot.run_cell(cfg, "cpu"))

    assert len(records) == 2
    full, ft = records
    assert full.kind == ft.kind == "pilot"
    assert full.config["arm"] == "full" and ft.config["arm"] == "ft_tabpfn"
    assert full.extra["accuracy"] == ft.extra["accuracy"] == 1.0


def test_failed_full_no_ft_tabpfn(monkeypatch):
    pilot, _ = _install_fakes(monkeypatch, train_error=torch.cuda.OutOfMemoryError("fake OOM"))
    cfg = pilot.pilot_config("mantisv2", "Car", ("per_class", 5), "full", 0)

    rec = pilot.run_cell(cfg, "cpu")

    assert rec.status == "oom"
    assert pilot.split_ft_tabpfn(rec) == [rec]


def test_recipe_recorded_with_initial_loss(monkeypatch):
    pilot, adapter = _install_fakes(monkeypatch)
    cfg = pilot.pilot_config("moment-base", "Car", ("per_class", 5), "full", 0)

    rec = pilot.run_cell(cfg, "cpu")

    assert rec.extra["recipe"]["epochs"] == 100
    assert rec.extra["recipe"]["lr"] == 1e-4
    assert rec.extra["initial_loss"] == pytest.approx(math.log(2))
    assert adapter.classifier_args == (2, "full", 1, 2, False, 0)


def test_label_mapping_when_support_order_differs(monkeypatch):
    pilot, _ = _install_fakes(monkeypatch)
    cfg = pilot.pilot_config("chronos-bolt-base", "Car", ("per_class", 5), "head", 0)

    rec = pilot.run_cell(cfg, "cpu")

    assert rec.extra["accuracy"] == 1.0


def test_scratch_does_not_load(monkeypatch):
    pilot, adapter = _install_fakes(monkeypatch)
    cfg = pilot.pilot_config("mantisv2", "Car", ("per_class", 5), "scratch", 0)

    rec = pilot.run_cell(cfg, "cpu")

    assert rec.status == "ok"
    assert adapter.load_calls == []
