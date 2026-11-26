import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

import tor.data
import tor.signal.run as sr
from tor.runlog import append, new_record, read_all
from tor.signal.split import holdout_split
from tor.train import TrainResult

L = 16


def _data(n_classes=2, per=20):
    y = np.repeat([str(i + 1) for i in range(n_classes)], per)
    n = len(y)
    X = np.zeros((n, 1, L), dtype=np.float32)
    X[:, 0, :] = np.arange(n)[:, None]  # row id is readable from the values
    return X, y


class FakeModel(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.backbone = nn.Linear(L, 4)
        self.head = nn.Linear(4, n_classes)

    def forward(self, x):
        return self.head(self.backbone(x[:, 0, :] / 100))


class FakeAdapter:
    def load(self, init):
        pass

    def preprocess(self, X):
        return torch.as_tensor(np.asarray(X), dtype=torch.float32)

    def embed(self, X):
        return X[:, 0, :]

    def classifier(self, n_classes, mode, n_channels, seq_len, grad_ckpt=False, seed=0):
        self.mode = mode
        return FakeModel(n_classes)

    def default_recipe(self):
        from tor.models.base import Recipe
        return Recipe(lr=1e-3, weight_decay=0.0, epochs=500, batch_size=8)


@pytest.fixture
def env(monkeypatch, tmp_path):
    state = {"seen": [], "data": _data()}
    monkeypatch.setattr(sr, "SPLIT_DIR", tmp_path)

    def write_split(name, y):
        pool, held = holdout_split(y, name)
        (tmp_path / f"{name}.json").write_text(json.dumps(
            {"pool": pool.tolist(), "heldout": held.tolist(), "n_train": len(y)}))
        return pool, held

    state["write_split"] = write_split
    state["split"] = write_split("Fake", state["data"][1])
    monkeypatch.setattr(sr, "load_train", lambda name: state["data"])
    monkeypatch.setattr(sr, "_make_adapter", lambda: FakeAdapter())

    def spy(model, X, y, recipe, epochs, device, amp=True, on_epoch=None, seed=None):
        state["seen"].append(sorted(int(v) for v in X[:, 0, 0].tolist()))
        state["seed"] = seed
        return TrainResult([0.5], [0.01], False)

    monkeypatch.setattr(sr, "train_epochs", spy)
    return state


def test_cell_record_fields(env):
    _, held = env["split"]
    for arm in ("pretrained", "random", "meanvar", "probe"):
        rec = sr.run_cell(sr.signal_config("Fake", ("per_class", 5), arm, 1), "cpu")
        assert rec.kind == "signal" and rec.status == "ok"
        assert rec.config["heldout_frac"] == 0.3 and rec.config["model"] == "mantisv2"
        assert 0.0 <= rec.extra["accuracy"] <= 1.0
        assert rec.extra["n_heldout"] == len(held)
        assert rec.extra["n_train"] == 10 and rec.extra["n_classes"] == 2
    assert env["seed"] == 1


def test_trains_only_on_pool_rows(env):
    pool, held = env["split"]
    for budget in sr.BUDGETS:
        sr.run_cell(sr.signal_config("Fake", budget, "pretrained", 0), "cpu")
    assert len(env["seen"]) == 2
    for seen in env["seen"]:
        assert not set(seen) & set(held.tolist())
        assert set(seen) <= set(pool.tolist())
    assert env["seen"][1] == sorted(pool.tolist())


def test_never_imports_load_test(env, monkeypatch):
    for f in Path(sr.__file__).parent.glob("*.py"):
        assert "load_" + "test" not in f.read_text()

    def boom(*a, **k):
        raise AssertionError("test split read")

    monkeypatch.setattr(tor.data, "load_" + "test", boom, raising=False)
    rec = sr.run_cell(sr.signal_config("Fake", ("per_class", 5), "probe", 0), "cpu")
    assert rec.status == "ok"


def test_predict_and_embed_chunk_with_the_requested_batch():
    sizes = []

    class Counter(nn.Module):
        def forward(self, x):
            sizes.append(len(x))
            return torch.zeros(len(x), 2)

    X = torch.zeros(10, 1, L)
    out = sr._predict(Counter(), X, torch.device("cpu"), batch=4)
    assert sizes == [4, 4, 2] and len(out) == 10

    sizes.clear()

    class Adapter:
        _backbone = None

        def embed(self, batch):
            sizes.append(len(batch))
            return torch.zeros(len(batch), 3)

    features = sr._embed(Adapter(), X, torch.device("cpu"), batch=4)
    assert sizes == [4, 4, 2] and features.shape == (10, 3)


def test_resume_skips_done_and_retries_timeout(tmp_path):
    log = tmp_path / "log.jsonl"
    cells = [sr.signal_config("Fake", ("per_class", 5), a, 0) for a in ("pretrained", "random", "probe")]
    append(new_record("a", "signal", cells[0], "ok"), log)
    append(new_record("b", "signal", cells[1], "not_run: timeout (1 s)"), log)
    calls = []

    def runner(cfg):
        calls.append(cfg["arm"])
        return new_record("x", "signal", cfg, "ok")

    recs = sr.run_plan(cells, lambda arm: runner, log, jobs=1)
    assert sorted(calls) == ["probe", "random"]
    assert len(recs) == 2
    assert len(read_all(log)) == 4


def test_rocketpfn_class_limit_not_run(env, monkeypatch):
    env["data"] = _data(n_classes=11, per=20)
    env["write_split"]("Fake", env["data"][1])
    monkeypatch.setattr(sr, "_make_pfn_classifier",
                        lambda *a: pytest.fail("must not build TabPFN"))
    rec = sr.run_cell(sr.signal_config("Fake", ("per_class", 5), "rocketpfn", 0), "cpu")
    assert rec.status == "not_run: tabpfn class limit"
    assert rec.extra["n_classes"] == 11 and rec.extra["not_run"] == "tabpfn class limit"


def test_signal_config_keys():
    c = sr.signal_config("D", ("fraction", 1.0), "mr_hydra", 2)
    assert c == {"model": "mantisv2", "dataset": "D", "budget": "fraction_1.0", "arm": "mr_hydra",
                 "seed": 2, "epochs": 500, "heldout_frac": 0.3}


def test_support_draw_follows_seed_and_is_shared_across_arms(env, monkeypatch):
    embedded = []
    monkeypatch.setattr(FakeAdapter, "embed",
                        lambda self, X: (embedded.append(sorted(int(v) for v in X[:, 0, 0].tolist())),
                                         X[:, 0, :])[1])
    rows = {}
    for seed in (0, 1):
        env["seen"].clear()
        embedded.clear()
        for arm in ("pretrained", "random", "meanvar", "spectrum", "shuffle"):
            rec = sr.run_cell(sr.signal_config("Fake", ("per_class", 5), arm, seed), "cpu")
            assert rec.extra["support_draw"] == seed
        sr.run_cell(sr.signal_config("Fake", ("per_class", 5), "probe", seed), "cpu")
        assert len({tuple(s) for s in env["seen"]}) == 1 and len(env["seen"]) == 5
        # probe embeds the support rows first, then the held-out rows
        assert embedded[0] == env["seen"][0]
        rows[seed] = env["seen"][0]
    assert rows[0] != rows[1]
