import math
import json

import numpy as np
import pytest
import torch
from torch import nn

from tor.runlog import append, new_record, read_all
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


def test_all_cells_count_and_free_arms_once():
    from tor.signal.pilot import all_cells

    cells = all_cells(["A", "B"])
    assert len(cells) == 216
    assert sum(c["arm"] == "rocketpfn" for c in cells) == 12
    assert sum(c["arm"] == "mr_hydra" for c in cells) == 12
    assert sum(c["arm"] == "minirocket_ridge" for c in cells) == 12


def test_minirocket_ridge_cell_runs_on_a_tiny_dataset(monkeypatch):
    """E4 arm: the pilot cell fits aeon MiniRocket + ridge and scores the held-out TRAIN rows."""
    from tor.signal import pilot

    rng = np.random.default_rng(0)
    n_pool_per_class, n_hold_per_class, length = 6, 2, 16
    n_pool = 2 * n_pool_per_class
    labels = np.array([0] * n_pool_per_class + [1] * n_pool_per_class
                      + [0] * n_hold_per_class + [1] * n_hold_per_class)
    X = rng.standard_normal((len(labels), 1, length)).astype(np.float32)
    X[labels == 1] += 1.5
    monkeypatch.setattr(pilot, "load_train", lambda _dataset: (X, labels))
    monkeypatch.setattr(pilot, "_load_split",
                        lambda _dataset: (np.arange(n_pool), np.arange(n_pool, len(labels))))

    cfg = pilot.pilot_config("none", "Tiny", ("per_class", 5), "minirocket_ridge", 1)
    rec = pilot.run_cell(cfg, "cpu")

    assert rec.status == "ok", (rec.extra.get("error"), rec.extra.get("traceback_tail"))
    assert rec.config["model"] == "none" and rec.config["arm"] == "minirocket_ridge"
    assert rec.extra["n_train"] == 2 * 5 and rec.extra["n_heldout"] == 2 * n_hold_per_class
    assert 0.0 <= rec.extra["accuracy"] <= 1.0
    assert rec.extra["device"] == "cpu"
    assert "MiniRocket" in rec.extra["recipe"]["transform"]
    assert rec.extra["recipe"]["classifier"].startswith("RidgeClassifierCV")


def test_minirocket_ridge_arm_passes_the_cell_seed_and_threads(monkeypatch):
    from tor.signal import pilot

    seen = {}

    def fake_factory(threads: int, random_state: int):
        seen["threads"], seen["random_state"] = threads, random_state

        class Pipe:
            def fit(self, X, y):
                return self

            def predict(self, X):
                return np.zeros(len(X), dtype=int)

        return Pipe()

    monkeypatch.setattr("tor.baselines.minirocket_ridge", fake_factory)
    pilot._run_free({"arm": "minirocket_ridge", "seed": 2}, np.zeros((4, 1, 9)),
                    np.array([0, 1, 0, 1]), np.zeros((2, 1, 9)), torch.device("cpu"), {})
    assert seen["random_state"] == 2


def test_resume_filters_by_kind_and_post_appends_all_records(tmp_path):
    from tor.signal.run import run_plan
    from tor.signal.pilot import pilot_config, split_ft_tabpfn

    log = tmp_path / "runlog.jsonl"
    cfg = pilot_config("mantisv2", "Car", ("per_class", 5), "full", 0)
    append(new_record("signal-same-hash", "signal", cfg, "ok"), log)
    calls = []

    def runner(c):
        calls.append(c)
        return new_record(
            "pilot-full", "pilot", c, "ok",
            extra={"accuracy": 0.75, "ft_tabpfn": {"status": "ok", "accuracy": 0.5, "wall_s": 1.2}},
        )

    new = run_plan([cfg], lambda _arm: runner, log, jobs=1, kind="pilot", post=split_ft_tabpfn)
    assert len(calls) == 1
    assert [r.config["arm"] for r in new] == ["full", "ft_tabpfn"]
    assert [r.config["arm"] for r in read_all(log)] == ["full", "full", "ft_tabpfn"]


def test_oom_retry_cells_only_latest_failed_uncheckpointed(tmp_path):
    from tor.signal.pilot import oom_retry_cells, pilot_config

    log = tmp_path / "runlog.jsonl"
    full = pilot_config("mantisv2", "Car", ("per_class", 5), "full", 0)
    other = pilot_config("mantisv2", "Car", ("per_class", 5), "head", 0)
    append(new_record("oom", "pilot", full, "oom"), log)
    append(new_record("head-error", "pilot", other, "error"), log)
    retries = oom_retry_cells(log)
    assert len(retries) == 1 and retries[0]["arm"] == "full"
    assert retries[0]["grad_ckpt"] is True
    append(new_record("retry-ok", "pilot", retries[0], "ok"), log)
    assert oom_retry_cells(log) == []


def test_ft_tabpfn_oom_retries_parent_full_cell(tmp_path):
    from tor.signal.pilot import oom_retry_cells, pilot_config

    log = tmp_path / "runlog.jsonl"
    ft = pilot_config("mantisv2", "Car", ("per_class", 5), "full", 0)
    ft["arm"] = "ft_tabpfn"
    append(new_record("ft-oom", "pilot", ft, "oom"), log)

    retries = oom_retry_cells(log)
    expected = {**ft, "arm": "full", "grad_ckpt": True}
    assert retries == [expected]


def test_ft_tabpfn_and_full_oom_produce_one_full_retry(tmp_path):
    from tor.signal.pilot import oom_retry_cells, pilot_config

    log = tmp_path / "runlog.jsonl"
    full = pilot_config("mantisv2", "Car", ("per_class", 5), "full", 0)
    ft = {**full, "arm": "ft_tabpfn"}
    append(new_record("full-oom", "pilot", full, "oom"), log)
    append(new_record("ft-oom", "pilot", ft, "oom"), log)

    retries = oom_retry_cells(log)
    assert retries == [{**full, "grad_ckpt": True}]


def test_oom_retry_never_returns_ft_tabpfn_config(tmp_path):
    from tor.signal.pilot import oom_retry_cells, pilot_config

    log = tmp_path / "runlog.jsonl"
    full = pilot_config("mantisv2", "Car", ("per_class", 5), "full", 0)
    ft = {**full, "arm": "ft_tabpfn"}
    append(new_record("ft-oom", "pilot", ft, "oom"), log)
    append(new_record("full-oom", "pilot", full, "oom"), log)

    retries = oom_retry_cells(log)
    assert retries
    assert all(cfg["arm"] != "ft_tabpfn" for cfg in retries)


def test_successful_ft_tabpfn_record_suppresses_parent_retry(tmp_path):
    from tor.signal.pilot import oom_retry_cells, pilot_config

    log = tmp_path / "runlog.jsonl"
    full = pilot_config("mantisv2", "Car", ("per_class", 5), "full", 0)
    ft = {**full, "arm": "ft_tabpfn"}
    append(new_record("full-ok", "pilot", full, "ok"), log)
    append(new_record("ft-ok", "pilot", ft, "ok"), log)
    append(new_record("later-ft-oom", "pilot", ft, "oom"), log)

    assert oom_retry_cells(log) == []


def test_grad_ckpt_oom_retry_post_appends_full_and_ft_tabpfn(tmp_path):
    from tor.signal.pilot import append_result, oom_retry_cells, pilot_config, split_ft_tabpfn
    from tor.signal.run import run_plan

    log = tmp_path / "runlog.jsonl"
    cfg = pilot_config("mantisv2", "Car", ("per_class", 5), "full", 0)
    append(new_record("initial-oom", "pilot", cfg, "oom"), log)
    retry = oom_retry_cells(log)[0]
    results = tmp_path / "results.jsonl"

    def runner(c):
        assert c["grad_ckpt"] is True
        return new_record(
            "retry-full", "pilot", c, "ok",
            extra={"accuracy": 0.8, "ft_tabpfn": {"status": "ok", "accuracy": 0.6, "wall_s": 2.0}},
        )

    emitted = run_plan([retry], lambda _arm: runner, log, jobs=1, kind="pilot",
                       post=split_ft_tabpfn, on_append=lambda rec: append_result(rec, results))
    assert [r.config["arm"] for r in emitted] == ["full", "ft_tabpfn"]
    assert [r.config["arm"] for r in read_all(log)] == ["full", "full", "ft_tabpfn"]
    assert read_all(log)[1].config["grad_ckpt"] is True
    result_rows = [json.loads(line) for line in results.read_text().splitlines()]
    assert [r["params"]["arm"] for r in result_rows] == ["full", "ft_tabpfn"]
    assert [r["run_id"] for r in result_rows] == ["retry-full", "retry-full-ft_tabpfn"]


def test_dry_run_selects_largest_fake_pool_without_real_runner(monkeypatch, tmp_path):
    from tor.signal import pilot
    from tor.config import Settings

    split_dir = tmp_path / "splits"
    split_dir.mkdir()
    (split_dir / "datasets.json").write_text(json.dumps({"datasets": ["Small", "Large"]}))
    (split_dir / "Small.json").write_text(json.dumps({"pool": [0, 1], "heldout": [2]}))
    (split_dir / "Large.json").write_text(json.dumps({"pool": [0, 1, 2, 3], "heldout": [4]}))
    monkeypatch.setattr(pilot, "PILOT_SPLIT_DIR", split_dir)
    monkeypatch.setattr(pilot, "get_settings", lambda: Settings(
        phase="0", cache_dir=tmp_path, repo_root=tmp_path,
        runlog_path=tmp_path / "default.jsonl", max_gpus=1, max_cores=1,
    ))
    seen = []

    def fake_isolated(*_args, **kwargs):
        def runner(cfg):
            seen.append(cfg)
            return new_record(f"dry-{len(seen)}", "pilot", cfg, "ok")
        return runner

    monkeypatch.setattr(pilot, "isolated_runner", fake_isolated)
    runlog = tmp_path / "dry-runlog.jsonl"
    results = tmp_path / "results.jsonl"
    assert pilot.main([
        "--dry-run", "--jobs", "1", "--runlog", str(runlog), "--results", str(results)
    ]) == 0
    assert len(seen) == 36
    assert {c["dataset"] for c in seen} == {"Large"}
    assert len(results.read_text().splitlines()) == 36
    rows = [json.loads(line) for line in results.read_text().splitlines()]
    by_arm = {(row["params"]["arm"], row["models"]["impl"]) for row in rows}
    assert ("minirocket_ridge", "opencode-go/deepseek-v4.1-flash#high") in by_arm
    assert ("full", "opencode-go/gpt-6-luna") in by_arm


def test_arms_filter_narrows_the_planned_cells(monkeypatch, tmp_path):
    from tor.config import Settings
    from tor.signal import pilot

    split_dir = tmp_path / "splits"
    split_dir.mkdir()
    (split_dir / "datasets.json").write_text(json.dumps({"datasets": ["Large"]}))
    (split_dir / "Large.json").write_text(json.dumps({"pool": [0, 1, 2, 3], "heldout": [4]}))
    monkeypatch.setattr(pilot, "PILOT_SPLIT_DIR", split_dir)
    monkeypatch.setattr(pilot, "get_settings", lambda: Settings(
        phase="0", cache_dir=tmp_path, repo_root=tmp_path,
        runlog_path=tmp_path / "default.jsonl", max_gpus=1, max_cores=1,
    ))
    seen = []

    def fake_isolated(*_args, **kwargs):
        def runner(cfg):
            seen.append(cfg)
            return new_record(f"dry-{len(seen)}", "pilot", cfg, "ok")
        return runner

    monkeypatch.setattr(pilot, "isolated_runner", fake_isolated)
    results = tmp_path / "results.jsonl"
    assert pilot.main([
        "--dry-run", "--jobs", "1", "--arms", "minirocket_ridge",
        "--runlog", str(tmp_path / "dry-runlog.jsonl"), "--results", str(results),
    ]) == 0
    assert {c["arm"] for c in seen} == {"minirocket_ridge"}
    assert {c["budget"] for c in seen} == {"per_class_5", "fraction_1.0"}
    assert len(seen) == 2
    # E4 records carry their own project-level exp_id and their own agents, not phase-1's.
    rows = [json.loads(line) for line in results.read_text().splitlines()]
    assert {row["exp_id"] for row in rows} == {"e4-minirocket-baseline"}
    assert {row["models"]["impl"] for row in rows} == {pilot.E4_IMPL_MODEL}
    assert {row["models"]["review"] for row in rows} == {pilot.E4_REVIEW_MODEL}


def test_e4_rejects_phase1_agent_slugs(monkeypatch, tmp_path):
    from tor.config import Settings
    from tor.signal import pilot

    split_dir = tmp_path / "splits"
    split_dir.mkdir()
    (split_dir / "datasets.json").write_text(json.dumps({"datasets": ["Large"]}))
    (split_dir / "Large.json").write_text(json.dumps({"pool": [0, 1, 2, 3], "heldout": [4]}))
    monkeypatch.setattr(pilot, "PILOT_SPLIT_DIR", split_dir)
    monkeypatch.setattr(pilot, "get_settings", lambda: Settings(
        phase="0", cache_dir=tmp_path, repo_root=tmp_path,
        runlog_path=tmp_path / "default.jsonl", max_gpus=1, max_cores=1,
    ))
    base = ["--dry-run", "--jobs", "1", "--arms", "minirocket_ridge",
            "--runlog", str(tmp_path / "dry-runlog.jsonl"),
            "--results", str(tmp_path / "results.jsonl")]
    for flag, value in (("--impl-model", pilot.IMPL_MODEL), ("--review-model", pilot.REVIEW_MODEL)):
        with pytest.raises(SystemExit) as exc:
            pilot.main([*base, flag, value])
        assert exc.value.code == 2


def test_pilot_results_log_schema_and_status_mapping(tmp_path):
    from tor.signal.pilot import append_result

    path = tmp_path / "results.jsonl"
    cfg = {"model": "none", "dataset": "Car", "budget": "per_class_5",
           "arm": "rocketpfn", "seed": 0, "grad_ckpt": False, "heldout_frac": 0.3}
    rec = new_record("pilot-run-17", "pilot", cfg, "not_run: class limit",
                     cost={"wall_s": 3.5, "gpu_model": "Example GPU"},
                     extra={"accuracy": None})
    append_result(rec, path)
    line = json.loads(path.read_text())
    assert set(line) == {
        "run_id", "exp_id", "timestamp", "gpu", "models", "params", "metrics",
        "duration_sec", "status", "notes",
    }
    assert line["run_id"] == "pilot-run-17"
    assert line["exp_id"] == "phase1-pilot"
    assert line["models"] == {
        "impl": "opencode-go/gpt-6-luna", "review": "opencode-go/kimi-k3.1-pro"
    }
    assert line["params"] == cfg and line["metrics"] == {"accuracy": None}
    assert line["duration_sec"] == 3.5 and line["gpu"] == "Example GPU"
    assert line["status"] == "error" and "not_run: class limit" in line["notes"]
    assert "pilot-run-17" in line["notes"]


@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        ("timeout", "not_run: timeout"),
        ("no_gpu", "not_run: no idle GPU"),
        ("crash", "error"),
    ],
)
def test_isolated_pilot_failures_are_logged(tmp_path, monkeypatch, failure, expected):
    from tor.config import Settings
    from tor.probes import memtime
    from tor.signal import pilot, run
    from tests import pilot_failure_fakes

    monkeypatch.setenv(memtime.EXTRA_MODULES_ENV, "tests.pilot_failure_fakes")
    monkeypatch.setenv("TOR_PILOT_FAKE_NO_GPU", "1" if failure == "no_gpu" else "0")
    cfg = pilot.pilot_config("mantisv2", "Car", ("per_class", 5), "head", 0)
    timeout = 0.2 if failure == "timeout" else 10
    run_cfg = pilot_failure_fakes.sleep_cfg if failure == "timeout" else (
        pilot_failure_fakes.ok_cfg if failure == "no_gpu" else pilot_failure_fakes.crash_cfg
    )
    runner = memtime.isolated_runner(
        timeout, device=None if failure == "no_gpu" else "cpu",
        run_cfg=run_cfg, kind="pilot",
    )
    monkeypatch.setattr(run, "get_settings", lambda: Settings(
        phase="0", cache_dir=tmp_path, repo_root=tmp_path,
        runlog_path=tmp_path / "default.jsonl", max_gpus=1, max_cores=1,
    ))
    runlog, results = tmp_path / "runlog.jsonl", tmp_path / "results.jsonl"

    records = run.run_plan(
        [cfg], lambda _arm: runner, runlog, jobs=1, kind="pilot",
        post=pilot.split_ft_tabpfn,
        on_append=lambda rec: pilot.append_result(rec, results),
    )

    assert len(records) == 1
    rec = records[0]
    assert rec.kind == "pilot" and rec.config == cfg
    assert rec.run_id.startswith("pilot-")
    assert rec.status == "error" if expected == "error" else rec.status.startswith(expected)
    assert read_all(runlog)[0].config == cfg
    result = json.loads(results.read_text())
    assert result["run_id"] == rec.run_id and result["params"] == cfg
    assert result["status"] == "error"


def test_signal_config_failure_run_id_falls_back_to_arm():
    from tor.probes.memtime import _rid
    from tor.signal.run import signal_config

    cfg = signal_config("Car", ("per_class", 5), "head", 0)

    assert "mode" not in cfg
    assert _rid(cfg, "signal").startswith("signal-mantisv2-head-")
