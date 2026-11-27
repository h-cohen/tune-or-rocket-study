import json
from dataclasses import asdict

import pytest

from tor.runlog import RunRecord, config_hash
from tor.signal.signal2_report import load_cells, render, summarise

DATASETS = [f"d{i:02d}" for i in range(20)]


def _record(kind, config, accuracy, *, status="ok", cost=None, extra=None, run_id=None):
    payload = {"accuracy": accuracy}
    payload.update(extra or {})
    return RunRecord(
        run_id or f"{kind}-{json.dumps(config, sort_keys=True)}-{status}",
        kind, config, config_hash(config), status, cost=cost or {}, extra=payload,
    )


def s2(experiment, model, dataset, arm, accuracy, *, budget="fraction_1.0", seed=0,
       status="ok", cost=None, extra=None):
    config = {"model": model, "dataset": dataset, "budget": budget, "arm": arm, "seed": seed,
              "grad_ckpt": False, "heldout_frac": 0.3, "experiment": experiment}
    if arm == "grid":
        config.update(lr=1e-4, epoch_multiplier=1)
    if arm == "tuned":
        config.update(selected_lr=1e-4, selected_epochs=10)
    return _record("signal2", config, accuracy, status=status, cost=cost, extra=extra)


def pilot(model, dataset, arm, accuracy, *, budget="fraction_1.0", seed=0):
    config = {"model": model, "dataset": dataset, "budget": budget, "arm": arm, "seed": seed,
              "grad_ckpt": False, "heldout_frac": 0.3}
    return _record("pilot", config, accuracy)


def frame(tmp_path, records):
    path = tmp_path / "runlog.jsonl"
    path.write_text("".join(json.dumps(asdict(rec)) + "\n" for rec in records),
                    encoding="utf-8")
    return load_cells(path)


def _free_refs(datasets, *, budget="fraction_1.0", seed=0, rocket=0.70, hydra=0.65):
    rows = []
    for dataset in datasets:
        rows.append(pilot("none", dataset, "rocketpfn", rocket, budget=budget, seed=seed))
        rows.append(pilot("none", dataset, "mr_hydra", hydra, budget=budget, seed=seed))
    return rows


# ---------------------------------------------------------------- E1

def test_gate_e1_pass_then_fail(tmp_path):
    records = _free_refs(DATASETS)
    records += [s2("E1", "mantisv2", d, "tuned", 0.69 if i < 10 else 0.72)
                for i, d in enumerate(DATASETS)]
    s2_df, pilot_df = frame(tmp_path, records)

    gate = summarise(s2_df, pilot_df)["gates"]["E1"]
    assert gate["verdict"] == "PASS"
    assert gate["details"]["wins"] == 10
    assert gate["details"]["mean_delta"] == pytest.approx(0.005)

    records = _free_refs(DATASETS) + [s2("E1", "mantisv2", d, "tuned", 0.66) for d in DATASETS]
    gate = summarise(*frame(tmp_path, records))["gates"]["E1"]
    assert gate["verdict"] == "FAIL"
    assert gate["details"]["mean_delta"] == pytest.approx(-0.04)


def test_gate_e1_missing_when_datasets_incomplete(tmp_path):
    records = _free_refs(DATASETS[:3]) + [s2("E1", "mantisv2", d, "tuned", 0.80)
                                          for d in DATASETS[:3]]
    gate = summarise(*frame(tmp_path, records))["gates"]["E1"]
    assert gate["verdict"].startswith("missing:")
    assert "3 of 20" in gate["verdict"]


def test_gate_e1_missing_best_free_reference(tmp_path):
    records = [pilot("none", d, "rocketpfn", 0.70) for d in DATASETS]
    records += [s2("E1", "mantisv2", d, "tuned", 0.72) for d in DATASETS]
    gate = summarise(*frame(tmp_path, records))["gates"]["E1"]
    assert gate["verdict"].startswith("missing:")
    assert "best-free" in gate["verdict"]


# ---------------------------------------------------------------- E2

def test_gate_e2_any_model_any_budget(tmp_path):
    records = _free_refs(DATASETS, budget="per_class_5", rocket=0.70)
    records += [s2("E2", "moment-large", d, "full", 0.699, budget="per_class_5")
                for d in DATASETS]
    gate = summarise(*frame(tmp_path, records))["gates"]["E2"]
    assert gate["verdict"] == "PASS"
    row = gate["details"]["rows"][0]
    assert (row["model"], row["arm"], row["budget"]) == ("moment-large", "full", "per_class_5")


def test_gate_e2_fail_and_missing(tmp_path):
    records = _free_refs(DATASETS, rocket=0.70)
    records += [s2("E2", "moment-large", d, "tuned", 0.60) for d in DATASETS]
    assert summarise(*frame(tmp_path, records))["gates"]["E2"]["verdict"] == "FAIL"

    records = _free_refs(DATASETS) + [s2("E1", "mantisv2", d, "tuned", 0.72) for d in DATASETS]
    gate = summarise(*frame(tmp_path, records))["gates"]["E2"]
    assert gate["verdict"].startswith("missing:")


# ---------------------------------------------------------------- E3

def _probe_pairs(datasets, values, budgets=("fraction_1.0", "per_class_5"), seeds=(0, 1, 2)):
    return [pilot(model, dataset, "probe", value, budget=budget, seed=seed)
            for model, value in values.items()
            for dataset in datasets for budget in budgets for seed in seeds]


def _random_pairs(datasets, values, budgets=("fraction_1.0", "per_class_5"), seeds=(0, 1, 2)):
    return [s2("E3", model, dataset, "probe_random", value, budget=budget, seed=seed)
            for model, value in values.items()
            for dataset in datasets for budget in budgets for seed in seeds]


def test_gate_e3_gap_spread_pass(tmp_path):
    datasets = DATASETS[:4]
    records = _probe_pairs(datasets, {"mantisv2": 0.80, "moment-base": 0.60})
    records += _free_refs(datasets, rocket=0.70, hydra=0.60)
    records += _random_pairs(datasets, {"mantisv2": 0.55, "moment-base": 0.55})
    gate = summarise(*frame(tmp_path, records))["gates"]["E3"]

    assert gate["verdict"] == "PASS"
    assert gate["details"]["gap_spread"] == pytest.approx(0.20)
    assert gate["details"]["models"]["mantisv2"]["gap"] == pytest.approx(0.25)


def test_gate_e3_mr_hydra_clause_pass(tmp_path):
    datasets = DATASETS[:4]
    records = _probe_pairs(datasets, {"mantisv2": 0.70, "moment-base": 0.70})
    records += _free_refs(datasets, rocket=0.70, hydra=0.65)
    records += _random_pairs(datasets, {"mantisv2": 0.66, "moment-base": 0.66})
    gate = summarise(*frame(tmp_path, records))["gates"]["E3"]

    assert gate["verdict"] == "PASS"
    assert gate["details"]["gap_spread"] == pytest.approx(0.0)
    assert gate["details"]["probe_random_minus_mr_hydra_mean"] == pytest.approx(0.01)


def test_gate_e3_fail_and_missing(tmp_path):
    datasets = DATASETS[:4]
    records = _probe_pairs(datasets, {"mantisv2": 0.70, "moment-base": 0.70})
    records += _free_refs(datasets, rocket=0.70, hydra=0.60)
    records += _random_pairs(datasets, {"mantisv2": 0.66, "moment-base": 0.66})
    assert summarise(*frame(tmp_path, records))["gates"]["E3"]["verdict"] == "FAIL"

    records = _probe_pairs(datasets, {"mantisv2": 0.70})
    records += _random_pairs(datasets, {"mantisv2": 0.66})
    gate = summarise(*frame(tmp_path, records))["gates"]["E3"]
    assert gate["verdict"].startswith("missing:")


# ---------------------------------------------------------------- tables / render

def test_wtl_counts_at_point_zero_one(tmp_path):
    datasets = DATASETS[:3]
    records = _free_refs(datasets, rocket=0.70)
    records += [s2("E2", "moment-large", datasets[0], "full", 0.72),
                s2("E2", "moment-large", datasets[1], "full", 0.68),
                s2("E2", "moment-large", datasets[2], "full", 0.705)]
    summary = summarise(*frame(tmp_path, records))
    stats = summary["comparisons"][("E2", "moment-large", "full", "fraction_1.0", "rocketpfn")]
    assert (stats["wins"], stats["ties"], stats["losses"]) == (1, 1, 1)


# ---------------------------------------------------------------- E1b

def test_e1b_cells_enter_oracle_both_budgets_but_never_change_gates(tmp_path):
    records = _free_refs(DATASETS, rocket=0.70, hydra=0.65)
    records += _free_refs(DATASETS, budget="per_class_5", rocket=0.70, hydra=0.65)
    records += [s2("E1", "mantisv2", d, "tuned", 0.72) for d in DATASETS]
    base = summarise(*frame(tmp_path, records))

    e1b = []
    for d in DATASETS:
        e1b.append(s2("E1b", "chronos-bolt-base", d, "grid", 0.66, budget="fraction_1.0"))
        e1b.append(s2("E1b", "chronos-bolt-base", d, "grid", 0.68, budget="per_class_5"))
        e1b.append(s2("E1b", "moment-large", d, "grid", 0.67, budget="per_class_5"))
        e1b.append(s2("E1b", "unishape", d, "grid", 0.69, budget="per_class_5"))
    full = summarise(*frame(tmp_path, records + e1b))

    # E1b is descriptive only: adding its records must not move any gate verdict or detail.
    assert full["gates"] == base["gates"]
    assert base["oracle"] == {}
    for model, budget in (("chronos-bolt-base", "fraction_1.0"),
                          ("chronos-bolt-base", "per_class_5"),
                          ("moment-large", "per_class_5"),
                          ("unishape", "per_class_5")):
        assert (model, DATASETS[0], budget) in full["oracle"]
    text = render(full)
    assert "| chronos-bolt-base | d00 | per_class_5 |" in text


def test_e1c_full_data_grid_enters_oracle_and_inner_80_cells_do_not(tmp_path):
    records = _free_refs(DATASETS, rocket=0.70, hydra=0.65)
    # Inner-80% E1/E2 fraction grids score higher but must not feed the oracle.
    records += [s2("E1", "mantisv2", d, "grid", 0.99) for d in DATASETS]
    records += [s2("E2", "moment-large", d, "grid", 0.98) for d in DATASETS]
    # E1c full-data grid: the values the oracle must use.
    records += [s2("E1c", "mantisv2", d, "grid", 0.72) for d in DATASETS]
    records += [s2("E1c", "moment-large", d, "grid", 0.71) for d in DATASETS]
    # per_class_5 keeps every grid experiment (no inner split there).
    records += [s2("E1", "mantisv2", d, "grid", 0.80, budget="per_class_5")
                for d in DATASETS]
    # E1b chronos fraction grid trains on 100% too.
    records += [s2("E1b", "chronos-bolt-base", d, "grid", 0.69) for d in DATASETS]

    summary = summarise(*frame(tmp_path, records))
    oracle = summary["oracle"]

    assert oracle[("mantisv2", DATASETS[0], "fraction_1.0")]["accuracy"] == pytest.approx(0.72)
    assert (oracle[("moment-large", DATASETS[0], "fraction_1.0")]["accuracy"]
            == pytest.approx(0.71))
    assert oracle[("chronos-bolt-base", DATASETS[0], "fraction_1.0")]["accuracy"] == \
        pytest.approx(0.69)
    assert oracle[("mantisv2", DATASETS[0], "per_class_5")]["accuracy"] == pytest.approx(0.80)
    # moment-base has only an inner-80% fraction grid: no full-data oracle row.
    assert ("moment-base", DATASETS[0], "fraction_1.0") not in oracle
    # Gates never see E1c.
    assert summary["gates"]["E1"]["verdict"].startswith("missing:")
    text = render(summary)
    assert "only full-data grid cells count" in text
    assert "never used for a gate" in text


def test_render_lists_gate_verdicts_and_missing_models(tmp_path):
    records = _free_refs(DATASETS[:3]) + [s2("E1", "mantisv2", d, "tuned", 0.72)
                                          for d in DATASETS[:3]]
    s2_df, pilot_df = frame(tmp_path, records)
    text = render(summarise(s2_df, pilot_df, {
        "moment-large": {"available": True, "reason": ""},
        "unishape": {"available": False, "reason": "clone missing"},
    }))

    assert "# Phase 1 signal2 summary" in text
    assert "## Gate verdicts" in text
    for name in ("E1", "E2", "E3"):
        assert f"**{name}:**" in text
    assert "missing: clone missing" in text
    assert "| moment-large | loaded (no records yet) |" in text
    assert "No interpretation." in text


def test_render_handles_empty_runlog(tmp_path):
    s2_df, pilot_df = frame(tmp_path, [])
    summary = summarise(s2_df, pilot_df, {})
    text = render(summary)

    assert all(summary["gates"][name]["verdict"].startswith("missing:")
               for name in ("E1", "E2", "E3"))
    assert text.count("missing:") >= 6


def test_render_discloses_oom_accumulation_recovered_cells(tmp_path):
    records = _free_refs(DATASETS[:3])
    records += [s2("E1", "mantisv2", d, "tuned", 0.72, extra={"oom_accum": {"k": 2}})
                for d in DATASETS[:3]]
    s2_df, pilot_df = frame(tmp_path, records)
    summary = summarise(s2_df, pilot_df, {})
    text = render(summary)

    assert summary["counts"]["oom_accum_cells"] == 3
    assert "- OOM-accumulation recovered cells: 3" in text
    assert "batch-coupled stages and the head full-batch" in text
    assert "redraw dropout masks" in text
