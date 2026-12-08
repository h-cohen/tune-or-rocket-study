"""Tests for scripts/paper/make_assets.py on a synthetic run log.

Covers the two rules the paper numbers hinge on: each side is averaged over its own
seeds per dataset and paired by dataset at the same budget, and datasets are averaged
last; and the win/tie/loss thresholds are inclusive at +-0.01.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "paper" / "make_assets.py"

spec = importlib.util.spec_from_file_location("make_assets", SCRIPT)
make_assets = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make_assets)


def record(dataset, budget, model, arm, seed, accuracy, status="ok", wall_s=10.0,
           cpu_cores=40, kind="pilot", gpu_model="Test GPU", device="cuda", experiment=None):
    return {
        "kind": kind,
        "run_id": f"{kind}-{dataset}-{budget}-{model}-{arm}-{seed}-{experiment}",
        "config": {"dataset": dataset, "budget": budget, "model": model, "arm": arm,
                   "seed": seed, "grad_ckpt": False, "experiment": experiment},
        "status": status,
        "extra": {"accuracy": accuracy, "device": device},
        "cost": {"wall_s": wall_s, "cpu_cores": cpu_cores, "hosted": False,
                 "gpu_model": gpu_model},
    }


def cells_of(records):
    cells, summary = make_assets.cells_frame(records)
    return cells, summary


def meta(*rows):
    return pd.DataFrame([{"name": name, "n_train": n_train} for name, n_train in rows])


def numbers(cells, metadata):
    book, info = make_assets.build_numbers(cells, metadata)
    return {f"num{name}": text for name, text in book.items}, info, book


def test_seeds_averaged_first_then_datasets():
    # Dataset A has two seeds, dataset B one seed: an unpaired cell mean would give 0.093,
    # the required order gives mean over datasets of (0.11, 0.06).
    records = [
        record("A", "per_class_5", "mantisv2", "full", 0, 0.90),
        record("A", "per_class_5", "mantisv2", "full", 1, 0.92),
        record("B", "per_class_5", "mantisv2", "full", 0, 0.56),
        record("A", "per_class_5", "none", "rocketpfn", 0, 0.80),
        record("A", "per_class_5", "none", "rocketpfn", 1, 0.80),
        record("B", "per_class_5", "none", "rocketpfn", 0, 0.50),
        record("A", "per_class_5", "none", "mr_hydra", 0, 0.79),
        record("A", "per_class_5", "none", "mr_hydra", 1, 0.79),
        record("B", "per_class_5", "none", "mr_hydra", 0, 0.49),
    ]
    cells, _ = cells_of(records)
    values, info, _ = numbers(cells, meta(("A", 100.0), ("B", 1000.0)))
    assert values["numFullDeltaMantisFiveRocketpfn"] == "+0.085"
    assert info["full_delta"][("mantisv2", "per_class_5", "rocketpfn")]["mean_delta"] == pytest.approx(0.085)
    # mr_hydra reference: (0.11 + 0.13) / 2 = 0.12 on A, 0.07 on B -> mean 0.095
    assert values["numFullDeltaMantisFiveMrhydra"] == "+0.095"


def test_full_delta_and_full_stat_share_one_seed_mean_definition():
    """Every FullDelta macro must equal its FullStat*Mean partner (one definition, R1 style).

    Here the full arm has one seed and the references three, so a seed-level merge would compare
    full's seed-0 cell with the reference's seed-0 cell only, while the paired statistics use the
    reference's seed mean.  Both must average each side over its own seeds first.
    """
    models = make_assets.ALL_MODELS
    records = []
    for model in models:
        for budget in make_assets.BUDGETS:
            for ds, value in (("A", 0.60), ("B", 0.64)):
                records.append(record(ds, budget, model, "full", 0, value))
    for budget in make_assets.BUDGETS:
        for ds in ("A", "B"):
            for seed in (0, 1, 2):
                records.append(record(ds, budget, "none", "rocketpfn", seed, 0.55 + 0.01 * seed))
                records.append(record(ds, budget, "none", "mr_hydra", seed, 0.50 + 0.01 * seed))
    cells, _ = cells_of(records)
    values, info, _ = numbers(cells, meta(("A", 100.0), ("B", 200.0)))
    pairs = 0
    for model in models:
        for budget in make_assets.BUDGETS:
            for ref in make_assets.REF_ARMS:
                suffix = (f"{make_assets.MODEL_MACRO[model]}"
                          f"{make_assets.BUDGET_MACRO[budget]}{make_assets.REF_MACRO[ref]}")
                assert values[f"numFullDelta{suffix}"] == values[f"numFullStat{suffix}Mean"], suffix
                pairs += 1
    assert pairs == len(models) * len(make_assets.BUDGETS) * len(make_assets.REF_ARMS)
    # rocketpfn seed mean = 0.56 on both datasets; full mean = 0.62 -> +0.060.
    assert values["numFullDeltaUnishapeFiveRocketpfn"] == "+0.060"


def test_tab_main_full_row_matches_full_stat_definition():
    records = []
    for model in make_assets.BASE_MODELS:
        for budget in make_assets.BUDGETS:
            for ds in ("A", "B"):
                for arm in make_assets.MAIN_ARMS:
                    records.append(record(ds, budget, model, arm, 0, 0.60))
    for budget in make_assets.BUDGETS:
        for ds in ("A", "B"):
            for seed in (0, 1, 2):
                records.append(record(ds, budget, "none", "rocketpfn", seed, 0.55))
                records.append(record(ds, budget, "none", "mr_hydra", seed, 0.52))
    cells, _ = cells_of(records)
    values, _, _ = numbers(cells, meta(("A", 100.0), ("B", 200.0)))
    tex = make_assets.table_main(cells)
    full_rows = [line for line in tex.splitlines() if line.startswith("full & ")]
    assert len(full_rows) == len(make_assets.BASE_MODELS)
    for model, row in zip(make_assets.BASE_MODELS, full_rows):
        cells_row = [part.strip() for part in row.rstrip(" \\").split("&")]
        macro = make_assets.MODEL_MACRO[model]
        assert cells_row[2] == values[f"numFullDelta{macro}FiveRocketpfn"], model
        assert cells_row[4] == values[f"numFullDelta{macro}FullRocketpfn"], model


def test_wtl_thresholds_are_inclusive():
    base = [record(ds, "per_class_5", m, a, s, 0.0)
            for ds in ("A", "B", "C")
            for m in make_assets.BASE_MODELS
            for a in make_assets.WTL_ARMS for s in (0, 1)]
    # reference = 0.5 on every dataset/seed
    refs = [record(ds, "per_class_5", "none", arm, seed, 0.5)
            for ds in ("A", "B", "C") for arm in make_assets.REF_ARMS for seed in (0, 1)]
    # best FM per dataset: +0.020 (win), +0.010 (tie, boundary), -0.020 (loss)
    deltas = {"A": 0.520, "B": 0.510, "C": 0.480}
    records = []
    for item in base:
        ds, seed = item["config"]["dataset"], item["config"]["seed"]
        if item["config"]["model"] == "mantisv2" and item["config"]["arm"] == "full":
            item["extra"]["accuracy"] = deltas[ds]
        elif item["config"]["dataset"] in deltas:
            item["extra"]["accuracy"] = 0.10 + 0.01 * seed
        records.append(item)
    records += refs
    cells, _ = cells_of(records)
    values, info, _ = numbers(cells, meta(("A", 10.0), ("B", 20.0), ("C", 30.0)))
    assert (values["numWinsFive"], values["numTiesFive"], values["numLossesFive"]) == ("1", "1", "1")
    assert info["wtl"]["per_class_5"]["n"] == 3


def test_best_fm_scores_seed_means_before_taking_maximum():
    """R1: a candidate is scored by its seed mean; the best arm may differ per seed.

    MantisV2 full wins seed 0 (0.90 vs 0.80) but loses seed 1 (0.50 vs 0.80).  Per-seed
    maximisation would report 0.85; the required seed-mean-then-max order reports 0.80 and
    selects Moment-base LoRA.
    """
    records = [
        record("A", "per_class_5", "mantisv2", "full", 0, 0.90),
        record("A", "per_class_5", "mantisv2", "full", 1, 0.50),
        record("A", "per_class_5", "moment-base", "lora", 0, 0.80),
        record("A", "per_class_5", "moment-base", "lora", 1, 0.80),
    ] + [record("A", "per_class_5", "none", arm, seed, value)
         for arm, value in (("rocketpfn", 0.60), ("mr_hydra", 0.55))
         for seed in (0, 1)]
    cells, _ = cells_of(records)
    refs = make_assets.reference_table(cells)
    fm = make_assets.best_fm_cells(cells, refs)
    assert float(fm["accuracy"].iloc[0]) == pytest.approx(0.80)
    assert fm["arm"].iloc[0] == "lora"
    assert fm["model"].iloc[0] == "moment-base"
    assert float(fm["delta"].iloc[0]) == pytest.approx(0.20)
    values, info, _ = numbers(cells, meta(("A", 100.0)))
    assert values["numWtlDeltaFive"] == "+0.200"
    assert values["numBestFmDeltaAllFive"] == "+0.200"
    assert info["wtl"]["per_class_5"]["wins"] == 1



    # best FM takes the max over FM arms, never scratch.
    records = [
        record("A", "per_class_5", "mantisv2", "lora", 0, 0.70),
        record("A", "per_class_5", "chronos-bolt-base", "full", 0, 0.75),
        record("A", "per_class_5", "chronos-bolt-base", "scratch", 0, 0.99),
        record("A", "per_class_5", "none", "rocketpfn", 0, 0.60),
        record("A", "per_class_5", "none", "mr_hydra", 0, 0.55),
    ]
    cells, _ = cells_of(records)
    refs = make_assets.reference_table(cells)
    fm = make_assets.best_fm_cells(cells, refs)
    assert float(fm["accuracy"].iloc[0]) == pytest.approx(0.75)
    assert float(fm["delta"].iloc[0]) == pytest.approx(0.15)


def test_small_deltas_print_unsigned_zero():
    """|v| < 0.0005 prints as an unsigned ``0.000`` instead of ``-0.000``."""
    assert make_assets.fmt_delta(-0.0002) == "0.000"
    assert make_assets.fmt_delta(0.0004) == "0.000"
    assert make_assets.fmt_delta(-0.0005) == "-0.001"
    assert make_assets.fmt_delta(0.0005) == "+0.001"
    assert make_assets.fmt_delta(0.0123) == "+0.012"
    assert make_assets.fmt_delta(-0.0123) == "-0.012"
    assert make_assets.fmt_delta(None) == "--"

    records = [
        record("A", "fraction_1.0", "mantisv2", "full", 0, 0.5002),
        record("A", "fraction_1.0", "none", "rocketpfn", 0, 0.5),
        record("A", "fraction_1.0", "none", "mr_hydra", 0, 0.5),
    ]
    cells, _ = cells_of(records)
    values, _, _ = numbers(cells, meta(("A", 100.0)))
    assert values["numFullDeltaMantisFullRocketpfn"] == "0.000"
    assert values["numBestFmStatFullMean"] == "0.000"


def test_p_value_labels_never_render_double_equals():
    assert make_assets.fmt_p_label(0.0004) == "p<0.001"
    assert make_assets.fmt_p_label(0.0123) == "p=0.012"
    assert make_assets.fmt_p_label(None) == "--"
    assert make_assets.fmt_p(0.0004) == "<0.001"
    assert make_assets.fmt_p_label(0.0004) != "p=<0.001"


def test_coverage_lines_are_derived_from_cells():
    records = [
        record("A", "fraction_1.0", "mantisv2", arm, 0, 0.5)
        for arm in make_assets.COVERAGE_ARMS
    ] + [
        record("A", "fraction_1.0", "moment-large", arm, 0, 0.5)
        for arm in ("probe", "probe_random", "full", "grid", "tuned")
    ]
    cells, _ = cells_of(records)
    text = "\n".join(make_assets.coverage_lines(cells))
    assert ("mantisv2: probe, probe-random, head, LoRA, full, scratch, FT-TabPFN, grid, "
            "tuned") in text
    assert "moment-large: probe, probe-random, full, grid, tuned" in text
    assert "probe and full only" not in text
    assert "moment-base, chronos-bolt-base, unishape: no arms" in text


def test_oracle_table_covers_all_models_and_budgets():
    records = [
        record(ds, budget, model, "grid", 0, 0.8,
               experiment="E1c" if budget == "fraction_1.0" else "E1")
        for model in make_assets.ALL_MODELS
        for budget in make_assets.BUDGETS
        for ds in ("A", "B", "C")
    ] + [
        record(ds, budget, "none", ref, 0, 0.7)
        for budget in make_assets.BUDGETS
        for ref in make_assets.REF_ARMS
        for ds in ("A", "B", "C")
    ]
    cells, _ = cells_of(records)
    values, info, _ = numbers(cells, meta(("A", 100.0), ("B", 200.0), ("C", 300.0)))
    tex = make_assets.table_oracle(info["stats"])
    assert "5 per class" in tex and "Full data" in tex
    for model in make_assets.ALL_MODELS:
        assert make_assets.MODEL_LABEL[model] in tex
        for budget in make_assets.BUDGETS:
            assert (model, budget) in info["oracle_all"]
    assert tex.count("3/0/0") == 2 * len(make_assets.ALL_MODELS)
    assert values["numOracleMantisFiveMean"] == "+0.100"
    assert values["numOracleMantisFiveCiLo"] == "+0.100"
    assert values["numOracleMantisFiveWins"] == "3"


def test_inner_80_grid_cells_are_excluded_from_the_full_data_oracle():
    records = [
        # Inner-80% E1/E2 fraction grids score higher but must not feed the oracle.
        record("A", "fraction_1.0", "mantisv2", "grid", 0, 0.99, experiment="E1"),
        record("A", "fraction_1.0", "moment-base", "grid", 0, 0.97, experiment="E2"),
        # Full-data E1c grid is the oracle value for mantisv2.
        record("A", "fraction_1.0", "mantisv2", "grid", 0, 0.75, experiment="E1c"),
        # E1b chronos fraction grid trains on 100% of the pool.
        record("A", "fraction_1.0", "chronos-bolt-base", "grid", 0, 0.70, experiment="E1b"),
        # per_class_5 is unchanged: its E1 grid still counts.
        record("A", "per_class_5", "mantisv2", "grid", 0, 0.74, experiment="E1"),
        record("A", "fraction_1.0", "none", "rocketpfn", 0, 0.60),
        record("A", "fraction_1.0", "none", "mr_hydra", 0, 0.58),
        record("A", "per_class_5", "none", "rocketpfn", 0, 0.60),
        record("A", "per_class_5", "none", "mr_hydra", 0, 0.58),
    ]
    cells, _ = cells_of(records)
    refs = make_assets.reference_table(cells)

    full = make_assets.oracle_table(cells, refs, "mantisv2", "fraction_1.0")
    assert float(full["accuracy"].iloc[0]) == pytest.approx(0.75)
    assert float(full["delta"].iloc[0]) == pytest.approx(0.15)

    chronos = make_assets.oracle_table(cells, refs, "chronos-bolt-base", "fraction_1.0")
    assert float(chronos["accuracy"].iloc[0]) == pytest.approx(0.70)

    # moment-base has only an inner-80% fraction grid: no oracle row at full data.
    assert make_assets.oracle_table(cells, refs, "moment-base", "fraction_1.0") is None

    five = make_assets.oracle_table(cells, refs, "mantisv2", "per_class_5")
    assert float(five["accuracy"].iloc[0]) == pytest.approx(0.74)


def test_failed_cells_excluded_and_not_imputed():
    records = [
        record("A", "per_class_5", "unishape", "full", 0, 0.80),
        record("B", "per_class_5", "unishape", "full", 0, 0.0, status="oom"),
        record("A", "per_class_5", "none", "rocketpfn", 0, 0.70),
        record("B", "per_class_5", "none", "rocketpfn", 0, 0.70),
        record("A", "per_class_5", "none", "mr_hydra", 0, 0.70),
        record("B", "per_class_5", "none", "mr_hydra", 0, 0.70),
    ]
    cells, summary = cells_of(records)
    values, info, _ = numbers(cells, meta(("A", 10.0), ("B", 20.0)))
    entry = info["full_delta"][("unishape", "per_class_5", "rocketpfn")]
    assert entry["n_datasets"] == 1
    assert entry["mean_delta"] == pytest.approx(0.10)
    assert values["numFullDeltaUnishapeFiveRocketpfn"] == "+0.100"
    assert summary["failed_cells"]["pilot"] == 1


def test_duplicate_configs_collapse_to_last_ok():
    first = record("A", "per_class_5", "mantisv2", "full", 0, 0.10)
    second = record("A", "per_class_5", "mantisv2", "full", 0, 0.90)
    cells, _ = cells_of([
        first, second,
        record("A", "per_class_5", "none", "rocketpfn", 0, 0.50),
        record("A", "per_class_5", "none", "mr_hydra", 0, 0.50),
    ])
    assert len(cells) == 3
    full = cells[cells["arm"] == "full"]["accuracy"].iloc[0]
    assert float(full) == pytest.approx(0.90)


def test_formatting_and_macro_names():
    records = [
        record(ds, "fraction_1.0", "mantisv2", "full", 0, 0.8, wall_s=7200.0)
        for ds in ("A", "B")
    ] + [
        record(ds, "fraction_1.0", "mantisv2", "ft_tabpfn", 0, 0.75, wall_s=1800.0,
               gpu_model=None, device=None)
        for ds in ("A", "B")
    ] + [
        record(ds, "fraction_1.0", "none", "rocketpfn", 0, 0.7, wall_s=3600.0)
        for ds in ("A", "B")
    ] + [
        record(ds, "fraction_1.0", "none", "mr_hydra", 0, 0.7, wall_s=1800.0,
               gpu_model=None, device="cpu")
        for ds in ("A", "B")
    ]
    cells, _ = cells_of(records)
    values, _, book = numbers(cells, meta(("A", 10.0), ("B", 20.0)))
    for name in values:
        assert name[len("num"):].isalpha(), name
    assert values["numGpuHoursFull"] == "4.0"           # 2 cells x 7200 s
    assert values["numGpuHoursRocketpfn"] == "2.0"      # 2 cells x 3600 s
    assert "numGpuHoursMrHydra" not in values           # CPU-only, never a GPU arm
    assert values["numGpuHoursTotal"] == "6.0"          # CPU and derived arms excluded
    assert values["numGpuHoursFtTabpfn"] == "1.0"       # reported, not in the total
    assert values["numMrhydraCpuCoreHours"] == "40.0"   # 2 x 1800 s x 40 cores / 3600
    assert values["numFullDeltaMantisFullRocketpfn"] == "+0.100"


def test_cd_ranks_put_most_accurate_method_first():
    """Rank 1 is the most accurate method on a dataset, not the least accurate."""
    methods = [(model, "full") for model in make_assets.ALL_MODELS]
    methods += [("none", "mr_hydra"), ("none", "rocketpfn")]
    top = {method: 0.90 - 0.02 * index for index, method in enumerate(methods)}
    records = [
        record(ds, budget, model, arm, 0, value + 0.001 * offset)
        for offset, ds in enumerate(("A", "B", "C", "D"))
        for budget in make_assets.BUDGETS
        for (model, arm), value in top.items()
    ]
    cells, _ = cells_of(records)
    panel = make_assets._cd_panel(cells, "fraction_1.0")
    ranks = dict(zip(panel["labels"], panel["average_ranks"]))
    assert ranks["MantisV2"] == pytest.approx(1.0)
    assert ranks["RocketPFN"] == pytest.approx(len(methods))
    values, _, _ = numbers(cells, meta(("A", 10.0), ("B", 20.0), ("C", 30.0), ("D", 40.0)))
    assert values["numRankMantisFull"] == "1.00"
    assert values["numRankRocketpfnFull"] == f"{len(methods):.2f}"
    assert values["numRankMantisFive"] == "1.00"
    assert values["numFriedmanPFull"] not in ("--", "")
    assert values["numCdValue"] == values["numCdValueFull"]


def test_cd_ranks_average_ties():
    records = [
        record(ds, "fraction_1.0", model, arm, 0, value)
        for ds in ("A", "B", "C")
        for model, arm, value in (("mantisv2", "full", 0.90),
                                  ("moment-base", "full", 0.90),
                                  ("none", "rocketpfn", 0.70))
    ]
    cells, _ = cells_of(records)
    panel = make_assets._cd_panel(cells, "fraction_1.0")
    ranks = dict(zip(panel["labels"], panel["average_ranks"]))
    assert ranks["MantisV2"] == pytest.approx(1.5)
    assert ranks["Moment-base"] == pytest.approx(1.5)
    assert ranks["RocketPFN"] == pytest.approx(3.0)


def test_probe_gain_has_one_seed_mean_definition_and_table_matches_macro():
    """Probe gain is seed-mean paired everywhere; no cell-level ProbeGain family survives."""
    records = []
    # Uneven seed counts: a seed-level merge would report the seed-0 difference only.
    for model in make_assets.ALL_MODELS:
        offsets = {
            "A": (0.90, 0.70, (0.50, 0.90, 0.50)),
            "B": (0.80, 0.60, (0.40, 0.60, 0.80)),
        }
        for ds, (pre0, pre1, rand) in offsets.items():
            records.append(record(ds, "fraction_1.0", model, "probe", 0, pre0))
            records.append(record(ds, "fraction_1.0", model, "probe", 1, pre1))
            for seed, value in enumerate(rand):
                records.append(record(ds, "fraction_1.0", model, "probe_random", seed, value))
    cells, _ = cells_of(records)
    values, _, _ = numbers(cells, meta(("A", 100.0), ("B", 200.0)))

    # A: (0.80 - 0.6333) = 0.1667; B: (0.70 - 0.60) = 0.10 -> +0.133 for every model.
    assert not any(name.startswith("numProbeGain") for name in values)

    tex = make_assets.table_pretrain(cells)
    for model in make_assets.ALL_MODELS:
        macro = make_assets.MODEL_MACRO[model]
        assert values[f"numProbeRand{macro}FullMean"] == "+0.133"
        label = make_assets.MODEL_LABEL[model]
        row = [line for line in tex.splitlines() if line.startswith(f"{label} & ")][0]
        columns = [part.strip() for part in row.rstrip(" \\").split("&")]
        # Model, pre., rand., gain, FT, scratch, gain.
        assert columns[1] == "0.750"
        assert columns[2] == "0.617"
        assert columns[3] == values[f"numProbeRand{macro}FullMean"]


def test_random_probe_minus_mrhydra_has_per_model_budget_macros():
    records = [
        record(ds, budget, "unishape", "probe_random", seed, value)
        for ds in ("A", "B")
        for budget in make_assets.BUDGETS
        for seed, value in ((0, 0.60), (1, 0.80))
    ] + [
        record(ds, budget, "none", "mr_hydra", seed, value)
        for ds in ("A", "B")
        for budget in make_assets.BUDGETS
        for seed, value in ((0, 0.50), (1, 0.70), (2, 0.60))
    ]
    cells, _ = cells_of(records)
    values, info, _ = numbers(cells, meta(("A", 100.0), ("B", 200.0)))
    for budget in make_assets.BUDGETS:
        suffix = make_assets.BUDGET_MACRO[budget]
        assert values[f"numRandomProbeMinusMrhydraUnishape{suffix}"] == "+0.100"
    assert values["numRandomProbeMinusMrhydraMean"] == "+0.100"
    assert info["random_probe_mr"]["pairs"] == 4


def test_spearman_pvalues_are_registered_for_both_budgets():
    datasets = ("A", "B", "C", "D", "E")
    records = []
    for index, ds in enumerate(datasets):
        for budget in make_assets.BUDGETS:
            for model in make_assets.ALL_MODELS:
                records.append(record(ds, budget, model, "full", 0, 0.50 + 0.03 * index))
            records.append(record(ds, budget, "none", "rocketpfn", 0, 0.55))
            records.append(record(ds, budget, "none", "mr_hydra", 0, 0.54))
    cells, _ = cells_of(records)
    values, _, _ = numbers(cells, meta(*[(ds, 100.0 + 100.0 * i)
                                        for i, ds in enumerate(datasets)]))
    for budget in make_assets.BUDGETS:
        suffix = make_assets.BUDGET_MACRO[budget]
        assert f"numSpearmanBestFmNTrain{suffix}" in values
        assert f"numSpearmanBestFmNTrain{suffix}P" in values
        assert values[f"numSpearmanBestFmNTrain{suffix}P"] != "--"


def test_tab_main_has_head_and_lora_for_every_model_present():
    records = [
        record(ds, budget, model, arm, 0, 0.60)
        for model in make_assets.ALL_MODELS
        for budget in make_assets.BUDGETS
        for ds in ("A", "B")
        for arm in make_assets.MAIN_ARMS
    ] + [
        record(ds, budget, "none", ref, 0, 0.55)
        for budget in make_assets.BUDGETS
        for ds in ("A", "B")
        for ref in make_assets.REF_ARMS
    ]
    cells, _ = cells_of(records)
    tex = make_assets.table_main(cells)
    for model in make_assets.ALL_MODELS:
        assert make_assets.MODEL_LABEL[model] in tex
    assert tex.count("head & ") == len(make_assets.ALL_MODELS)
    assert tex.count("LoRA & ") == len(make_assets.ALL_MODELS)
    assert "scratch & " not in tex

    missing = make_assets.missing_cells(
        cells[~((cells["model"] == "unishape") & (cells["arm"] == "head"))])
    assert any(entry["model"] == "unishape" and entry["arm"] == "head"
               and entry["budget"] == "per_class_5" for entry in missing)


def test_table_captions_avoid_internal_experiment_codes():
    records = [
        record(ds, budget, model, "grid", 0, 0.8,
               experiment="E1c" if budget == "fraction_1.0" else "E1")
        for model in make_assets.ALL_MODELS
        for budget in make_assets.BUDGETS
        for ds in ("A", "B", "C")
    ] + [
        record(ds, budget, "none", ref, 0, 0.7)
        for budget in make_assets.BUDGETS
        for ref in make_assets.REF_ARMS
        for ds in ("A", "B", "C")
    ]
    cells, _ = cells_of(records)
    _, info, _ = numbers(cells, meta(("A", 100.0), ("B", 200.0), ("C", 300.0)))
    for tex in (make_assets.table_main(cells),
                make_assets.table_pretrain(cells),
                make_assets.table_stats_full(info),
                make_assets.table_stats_bestfm(info),
                make_assets.table_stats_pretrain(info),
                make_assets.table_oracle(info["stats"]),
                make_assets.table_equiv(info)):
        for code in ("E1b", "E1c", "E2b", "E1", "E2", "E3"):
            assert code not in tex, (code, tex)


def test_equivalence_macro_stems_follow_the_existing_style():
    stems = {key: make_assets.equivalence_stem(key) for key in (
        "parity_fraction_1.0", "parity_per_class_5", "mantis_full_rocketpfn",
        "mantis_full_mr_hydra", "probe_gain_mantisv2", "probe_gain_unishape")}
    assert stems == {
        "parity_fraction_1.0": "BestFmFull",
        "parity_per_class_5": "BestFmFive",
        "mantis_full_rocketpfn": "MantisFullRocketpfn",
        "mantis_full_mr_hydra": "MantisFullMrhydra",
        "probe_gain_mantisv2": "MantisProbeFull",
        "probe_gain_unishape": "UnishapeProbeFull",
    }
    assert all(stem.isalpha() for stem in stems.values())
    with pytest.raises(KeyError):
        make_assets.equivalence_stem("something_else")


def test_equivalence_macros_match_their_report_frame():
    """The equivalence macros and tab_equiv are the report frame, never a second computation."""
    datasets = ("A", "B", "C")
    records = []
    for ds in datasets:
        for budget in make_assets.BUDGETS:
            for model in make_assets.ALL_MODELS:
                records.append(record(ds, budget, model, "full", 0, 0.60))
                records.append(record(ds, budget, model, "probe", 0, 0.62))
                records.append(record(ds, budget, model, "probe_random", 0, 0.55))
            for ref in make_assets.REF_ARMS:
                records.append(record(ds, budget, "none", ref, 0, 0.58))
    cells, _ = cells_of(records)
    values, info, _ = numbers(cells, meta(("A", 100.0), ("B", 200.0), ("C", 300.0)))
    frame = info["equivalence"]["frame"]
    keys = list(frame["key"].drop_duplicates())
    assert len(keys) == 6
    for key in keys:
        stem = make_assets.equivalence_stem(key)
        assert values[f"numEquivMde{stem}"] != "--"
        for suffix in ("DTwo", "DThree"):
            for label in ("Bootstrap", "SignedRank"):
                verdict = values[f"numEquiv{label}Verdict{stem}{suffix}"]
                assert verdict in ("equivalent", "not equivalent", "inconclusive"), verdict
                p_text = values[f"numEquiv{label}P{stem}{suffix}"]
                assert p_text == "<0.001" or 0.0 <= float(p_text) <= 1.0, p_text
    two = frame[np.isclose(frame["delta"], 0.02)]
    assert values["numEquivCountBootstrapDTwo"] == str(
        int((two["boot_verdict"] == "equivalent").sum()))
    assert values["numEquivCountSignedRankDTwo"] == str(
        int((two["wilcoxon_verdict"] == "equivalent").sum()))
    wide = frame.drop_duplicates("key")
    assert values["numEquivMdeSmallest"] == f"{wide['mde_t'].min():.3f}"
    assert values["numEquivMdeLargest"] == f"{wide['mde_t'].max():.3f}"

    tex = make_assets.table_equiv(info)
    assert "\\label{tab:equiv}" in tex
    assert "Holm" in tex and "0.02" in tex and "0.03" in tex
    for key in keys:
        assert str(wide.set_index("key").loc[key, "comparison"]) in tex
    body = tex.split("\\midrule", 1)[1].split("\\bottomrule", 1)[0]
    rows = [line for line in body.splitlines() if line.strip().endswith("\\\\")]
    assert len(rows) == 6


def test_equivalence_block_marks_missing_data_instead_of_verdicts():
    records = [
        record("A", "fraction_1.0", "mantisv2", "full", 0, 0.60),
        record("A", "fraction_1.0", "none", "rocketpfn", 0, 0.58),
        record("A", "fraction_1.0", "none", "mr_hydra", 0, 0.57),
    ]
    cells, _ = cells_of(records)
    values, _, book = numbers(cells, meta(("A", 100.0)))
    stem = make_assets.equivalence_stem("parity_fraction_1.0")
    assert values[f"numEquivMde{stem}"] == "--"
    assert values[f"numEquivBootstrapVerdict{stem}DTwo"] == "--"
    assert any(name == f"EquivMde{stem}" for name, _ in book.missing)
    assert values["numEquivCountBootstrapDTwo"] == "0"


def test_equiv_caption_lists_all_five_comparison_families():
    """The caption must name every Holm family and its size, not the old single family."""
    records = ladder_records()
    for budget in make_assets.BUDGETS:
        for offset, dataset in enumerate(("A", "B", "C")):
            for index, (model, base) in enumerate(FM_PAIR_BASE.items()):
                accuracy = base + 0.005 * offset - 0.01 * index
                records.append(record(dataset, budget, model, "full", 0, accuracy))
                records.append(record(dataset, budget, model, "probe", 0, accuracy - 0.02))
                records.append(record(dataset, budget, model, "probe_random", 0, accuracy - 0.05))
    cells, _ = cells_of(records)
    _, info, _ = numbers(cells, meta(("A", 100.0), ("B", 200.0), ("C", 300.0)))
    sizes = (info["equivalence"]["frame"].drop_duplicates("key")
             .groupby("family", observed=True).size().to_dict())
    assert sizes == {"parity": 2, "mantis_full": 2, "probe_gain": 2, "ladder": 6,
                     "fm_minirocket": 10}
    caption = make_assets.table_equiv(info).split("\\caption{", 1)[1].split(
        "\\label{tab:equiv}", 1)[0]
    for expected in ("best FM vs.\\ best free (2)",
                     "MantisV2 full vs.\\ its two references (2)",
                     "the two probe-gain models vs.\\ probe-random (2)",
                     "the MiniRocket ladder (three pairs $\\times$ two budgets) (6)",
                     "the five fine-tuned models vs.\\ MiniRocket "
                     "(five models $\\times$ two budgets) (10)"):
        assert expected in caption, expected


def test_stats_full_caption_names_the_two_references():
    records = [
        record(ds, budget, model, "full", 0, 0.60)
        for ds in ("A", "B", "C") for budget in make_assets.BUDGETS
        for model in make_assets.ALL_MODELS
    ] + [
        record(ds, budget, "none", ref, 0, 0.58)
        for ds in ("A", "B", "C") for budget in make_assets.BUDGETS
        for ref in make_assets.REF_ARMS
    ]
    cells, _ = cells_of(records)
    _, info, _ = numbers(cells, meta(("A", 100.0), ("B", 200.0), ("C", 300.0)))
    caption = make_assets.table_stats_full(info).split("\\caption{", 1)[1].split(
        "\\label{tab:stats-full}", 1)[0]
    assert "two stronger training-free baselines, RocketPFN and MR-Hydra" in caption
    assert "the two training-free baselines" not in caption


def test_deterministic_outputs(tmp_path):
    datasets = ("A", "B", "C")
    records = [
        record(ds, budget, "mantisv2", arm, seed, 0.8 + 0.01 * seed)
        for ds in datasets
        for budget in ("per_class_5", "fraction_1.0")
        for arm in ("full", "probe") for seed in (0, 1)
    ] + [
        record(ds, budget, "none", arm, seed, 0.7)
        for ds in datasets
        for budget in ("per_class_5", "fraction_1.0")
        for arm in ("rocketpfn", "mr_hydra") for seed in (0, 1)
    ]
    runlog = tmp_path / "runlog.jsonl"
    runlog.write_text("\n".join(json.dumps(row) for row in records) + "\n", encoding="utf-8")
    metadata = tmp_path / "metadata.csv"
    metadata.write_text("name,n_train\nA,100\nB,200\nC,300\n", encoding="utf-8")

    first, second = tmp_path / "a", tmp_path / "b"
    assert make_assets.main(["--out", str(first), "--runlog", str(runlog),
                             "--metadata", str(metadata)]) == 0
    assert make_assets.main(["--out", str(second), "--runlog", str(runlog),
                             "--metadata", str(metadata)]) == 0
    for name in ("numbers.tex", "tab_main.tex", "tab_pretrain.tex", "tab_stats_full.tex",
                 "tab_stats_bestfm.tex", "tab_stats_pretrain.tex", "tab_minirocket_pairs.tex",
                 "tab_oracle.tex", "tab_equiv.tex", "provenance.md", "fig_delta.pdf",
                 "fig_cost.pdf", "fig_cd.pdf"):
        assert (first / name).exists(), name
        if name.endswith((".tex", ".md")):
            assert (first / name).read_text() == (second / name).read_text(), name
    assert (first / "numbers.tex").read_text() == (second / "numbers.tex").read_text()
    for name in ("fig_delta.pdf", "fig_cost.pdf", "fig_cd.pdf"):
        assert (first / name).read_bytes() == (second / name).read_bytes(), name
    for name in ("numbers.tex", "tab_main.tex", "tab_pretrain.tex", "tab_stats_full.tex",
                 "tab_stats_bestfm.tex", "tab_stats_pretrain.tex", "tab_minirocket_pairs.tex",
                 "tab_oracle.tex", "tab_equiv.tex", "provenance.md"):
        assert "p=<" not in (first / name).read_text(), name


def test_appendix_table_files_place_the_float_right_after_the_heading():
    """Appendix layout (paper_r5 items 1-2): each table prints after its own section heading.

    ``[t]`` let tab_main print above ``\\section{All arms}`` and orphaned tab_equiv from its
    heading, and tab_equiv was ~41pt wider than ``\\linewidth``.  Neither fix may touch a value.
    """
    records = [
        record(ds, budget, model, arm, 0, 0.60 + 0.001 * index)
        for index, ds in enumerate(("A", "B", "C"))
        for model in make_assets.BASE_MODELS
        for budget in make_assets.BUDGETS
        for arm in make_assets.MAIN_ARMS
    ] + [
        record(ds, budget, "none", ref, 0, 0.55)
        for budget in make_assets.BUDGETS
        for ds in ("A", "B", "C")
        for ref in make_assets.REF_ARMS
    ]
    cells, _ = cells_of(records)
    _, info, _ = numbers(cells, meta(("A", 100.0), ("B", 200.0), ("C", 300.0)))

    main_tex = make_assets.table_main(cells)
    assert "\\begin{table}[!htbp]" in main_tex
    assert "\\begin{table}[t]" not in main_tex
    # The next appendix section heading must start a fresh page, so its table follows it.
    assert main_tex.rstrip().endswith("\\clearpage")

    equiv_tex = make_assets.table_equiv(info)
    assert "\\begin{table}[!htbp]" in equiv_tex
    # The tabular is scaled to the text width, never clipped or reordered.
    assert "\\resizebox{\\linewidth}{!}{%" in equiv_tex
    assert "\\end{tabular}}" in equiv_tex
    assert equiv_tex.count("\\begin{tabular}") == equiv_tex.count("\\end{tabular}}") == 1
    # Scaling is a box operation around the tabular: every row and cell is still there.
    body = equiv_tex.split("\\midrule", 1)[1].split("\\bottomrule", 1)[0]
    rows = [line for line in body.splitlines() if line.strip().endswith("\\\\")]
    assert len(rows) == 6
    assert all("&" in row for row in rows)


def test_provenance_states_the_equivalence_count_and_macro_order(tmp_path):
    """provenance.md is reproducible: the two formerly hand-edited lines come from the generator."""
    assert make_assets._count_word(0) == "No"
    assert make_assets._count_word(6) == "Six"
    assert make_assets._count_word(11) == "11"

    datasets = ("A", "B", "C")
    records = []
    for ds in datasets:
        for budget in make_assets.BUDGETS:
            for model in make_assets.ALL_MODELS:
                records.append(record(ds, budget, model, "full", 0, 0.60))
                records.append(record(ds, budget, model, "probe", 0, 0.62))
                records.append(record(ds, budget, model, "probe_random", 0, 0.55))
            for ref in make_assets.REF_ARMS:
                records.append(record(ds, budget, "none", ref, 0, 0.58))
    runlog = tmp_path / "runlog.jsonl"
    runlog.write_text("\n".join(json.dumps(row) for row in records) + "\n", encoding="utf-8")
    metadata = tmp_path / "metadata.csv"
    metadata.write_text("name,n_train\n" + "".join(f"{ds},100\n" for ds in datasets),
                        encoding="utf-8")

    out = tmp_path / "out"
    assert make_assets.main(["--out", str(out), "--runlog", str(runlog),
                             "--metadata", str(metadata)]) == 0
    provenance = (out / "provenance.md").read_text()
    assert "- Six comparisons in three families: best FM vs best free (two budgets), " in provenance
    assert ("`\\numEquivSignedRankVerdict<Stem>DThree`/`DTwo` with their `\\numEquiv*P*` "
            "Holm-adjusted p-values") in provenance
    assert "Six comparisons" in provenance
    assert "- 6 comparisons in three families" not in provenance


def test_strict_fails_on_missing_paper_cell(tmp_path):
    datasets = ("A", "B", "C", "D")
    records = []
    for ds in datasets:
        for budget in make_assets.BUDGETS:
            failed = ds == "B" and budget == "per_class_5"
            records.append(record(ds, budget, "moment-large", "full", 0, 0.8,
                                  status="oom" if failed else "ok"))
            records.append(record(ds, budget, "moment-large", "probe", 0, 0.7))
            for ref in make_assets.REF_ARMS:
                records.append(record(ds, budget, "none", ref, 0, 0.6))
    runlog = tmp_path / "runlog.jsonl"
    runlog.write_text("\n".join(json.dumps(row) for row in records) + "\n", encoding="utf-8")
    metadata = tmp_path / "metadata.csv"
    metadata.write_text("name,n_train\n" + "".join(f"{ds},100\n" for ds in datasets),
                        encoding="utf-8")

    assert make_assets.main(["--out", str(tmp_path / "loose"), "--runlog", str(runlog),
                             "--metadata", str(metadata)]) == 0
    assert make_assets.main(["--out", str(tmp_path / "strict"), "--runlog", str(runlog),
                             "--metadata", str(metadata), "--strict"]) == 1
    provenance = (tmp_path / "strict" / "provenance.md").read_text()
    assert "moment-large / full / per_class_5" in provenance


def test_superseded_ok_records_are_listed_not_double_counted(tmp_path):
    # E2c reruns an existing cell with the identical config: the later `ok` record is used, the
    # earlier one is listed as superseded, and the cell is still counted once.
    datasets = ("A", "B", "C", "D")
    records = []
    for dataset in datasets:
        for budget in make_assets.BUDGETS:
            records.append(record(dataset, budget, "moment-large", "full", 0, 0.8,
                                  experiment="E2"))
            records.append(record(dataset, budget, "moment-large", "probe", 0, 0.7,
                                  experiment="E2"))
            for ref in make_assets.REF_ARMS:
                records.append(record(dataset, budget, "none", ref, 0, 0.6))
    rerun = record("A", "per_class_5", "moment-large", "full", 0, 0.9, experiment="E2")
    rerun["run_id"] += "-rerun"
    records.append(rerun)
    runlog = tmp_path / "runlog.jsonl"
    runlog.write_text("\n".join(json.dumps(row) for row in records) + "\n", encoding="utf-8")
    metadata = tmp_path / "metadata.csv"
    metadata.write_text("name,n_train\n" + "".join(f"{ds},100\n" for ds in datasets),
                        encoding="utf-8")

    cells, summary = make_assets.load_cells(runlog)

    full = cells[cells["arm"] == "full"]
    assert len(full) == len(datasets) * len(make_assets.BUDGETS)  # one row per cell, no double
    used = float(full[(full["dataset"] == "A")
                      & (full["budget"] == "per_class_5")]["accuracy"].iloc[0])
    assert used == pytest.approx(0.9)  # the later record of the config
    assert [entry["arm"] for entry in summary["superseded"]] == ["full"]
    assert summary["superseded"][0]["n_ok"] == 2
    assert summary["superseded"][0]["used"].endswith("-rerun")
    assert summary["superseded"][0]["superseded"] == [
        record("A", "per_class_5", "moment-large", "full", 0, 0.8, experiment="E2")["run_id"]]

    assert make_assets.main(["--out", str(tmp_path / "assets"), "--runlog", str(runlog),
                             "--metadata", str(metadata)]) == 0
    provenance = (tmp_path / "assets" / "provenance.md").read_text()
    assert "### Superseded `ok` records" in provenance
    assert "- Cells with a superseded `ok` record: 1." in provenance
    assert ("  - pilot / moment-large / full / per_class_5 / A / seed 0: 2 `ok` record(s); used "
            in provenance)
    assert "used `pilot-A-per_class_5-moment-large-full-0-E2-rerun`" in provenance
    assert "superseded `pilot-A-per_class_5-moment-large-full-0-E2`." in provenance
    assert ("- Gradient-checkpointed runs dropped as a second copy of a cell whose "
            "non-checkpointed record also succeeded: 0") in provenance


def test_checkpointed_sibling_is_never_a_second_row():
    # Both variants of one cell succeeded: the non-checkpointed record is the cell, the
    # checkpointed one is dropped (never averaged in twice). Same rule as a failed sibling.
    plain = record("A", "fraction_1.0", "unishape", "full", 0, 0.50, experiment="E2")
    checkpointed = record("A", "fraction_1.0", "unishape", "full", 0, 0.90, experiment="E2")
    checkpointed["config"]["grad_ckpt"] = True
    cells, summary = cells_of([plain, checkpointed])

    assert len(cells) == 1
    assert float(cells["accuracy"].iloc[0]) == pytest.approx(0.50)
    assert summary["duplicate_siblings"] == 1
    # The checkpointed-only case still counts (no non-checkpointed success exists).
    cells, summary = cells_of([checkpointed])
    assert len(cells) == 1 and summary["duplicate_siblings"] == 0


# ---------------------------------------------------------------- ROCKET ladder (E4)

LADDER_VALUES = {"minirocket_ridge": 0.70, "mr_hydra": 0.75, "rocketpfn": 0.80}


def ladder_records(datasets=("A", "B", "C"), values=None, wall_s=600.0, cpu_cores=8):
    """MiniRocket / MR-Hydra / RocketPFN cells at both budgets (CPU cells, no GPU model)."""
    values = LADDER_VALUES if values is None else values
    records = []
    for budget in make_assets.BUDGETS:
        for dataset in datasets:
            for seed in (0, 1, 2):
                for arm, value in values.items():
                    records.append(record(dataset, budget, "none", arm, seed, value,
                                          gpu_model=None, device="cpu", wall_s=wall_s,
                                          cpu_cores=cpu_cores))
    return records


def test_ladder_macros_and_main_table_row():
    """E4: MiniRocket appears as a training-free row and in the paired ladder macros."""
    cells, _ = cells_of(ladder_records())
    values, info, _ = numbers(cells, meta(("A", 100.0), ("B", 200.0), ("C", 300.0)))

    assert len(info["stats"]["ladder"]) == 6  # three pairs x two budgets
    assert values["numLadderMiniRocketFiveMrhydraMean"] == "-0.050"
    assert values["numLadderMiniRocketFullRocketpfnMean"] == "-0.100"
    assert values["numLadderMrhydraFullRocketpfnMean"] == "-0.050"
    assert values["numLadderMiniRocketFullMrhydraP"] != "--"
    assert info["stats"]["ladder"][("minirocket_ridge", "mr_hydra", "per_class_5")]["n"] == 3

    tex = make_assets.table_main(cells)
    rows = [line for line in tex.splitlines() if line.startswith("MiniRocket & ")]
    assert len(rows) == 1
    columns = [part.strip() for part in rows[0].rstrip(" \\").split("&")]
    assert columns[1] == "0.700" and columns[3] == "0.700"
    # Same definition as the ladder macro: seed-mean difference vs RocketPFN.
    assert columns[2] == values["numLadderMiniRocketFiveRocketpfnMean"]
    assert columns[4] == values["numLadderMiniRocketFullRocketpfnMean"]

    # CPU-only arm: CPU core-hours (18 cells x 600 s x 8 cores / 3600), never GPU-hours.
    assert values["numMiniRocketCpuCoreHours"] == "24.0"
    assert "numGpuHoursMinirocketRidge" not in values
    assert values["numGpuHoursTotal"] == "0.0"


def test_cd_panel_includes_the_minirocket_arm():
    cells, _ = cells_of(ladder_records(
        values={"minirocket_ridge": 0.85, "mr_hydra": 0.80, "rocketpfn": 0.75}))
    panel = make_assets._cd_panel(cells, "fraction_1.0")
    ranks = dict(zip(panel["labels"], panel["average_ranks"]))
    assert ranks["MiniRocket"] == pytest.approx(1.0)
    assert panel["k"] == 3
    values, _, _ = numbers(cells, meta(("A", 100.0), ("B", 200.0), ("C", 300.0)))
    assert values["numRankMiniRocketFull"] == "1.00"
    assert values["numRankMiniRocketFive"] == "1.00"


def test_equivalence_stem_handles_ladder_keys():
    stems = {key: make_assets.equivalence_stem(key) for key in (
        "ladder_minirocket_ridge_mr_hydra_per_class_5",
        "ladder_minirocket_ridge_rocketpfn_fraction_1.0",
        "ladder_mr_hydra_rocketpfn_fraction_1.0")}
    assert stems == {
        "ladder_minirocket_ridge_mr_hydra_per_class_5": "LadderMiniRocketFiveMrhydra",
        "ladder_minirocket_ridge_rocketpfn_fraction_1.0": "LadderMiniRocketFullRocketpfn",
        "ladder_mr_hydra_rocketpfn_fraction_1.0": "LadderMrhydraFullRocketpfn",
    }
    assert all(stem.isalpha() for stem in stems.values())


def test_ladder_equivalence_joins_the_report_only_when_its_cells_exist():
    without = [item for item in ladder_records() if item["config"]["arm"] != "minirocket_ridge"]
    cells, _ = cells_of(without)
    values, info, _ = numbers(cells, meta(("A", 100.0), ("B", 200.0), ("C", 300.0)))
    keys = list(info["equivalence"]["frame"]["key"].drop_duplicates())
    assert len(keys) == 6 and not any(key.startswith("ladder_") for key in keys)

    cells, _ = cells_of(ladder_records())
    values, info, _ = numbers(cells, meta(("A", 100.0), ("B", 200.0), ("C", 300.0)))
    frame = info["equivalence"]["frame"]
    keys = list(frame["key"].drop_duplicates())
    assert len(keys) == 12  # six existing comparisons + three ladder pairs x two budgets
    ladder = frame[frame["family"] == "ladder"]
    assert len(ladder) == 6 * 3  # six pair/budget comparisons x margins 0.01/0.02/0.03
    assert set(ladder["n_datasets"]) == {3}
    for key in (key for key in keys if key.startswith("ladder_")):
        stem = make_assets.equivalence_stem(key)
        assert values[f"numEquivMde{stem}"] != "--"
        assert values[f"numEquivBootstrapVerdict{stem}DTwo"] in (
            "equivalent", "not equivalent", "inconclusive")


def test_minirocket_cells_are_required_once_the_arm_has_data():
    """A partially run E4 is flagged by --strict, never silently averaged in."""
    records = [item for item in ladder_records()
               if not (item["config"]["arm"] == "minirocket_ridge"
                       and item["config"]["dataset"] != "A")]
    cells, _ = cells_of(records)
    entries = [entry for entry in make_assets.missing_cells(cells)
               if entry["arm"] == "minirocket_ridge"]
    assert entries and all(entry["model"] == "none" for entry in entries)
    assert {entry["budget"] for entry in entries} == set(make_assets.BUDGETS)
    assert entries[0]["datasets"] == ["B", "C"]
    assert "tab_main" in entries[0]["tables"]


# ---------------------------------------------------------------- FM vs MiniRocket (E4)

FM_PAIR_BASE = {"mantisv2": 0.66, "moment-base": 0.64, "chronos-bolt-base": 0.62,
                "moment-large": 0.60, "unishape": 0.58}


def fm_pair_records(datasets=("A", "B", "C"), minirocket=(0.70, 0.72, 0.68)):
    """All five full fine-tune arms (one seed) plus MiniRocket + ridge (three seeds)."""
    records = []
    for budget in make_assets.BUDGETS:
        for offset, dataset in enumerate(datasets):
            for seed in (0, 1, 2):
                records.append(record(dataset, budget, "none", "minirocket_ridge", seed,
                                      minirocket[offset], gpu_model=None, device="cpu"))
            for index, (model, base) in enumerate(FM_PAIR_BASE.items()):
                records.append(record(dataset, budget, model, "full", 0,
                                      base + 0.005 * offset - 0.01 * index))
    return records


def test_fm_minirocket_pairs_have_macros_and_holm_family_of_ten():
    """Ten pairs (five models x two budgets), seeds averaged first, one Holm family."""
    cells, _ = cells_of(fm_pair_records())
    values, info, book = numbers(cells, meta(("A", 100.0), ("B", 200.0), ("C", 300.0)))

    assert len(info["stats"]["fm_minirocket"]) == 10
    raw = {}
    for model in make_assets.ALL_MODELS:
        for budget in make_assets.BUDGETS:
            stem = make_assets.fm_minirocket_stem(model, budget)
            series = make_assets.arm_reference_deltas(cells, "full", model, budget,
                                                      "minirocket_ridge")
            raw[(model, budget)] = make_assets.wilcoxon_p(series)
            assert values[f"num{stem}Mean"] == make_assets.fmt_delta(series.mean())
            # MiniRocket has three seeds, the full arm one: each side is averaged first.
            assert info["stats"]["fm_minirocket"][(model, budget)]["n"] == 3
            assert values[f"num{stem}CiLo"] != "--" and values[f"num{stem}CiHi"] != "--"
    holm = make_assets.holm_adjust(raw)
    for key, pvalue in holm.items():
        stem = make_assets.fm_minirocket_stem(*key)
        assert values[f"num{stem}P"] == make_assets.fmt_p(pvalue)
    # mantisv2 is the most accurate full arm here, unishape the least: delta is FM - MiniRocket.
    assert float(values["numFmVsMiniMantisFiveMean"]) > float(values["numFmVsMiniUnishapeFiveMean"])
    # Hand check at 5 per class: A 0.660-0.700, B 0.665-0.720, C 0.670-0.680 -> mean -0.035.
    assert values["numFmVsMiniMantisFiveMean"] == "-0.035"
    assert not any(name.startswith("Ladder") for name, _ in book.missing)


def test_minirocket_pairs_table_is_compact_and_matches_the_macros():
    cells, _ = cells_of(fm_pair_records())
    values, info, _ = numbers(cells, meta(("A", 100.0), ("B", 200.0), ("C", 300.0)))
    tex = make_assets.table_minirocket_pairs(info)
    assert "\\label{tab:minirocket-pairs}" in tex
    assert "Holm-adjusted over the 5 models $\\times$ 2 budgets family" in tex
    body = tex.split("\\midrule", 1)[1].split("\\bottomrule", 1)[0]
    rows = [line for line in body.splitlines() if line.strip().endswith("\\\\")]
    assert len(rows) == 5
    for model, row in zip(make_assets.ALL_MODELS, rows):
        columns = [part.strip() for part in row.rstrip(" \\").split("&")]
        assert columns[0] == make_assets.MODEL_LABEL[model]
        for budget, offset in (("per_class_5", 1), ("fraction_1.0", 3)):
            entry = info["stats"]["fm_minirocket"][(model, budget)]
            stem = make_assets.fm_minirocket_stem(model, budget)
            assert columns[offset] == make_assets._delta_ci(entry)
            assert columns[offset + 1] == values[f"num{stem}P"]


def test_fm_minirocket_block_joins_only_when_e4_has_cells():
    records = [item for item in fm_pair_records()
               if item["config"]["arm"] != "minirocket_ridge"]
    cells, _ = cells_of(records)
    values, info, _ = numbers(cells, meta(("A", 100.0), ("B", 200.0), ("C", 300.0)))
    assert info["stats"]["fm_minirocket"] == {}
    assert not any(name.startswith("numFmVsMini") for name in values)
    keys = list(info["equivalence"]["frame"]["key"].drop_duplicates())
    assert len(keys) == 6 and not any(key.startswith("fm_minirocket_") for key in keys)

    cells, _ = cells_of(fm_pair_records())
    values, info, _ = numbers(cells, meta(("A", 100.0), ("B", 200.0), ("C", 300.0)))
    frame = info["equivalence"]["frame"]
    keys = list(frame["key"].drop_duplicates())
    assert len(keys) == 16  # six existing comparisons + five models x two budgets
    pairs = frame[frame["family"] == "fm_minirocket"]
    assert len(pairs) == 10 * 3  # ten pairs x margins 0.01/0.02/0.03
    assert set(pairs["n_datasets"]) == {3}
    assert (pairs["boot_p_holm"] >= pairs["boot_p_raw"] - 1e-12).all()
    for key in (key for key in keys if key.startswith("fm_minirocket_")):
        stem = make_assets.equivalence_stem(key)
        assert values[f"numEquivMde{stem}"] != "--"
        assert values[f"numEquivBootstrapVerdict{stem}DTwo"] in (
            "equivalent", "not equivalent", "inconclusive")
        assert values[f"numEquivSignedRankVerdict{stem}DThree"] in (
            "equivalent", "not equivalent", "inconclusive")


def test_equivalence_stem_handles_fm_minirocket_keys():
    stems = {key: make_assets.equivalence_stem(key) for key in (
        "fm_minirocket_mantisv2_per_class_5",
        "fm_minirocket_moment-base_fraction_1.0",
        "fm_minirocket_chronos-bolt-base_fraction_1.0")}
    assert stems == {
        "fm_minirocket_mantisv2_per_class_5": "FmVsMiniMantisFive",
        "fm_minirocket_moment-base_fraction_1.0": "FmVsMiniMomentbaseFull",
        "fm_minirocket_chronos-bolt-base_fraction_1.0": "FmVsMiniChronosboltFull",
    }
    assert all(stem.isalpha() for stem in stems.values())
