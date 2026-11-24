import json
import math
from dataclasses import asdict

from tor.runlog import RunRecord, config_hash
from tor.signal.pilot_report import load_cells, render, summarise


BUDGET = "per_class_5"


def rec(dataset, model, arm, seed, accuracy, *, status="ok", grad_ckpt=False,
        cost=None, extra=None, run_id=None):
    config = {
        "model": model,
        "dataset": dataset,
        "budget": BUDGET,
        "arm": arm,
        "seed": seed,
        "grad_ckpt": grad_ckpt,
        "heldout_frac": 0.3,
    }
    payload = {"accuracy": accuracy}
    payload.update(extra or {})
    return RunRecord(
        run_id or f"{dataset}-{model}-{arm}-{seed}-{grad_ckpt}-{status}",
        "pilot",
        config,
        config_hash(config),
        status,
        cost=cost or {},
        extra=payload,
    )


def write_log(path, records):
    path.write_text("".join(json.dumps(asdict(r)) + "\n" for r in records), encoding="utf-8")
    return path


def test_dedup_oom_then_ok_checkpoint_counts_one_retry(tmp_path):
    log = write_log(tmp_path / "synthetic.jsonl", [
        rec("d1", "mantisv2", "full", 0, None, status="oom", run_id="oom"),
        rec("d1", "mantisv2", "full", 0, 0.75, grad_ckpt=True, run_id="retry"),
    ])

    df = load_cells(log)
    summary = summarise(df)

    assert len(df) == 1
    assert df.iloc[0]["status"] == "ok"
    assert bool(df.iloc[0]["grad_ckpt"]) is True
    assert summary["counts"]["records_read"] == 2
    assert summary["counts"]["ok_cells"] == 1
    assert summary["counts"]["grad_ckpt_retries"] == 1


def test_grad_ckpt_retry_count_uses_all_records_and_arms(tmp_path):
    records = [
        rec("d1", "mantisv2", "full", 0, None,
            status="oom", grad_ckpt=True, run_id="checkpoint-retry"),
        rec("d1", "mantisv2", "full", 0, 0.75, run_id="later-success"),
        rec("d2", "none", "rocketpfn", 1, None,
            status="oom", grad_ckpt=True, run_id="free-arm-retry"),
        rec("d2", "none", "rocketpfn", 1, 0.6, run_id="free-arm-success"),
    ]

    summary = summarise(load_cells(write_log(tmp_path / "synthetic.jsonl", records)))

    assert summary["counts"]["grad_ckpt_retries"] == 2
    assert summary["counts"]["grad_ckpt_retry_keys_ok"] == 2


def test_full_and_linked_ft_tabpfn_costs_sum_to_distinct_wall_time(tmp_path):
    full = rec(
        "d1", "mantisv2", "full", 0, 0.8, run_id="full-run",
        cost={"wall_s": 100, "peak_gpu_mem_mib": 400},
    )
    ft = rec(
        "d1", "mantisv2", "ft_tabpfn", 0, 0.7, run_id="ft-run",
        cost={"wall_s": 20, "peak_gpu_mem_mib": 200},
        extra={"from_full_run_id": "full-run"},
    )

    costs = summarise(load_cells(write_log(tmp_path / "synthetic.jsonl", [full, ft])))["costs"]

    assert math.isclose(costs[("mantisv2", "full")]["total_hours"], 80 / 3600)
    assert math.isclose(costs[("mantisv2", "ft_tabpfn")]["total_hours"], 20 / 3600)
    assert math.isclose(
        sum(cost["total_hours"] for cost in costs.values()),
        100 / 3600,
    )


def test_unlinked_ft_tabpfn_cost_is_missing_without_adjusting_full(tmp_path):
    full = rec(
        "d1", "mantisv2", "full", 0, 0.8, run_id="full-run",
        cost={"wall_s": 100, "peak_gpu_mem_mib": 400},
    )
    ft = rec(
        "d1", "mantisv2", "ft_tabpfn", 0, 0.7, run_id="ft-run",
        cost={"wall_s": 20, "peak_gpu_mem_mib": 200},
    )

    costs = summarise(load_cells(write_log(tmp_path / "synthetic.jsonl", [full, ft])))["costs"]

    assert math.isclose(costs[("mantisv2", "full")]["total_hours"], 100 / 3600)
    assert costs[("mantisv2", "ft_tabpfn")]["gpu_hours"] == "missing: unlinked"
    assert costs[("mantisv2", "ft_tabpfn")]["total_hours"] == "missing: unlinked"


def test_hand_computed_delta_table_and_pooled_seed_sd(tmp_path):
    records = []
    values = {
        "d1": {"head": (0.8, 0.9), "rocketpfn": (0.5, 0.7)},
        "d2": {"head": (0.4, 0.6), "rocketpfn": (0.6, 0.8)},
    }
    for dataset, arms in values.items():
        for arm, scores in arms.items():
            model = "none" if arm == "rocketpfn" else "mantisv2"
            records.extend(rec(dataset, model, arm, seed, score)
                           for seed, score in enumerate(scores))

    summary = summarise(load_cells(write_log(tmp_path / "synthetic.jsonl", records)))
    comparison = summary["comparisons"][("mantisv2", "head", BUDGET, "rocketpfn")]

    assert comparison["n_datasets"] == 2
    assert math.isclose(comparison["mean_delta"], 0.025)
    assert math.isclose(comparison["across_dataset_sd"], math.sqrt(0.10125))
    expected_pooled = (
        math.sqrt((0.005 + 0.02) / 2) + math.sqrt((0.02 + 0.02) / 2)
    ) / 2
    assert math.isclose(comparison["mean_seed_sd"], expected_pooled)


def test_missing_cost_and_single_seed_sd_render_explicitly(tmp_path):
    records = [
        rec("d1", "mantisv2", "head", 0, 0.8,
            extra={"n_classes": 2, "initial_loss": math.log(2)}),
        rec("d1", "none", "rocketpfn", 0, 0.6),
    ]
    summary = summarise(load_cells(write_log(tmp_path / "synthetic.jsonl", records)))
    md = render(summary)

    row = summary["per_dataset"][("d1", BUDGET, "mantisv2", "head")]
    cost = summary["costs"][("mantisv2", "head")]
    assert row["n_seeds"] == 1 and row["sd"] is None
    assert cost["max_peak_gpu_mem_mib"] == "missing: unmeasured"
    assert "missing: <2 seeds>" in md
    assert "missing: unmeasured" in md


def test_initial_loss_sanity_fraction_and_failing_key(tmp_path):
    records = [
        rec("good", "mantisv2", "full", 0, 0.7,
            extra={"n_classes": 4, "initial_loss": math.log(4)}),
        rec("bad", "mantisv2", "full", 1, 0.6,
            extra={"n_classes": 4, "initial_loss": 0.1}),
        rec("probe", "mantisv2", "probe", 0, 0.5,
            extra={"n_classes": 4, "initial_loss": math.log(4)}),
    ]
    summary = summarise(load_cells(write_log(tmp_path / "synthetic.jsonl", records)))

    sanity = summary["initial_loss_sanity"][("mantisv2", "full")]
    assert sanity["ok_cells"] == 2
    assert sanity["within_fraction"] == 0.5
    assert sanity["failing_cells"] == [("mantisv2", "bad", BUDGET, "full", 1)]
