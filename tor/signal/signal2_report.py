"""Mechanical summary and fixed gate verdicts for phase1-signal2 (E1-E3, E1b, E1c).

Reads the run log only. Renders `reports/signal2/summary.md` with per-arm delta tables,
W/T/L counts at +-0.01, cost per arm, and the three gates of
`experiments/specs/phase1-signal2.md` computed mechanically. No interpretation.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from tor.config import get_settings
from tor.runlog import read_all
from tor.signal.signal2 import E1B, E1C, MODELS_E2, STATUS_PATH

# Fixed thresholds of experiments/specs/phase1-signal2.md "Gates (fixed now)".
WTL_MARGIN = 0.01
REFERENCES = ("rocketpfn", "mr_hydra")
E1_MODEL = "mantisv2"
E1_BUDGET = "fraction_1.0"
E1_MEAN_MIN = -0.011
E1_WINS_MIN = 8
E2_MEAN_MIN = -0.005
E3_GAP_SPREAD_MIN = 0.05
E3_MRHYDRA_TOL = 0.02
N_PILOT_DATASETS = 20
# The oracle is descriptive only (optimistic upper bound); it never feeds a gate.
ORACLE_EXPERIMENTS = ("E1", "E2", E1B, E1C)
ORACLE_BUDGETS = ("fraction_1.0", "per_class_5")
# At fraction_1.0 the E1/E2 grid cells train on the inner 80% split, so they are not an upper
# bound on full-data tuning; only experiments whose fraction_1.0 grid trains on 100% of the pool
# feed that oracle (E1c; E1b for chronos-bolt-base). per_class_5 has no inner split.
FULL_DATA_GRID_EXPERIMENTS = (E1B, E1C)


# ---------------------------------------------------------------- loading

def _config_key(config: dict) -> str:
    return json.dumps(config, sort_keys=True, separators=(",", ":"), default=str)


def _frame(records: list) -> pd.DataFrame:
    grouped: dict[str, list] = defaultdict(list)
    for rec in records:
        grouped[_config_key(rec.config)].append(rec)
    rows = []
    for group in grouped.values():
        ok = [rec for rec in group if rec.status == "ok"]
        rec = (ok or group)[-1]
        config, extra, cost = rec.config or {}, rec.extra or {}, rec.cost or {}
        rows.append({
            "experiment": config.get("experiment"),
            "model": config.get("model"),
            "dataset": config.get("dataset"),
            "budget": config.get("budget"),
            "arm": config.get("arm"),
            "seed": config.get("seed"),
            "grad_ckpt": bool(config.get("grad_ckpt", False)),
            "status": rec.status,
            "accuracy": extra.get("accuracy"),
            "wall_s": cost.get("wall_s"),
            "peak_gpu_mem_mib": cost.get("peak_gpu_mem_mib"),
            "cpu_cores": cost.get("cpu_cores"),
            "run_id": rec.run_id,
            "config": config,
            "extra": extra,
            "cost": cost,
        })
    columns = ["experiment", "model", "dataset", "budget", "arm", "seed", "grad_ckpt",
               "status", "accuracy", "wall_s", "peak_gpu_mem_mib", "cpu_cores", "run_id",
               "config", "extra", "cost"]
    return pd.DataFrame(rows, columns=columns)


def load_cells(runlog: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(signal2 cells, pilot cells); duplicate configs collapse to the last ok record."""
    records = read_all(Path(runlog))
    return (_frame([rec for rec in records if rec.kind == "signal2"]),
            _frame([rec for rec in records if rec.kind == "pilot"]))


def _rows(df: pd.DataFrame) -> list[dict]:
    return df.to_dict("records")


def _valid(row: dict) -> bool:
    try:
        value = float(row["accuracy"])
    except (TypeError, ValueError):
        return False
    return row["status"] == "ok" and math.isfinite(value)


def _latest_valid(rows: list[dict]) -> dict[tuple, float]:
    """(dataset, budget, arm, seed) -> accuracy; non-checkpoint retries preferred."""
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        if _valid(row):
            grouped[(row["dataset"], row["budget"], row["arm"], row["seed"])].append(row)
    out = {}
    for key, group in grouped.items():
        plain = [row for row in group if not row["grad_ckpt"]]
        out[key] = float((plain or group)[-1]["accuracy"])
    return out


def _reference_table(pilot: pd.DataFrame) -> dict[tuple, float]:
    return _latest_valid([row for row in _rows(pilot)
                          if row["model"] == "none" and row["arm"] in REFERENCES])


def _probe_table(s2: pd.DataFrame, pilot: pd.DataFrame) -> dict[tuple, float]:
    """(model, dataset, budget, seed) -> probe accuracy from pilot or signal2 probe records."""
    rows = [row for row in _rows(s2) + _rows(pilot) if row["arm"] == "probe"]
    return _probe_index(rows)


def _probe_index(rows: list[dict]) -> dict[tuple, float]:
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        if _valid(row):
            grouped[(row["model"], row["dataset"], row["budget"], row["seed"])].append(row)
    out = {}
    for key, group in grouped.items():
        plain = [row for row in group if not row["grad_ckpt"]]
        out[key] = float((plain or group)[-1]["accuracy"])
    return out


def _best_free(refs: dict[tuple, float], dataset: str, budget: str, seed: int):
    values = [refs.get((dataset, budget, arm, seed)) for arm in REFERENCES]
    if any(value is None for value in values):
        return None
    return max(values)


# ---------------------------------------------------------------- tables

def _comparisons(s2: pd.DataFrame, refs: dict[tuple, float]) -> dict:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in _rows(s2):
        if _valid(row):
            groups[(row["experiment"], row["model"], row["arm"], row["budget"])].append(row)
    result = {}
    for (experiment, model, arm, budget), rows in groups.items():
        for reference in REFERENCES:
            per_dataset: dict[str, list[float]] = defaultdict(list)
            for row in rows:
                ref = refs.get((row["dataset"], budget, reference, row["seed"]))
                if ref is None:
                    continue
                per_dataset[row["dataset"]].append(float(row["accuracy"]) - ref)
            deltas = {dataset: float(np.mean(values))
                      for dataset, values in per_dataset.items()}
            if not deltas:
                continue
            wins = sum(1 for value in deltas.values() if value > WTL_MARGIN)
            ties = sum(1 for value in deltas.values() if abs(value) <= WTL_MARGIN)
            result[(experiment, model, arm, budget, reference)] = {
                "n_datasets": len(deltas),
                "mean_delta": float(np.mean(list(deltas.values()))),
                "across_dataset_sd": (float(np.std(list(deltas.values()), ddof=1))
                                      if len(deltas) > 1 else None),
                "wins": wins,
                "ties": ties,
                "losses": len(deltas) - wins - ties,
            }
    return result


def _costs(s2: pd.DataFrame) -> dict:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in _rows(s2):
        groups[(row["experiment"], row["model"], row["arm"])].append(row)
    result = {}
    for key, rows in groups.items():
        walls = [row["wall_s"] for row in rows]
        complete = all(value is not None and not pd.isna(value) for value in walls)
        gpu_hours = sum(float(value) for value in walls) / 3600 if complete else None
        peaks = [row["peak_gpu_mem_mib"] for row in rows]
        peak_complete = all(value is not None and not pd.isna(value) for value in peaks)
        result[key] = {
            "gpu_hours": gpu_hours if gpu_hours is not None else "missing: unmeasured",
            "max_peak_gpu_mem_mib": (max(float(v) for v in peaks)
                                     if peak_complete and peaks else "missing: unmeasured"),
            "n_cells": len(rows),
        }
    return result


def _oracle(s2: pd.DataFrame, refs: dict[tuple, float]) -> dict:
    """Optimistic best of the 6 grid configs on the held-out 30% (never used for a gate).

    Covers E1, E2, E1b and E1c at both budgets. At fraction_1.0 only cells trained on 100% of
    the training pool count (E1c, and E1b for chronos-bolt-base); the E1/E2 cells trained on the
    inner 80% are excluded, so the bound is not undercut by the smaller fitting set.
    """
    best: dict[tuple, dict] = {}
    for row in _rows(s2):
        if row["experiment"] not in ORACLE_EXPERIMENTS or row["arm"] != "grid":
            continue
        if row["budget"] not in ORACLE_BUDGETS or not _valid(row):
            continue
        if (row["budget"] == "fraction_1.0"
                and row["experiment"] not in FULL_DATA_GRID_EXPERIMENTS):
            continue
        config = row["config"]
        try:
            lr = float(config["lr"])
            multiplier = int(config["epoch_multiplier"])
        except (KeyError, TypeError, ValueError):
            continue
        key = (row["model"], row["dataset"], row["budget"])
        candidate = {"accuracy": float(row["accuracy"]), "lr": lr,
                     "epoch_multiplier": multiplier, "epochs": row["extra"].get("epochs")}
        if key not in best or candidate["accuracy"] > best[key]["accuracy"]:
            best[key] = candidate
    result = {}
    for (model, dataset, budget), candidate in best.items():
        bf = _best_free(refs, dataset, budget, 0)
        result[(model, dataset, budget)] = {
            **candidate,
            "best_free": bf,
            "delta": None if bf is None else candidate["accuracy"] - bf,
        }
    return result


# ---------------------------------------------------------------- gates

def _missing(reason: str) -> dict:
    return {"verdict": f"missing: {reason}", "details": {}}


def gate_e1(s2: pd.DataFrame, refs: dict[tuple, float]) -> dict:
    """mantisv2 tuned vs best-free at fraction_1.0 (seed-0 pilot references)."""
    rows = [row for row in _rows(s2)
            if row["experiment"] == "E1" and row["model"] == E1_MODEL
            and row["arm"] == "tuned" and row["budget"] == E1_BUDGET]
    datasets = sorted({row["dataset"] for row in rows})
    if not datasets:
        return _missing("no mantisv2 tuned records at fraction_1.0")
    if len(datasets) != N_PILOT_DATASETS:
        return _missing(f"{len(datasets)} of {N_PILOT_DATASETS} datasets have a mantisv2 tuned cell")
    values: dict[str, dict] = {}
    absent = []
    by_dataset: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if _valid(row):
            by_dataset[row["dataset"]].append(float(row["accuracy"]))
    for dataset in datasets:
        best_free = _best_free(refs, dataset, E1_BUDGET, 0)
        if dataset not in by_dataset or best_free is None:
            absent.append(dataset)
            continue
        tuned = float(np.mean(by_dataset[dataset]))
        values[dataset] = {"tuned": tuned, "best_free": best_free, "delta": tuned - best_free}
    if absent:
        return _missing(f"no ok tuned or best-free value for {len(absent)} datasets "
                        f"({', '.join(absent[:5])}{', ...' if len(absent) > 5 else ''})")
    deltas = [entry["delta"] for entry in values.values()]
    mean_delta = float(np.mean(deltas))
    wins = sum(1 for value in deltas if value > WTL_MARGIN)
    passed = mean_delta >= E1_MEAN_MIN and wins >= E1_WINS_MIN
    return {
        "verdict": "PASS" if passed else "FAIL",
        "details": {"model": E1_MODEL, "budget": E1_BUDGET, "per_dataset": values,
                    "mean_delta": mean_delta, "wins": wins,
                    "mean_threshold": E1_MEAN_MIN, "wins_required": E1_WINS_MIN},
    }


def gate_e2(s2: pd.DataFrame, refs: dict[tuple, float]) -> dict:
    """Any E2 model's tuned or pilot-recipe full arm within -0.005 of rocketpfn, either budget."""
    table = []
    for row in _rows(s2):
        if row["experiment"] != "E2" or row["arm"] not in ("tuned", "full") or not _valid(row):
            continue
        table.append(row)
    models = sorted({row["model"] for row in table})
    if not table:
        return _missing("no ok E2 tuned/full records")
    deltas: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in table:
        ref = refs.get((row["dataset"], row["budget"], "rocketpfn", row["seed"]))
        if ref is None:
            continue
        deltas[(row["model"], row["arm"], row["budget"])][row["dataset"]].append(
            float(row["accuracy"]) - ref)
    rows = []
    for (model, arm, budget), per_dataset in sorted(deltas.items()):
        values = {dataset: float(np.mean(v)) for dataset, v in per_dataset.items()}
        if not values:
            continue
        rows.append({"model": model, "arm": arm, "budget": budget, "n_datasets": len(values),
                     "mean_delta": float(np.mean(list(values.values())))})
    if not rows:
        return _missing(f"no E2 record pairs with a rocketpfn reference (models with records: "
                        f"{', '.join(models)})")
    best = max(row["mean_delta"] for row in rows)
    return {
        "verdict": "PASS" if best >= E2_MEAN_MIN else "FAIL",
        "details": {"rows": rows, "best_mean_delta": best, "threshold": E2_MEAN_MIN,
                    "models_with_records": models},
    }


def gate_e3(s2: pd.DataFrame, pilot: pd.DataFrame, refs: dict[tuple, float]) -> dict:
    """Probe gap spread across models, or random-init probe close to mr_hydra on mean."""
    probes = _probe_table(s2, pilot)
    random_rows = [row for row in _rows(s2)
                   if row["experiment"] == "E3" and row["arm"] == "probe_random" and _valid(row)]
    models = sorted({row["model"] for row in random_rows})
    if len(models) < 2:
        return _missing(f"{len(models)} model(s) have probe_random records; the gap comparison "
                        f"needs at least 2")

    gaps: dict[str, dict] = {}
    for model in models:
        per_cell = [(row["dataset"], row["budget"], row["seed"], float(row["accuracy"]))
                    for row in random_rows if row["model"] == model]
        deltas = []
        pretrained = []
        for dataset, budget, seed, acc in per_cell:
            probe = probes.get((model, dataset, budget, seed))
            if probe is not None:
                deltas.append(probe - acc)
                pretrained.append(probe)
        if not deltas:
            continue
        gaps[model] = {"probe_mean": float(np.mean(pretrained)),
                       "probe_random_mean": float(np.mean([a for *_, a in per_cell])),
                       "gap": float(np.mean(deltas)), "n_pairs": len(deltas)}
    if len(gaps) < 2:
        return _missing("fewer than 2 models have both probe and probe_random records")

    spread = max(g["gap"] for g in gaps.values()) - min(g["gap"] for g in gaps.values())

    mrdiff = []
    for row in random_rows:
        ref = refs.get((row["dataset"], row["budget"], "mr_hydra", row["seed"]))
        if ref is not None:
            mrdiff.append(float(row["accuracy"]) - ref)
    mr_mean = float(np.mean(mrdiff)) if mrdiff else None

    spread_pass = spread >= E3_GAP_SPREAD_MIN
    mrdiff_pass = mr_mean is not None and abs(mr_mean) <= E3_MRHYDRA_TOL
    return {
        "verdict": "PASS" if (spread_pass or mrdiff_pass) else "FAIL",
        "details": {"models": gaps, "gap_spread": spread,
                    "gap_spread_threshold": E3_GAP_SPREAD_MIN,
                    "probe_random_minus_mr_hydra_mean": mr_mean,
                    "mr_hydra_tolerance": E3_MRHYDRA_TOL,
                    "mr_hydra_n_pairs": len(mrdiff)},
    }


# ---------------------------------------------------------------- assemble / render

def summarise(s2: pd.DataFrame, pilot: pd.DataFrame, model_status: dict | None = None) -> dict:
    refs = _reference_table(pilot)
    statuses = Counter(str(value) for value in s2.get("status", []))
    ok_cells = sum(1 for row in _rows(s2) if _valid(row))
    datasets = sorted({str(v) for v in s2.get("dataset", []) if v is not None})
    counts = {
        "records": len(s2),
        "ok_cells": ok_cells,
        "ok_without_accuracy": sum(1 for row in _rows(s2)
                                   if row["status"] == "ok" and not _valid(row)),
        "failed_by_status": dict(sorted((k, v) for k, v in statuses.items() if k != "ok")),
        "oom_accum_cells": sum(1 for row in _rows(s2)
                               if (row["extra"] or {}).get("oom_accum")),
        "datasets": len(datasets),
        "dataset_names": datasets,
        "by_experiment": dict(sorted(Counter(
            str(row["experiment"]) for row in _rows(s2)).items())),
    }
    return {
        "counts": counts,
        "comparisons": _comparisons(s2, refs),
        "costs": _costs(s2),
        "oracle": _oracle(s2, refs),
        "gates": {"E1": gate_e1(s2, refs), "E2": gate_e2(s2, refs),
                  "E3": gate_e3(s2, pilot, refs)},
        "models": (model_status or {}),
        "cells": s2,
    }


def _fmt(value, places=4, missing="missing: unmeasured") -> str:
    if value is None:
        return missing
    if isinstance(value, str):
        return value
    return f"{value:.{places}f}"


def _gate_lines(gate: dict) -> list[str]:
    if gate["verdict"].startswith("missing:"):
        return [gate["verdict"]]
    details = gate["details"]
    if "mean_delta" in details:  # E1
        return [f"{gate['verdict']} (mean Δ {_fmt(details['mean_delta'])} "
                f"vs threshold {details['mean_threshold']:+.3f}; "
                f"{details['wins']} wins > +0.01, need {details['wins_required']})"]
    if "best_mean_delta" in details:  # E2
        return [f"{gate['verdict']} (best mean Δ {_fmt(details['best_mean_delta'])} "
                f"vs threshold {details['threshold']:+.3f})"]
    return [f"{gate['verdict']} (gap spread {_fmt(details['gap_spread'])} vs "
            f"{details['gap_spread_threshold']:+.3f}; random-init probe minus mr_hydra mean "
            f"{_fmt(details['probe_random_minus_mr_hydra_mean'])}, "
            f"tolerance ±{details['mr_hydra_tolerance']:.3f})"]


def render(summary: dict) -> str:
    counts = summary["counts"]
    lines = [
        "# Phase 1 signal2 summary (E1-E3, E1b, E1c)",
        "",
        "Exploratory data. Accuracy on the held-out 30% of the TRAIN split only; the official test "
        "split is never read. Gate verdicts are computed mechanically from the fixed thresholds of "
        "the spec. No interpretation.",
        "",
        "## Counts",
        "",
        f"- signal2 cells (deduplicated): {counts['records']}",
        f"- Ok cells with accuracy: {counts['ok_cells']}",
        f"- Ok cells without accuracy: {counts['ok_without_accuracy']}",
        f"- Datasets: {counts['datasets']}" +
        (f" ({', '.join(counts['dataset_names'])})" if counts["dataset_names"] else ""),
        f"- Cells by experiment: {counts['by_experiment'] or 'none'}",
    ]
    if counts["failed_by_status"]:
        lines.append("- Failed/missing cells by status:")
        lines.extend(f"  - {status}: {count}"
                     for status, count in counts["failed_by_status"].items())
    else:
        lines.append("- Failed/missing cells by status: none recorded")
    if counts["oom_accum_cells"]:
        lines.append(
            f"- OOM-accumulation recovered cells: {counts['oom_accum_cells']} "
            "(extra.oom_accum; stage-split micro-batching: per-row stages per chunk, "
            "batch-coupled stages and the head full-batch; chunked stages redraw dropout masks)")

    lines += ["", "## E2 model status", "",
              "| model | status |", "|---|---|"]
    if summary["models"]:
        for model in MODELS_E2:
            info = summary["models"].get(model)
            has_records = any(row["model"] == model for row in _rows(summary["cells"]))
            if info is None:
                status = ("missing: model status not recorded"
                          if not has_records else "loaded (status file absent)")
            elif not info.get("available"):
                status = f"missing: {info.get('reason') or 'not available'}"
            else:
                status = "loaded" + ("" if has_records else " (no records yet)")
            lines.append(f"| {model} | {status} |")
    else:
        for model in MODELS_E2:
            has_records = any(row["model"] == model for row in _rows(summary["cells"]))
            status = "loaded (no model-status file)" if has_records else "missing: no status recorded"
            lines.append(f"| {model} | {status} |")

    lines += [
        "", "## Per-arm mean Δ vs model-free references", "",
        "Δ is per dataset over seed-matched pilot records, then averaged over datasets. "
        "W/T/L counts per dataset at ±0.01.", "",
        "| exp | model | arm | budget | reference | mean Δ | across-dataset SD | W | T | L | "
        "n datasets |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    if summary["comparisons"]:
        for key, stats in sorted(summary["comparisons"].items()):
            experiment, model, arm, budget, reference = key
            lines.append(
                f"| {experiment} | {model} | {arm} | {budget} | {reference} | "
                f"{_fmt(stats['mean_delta'])} | "
                f"{_fmt(stats['across_dataset_sd'], missing='missing: <2 datasets')} | "
                f"{stats['wins']} | {stats['ties']} | {stats['losses']} | "
                f"{stats['n_datasets']} |")
    else:
        lines.append("| missing: no ok signal2 cells paired with a pilot reference | — | — | — | — | "
                     "— | — | 0 | 0 | 0 | 0 |")

    lines += ["", "## E1 gate detail (mantisv2, tuned, fraction_1.0, seed-0 references)", "",
              "| dataset | tuned | best-free | Δ |", "|---|---:|---:|---:|"]
    e1 = summary["gates"]["E1"]["details"]
    if e1:
        for dataset, stats in sorted(e1["per_dataset"].items()):
            lines.append(f"| {dataset} | {_fmt(stats['tuned'])} | {_fmt(stats['best_free'])} | "
                         f"{stats['delta']:+.4f} |")
    else:
        lines.append("| missing: see verdict | — | — | — |")

    lines += ["", "## E2 gate detail", "",
              "| model | arm | budget | mean Δ vs rocketpfn | n datasets |",
              "|---|---|---|---:|---:|"]
    e2 = summary["gates"]["E2"]["details"]
    if e2:
        for row in e2["rows"]:
            lines.append(f"| {row['model']} | {row['arm']} | {row['budget']} | "
                         f"{_fmt(row['mean_delta'])} | {row['n_datasets']} |")
    else:
        lines.append("| missing: see verdict | — | — | — | 0 |")

    lines += ["", "## E3 gate detail", "",
              "Gap pairs each probe_random record with the probe record of the same model, dataset, "
              "budget and seed (pilot probe for the E1/E3 base models, E2 probe for E2 models).", "",
              "| model | mean pretrained probe | mean probe_random | gap (pretrained - random) | "
              "n pairs |",
              "|---|---:|---:|---:|---:|"]
    e3 = summary["gates"]["E3"]["details"]
    if e3:
        for model, stats in sorted(e3["models"].items()):
            lines.append(f"| {model} | {_fmt(stats['probe_mean'])} | "
                         f"{_fmt(stats['probe_random_mean'])} | {_fmt(stats['gap'])} | "
                         f"{stats['n_pairs']} |")
    else:
        lines.append("| missing: see verdict | — | — | — | 0 |")

    lines += ["", "## Oracle over the 6 configs (optimistic; never used for a gate)", "",
              "Covers E1, E2, E1b and E1c at both budgets. At fraction_1.0 only full-data grid "
              "cells count (E1c, plus E1b for chronos-bolt-base); the E1/E2 cells trained on the "
              "inner 80% are excluded. At per_class_5 no inner split is used.",
              "",
              "| model | dataset | budget | best lr | epoch multiple | best accuracy | best-free | "
              "Δ |",
              "|---|---|---|---:|---:|---:|---:|---:|"]
    if summary["oracle"]:
        for (model, dataset, budget), stats in sorted(summary["oracle"].items()):
            lines.append(
                f"| {model} | {dataset} | {budget} | {stats['lr']:g} | "
                f"{stats['epoch_multiplier']} | "
                f"{_fmt(stats['accuracy'])} | {_fmt(stats['best_free'], missing='missing: no reference')} | "
                f"{_fmt(stats['delta'], missing='missing: no reference')} |")
    else:
        lines.append("| missing: no ok grid cells | — | — | — | — | — | — | — |")

    lines += ["", "## Cost per arm", "",
              "| exp | model | arm | GPU-hours | max peak GPU memory (MiB) | cells |",
              "|---|---|---|---:|---:|---:|"]
    for (experiment, model, arm), cost in sorted(summary["costs"].items()):
        lines.append(f"| {experiment} | {model} | {arm} | {_fmt(cost['gpu_hours'])} | "
                     f"{_fmt(cost['max_peak_gpu_mem_mib'])} | {cost['n_cells']} |")

    lines += ["", "## Gate verdicts (fixed thresholds, mechanical)", ""]
    for name in ("E1", "E2", "E3"):
        lines.append(f"- **{name}:** " + "; ".join(_gate_lines(summary["gates"][name])))
    return "\n".join(lines) + "\n"


def load_model_status(path: Path) -> dict:
    path = Path(path)
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("models", {})
    except (OSError, ValueError):
        return {}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runlog", type=Path, default=get_settings().runlog_path)
    parser.add_argument("--status", type=Path, default=STATUS_PATH)
    parser.add_argument("--out-dir", type=Path, default=Path("reports/signal2"))
    args = parser.parse_args(argv)

    s2, pilot = load_cells(args.runlog)
    summary = summarise(s2, pilot, load_model_status(args.status))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "summary.md").write_text(render(summary), encoding="utf-8")
    print(f"wrote {args.out_dir / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
