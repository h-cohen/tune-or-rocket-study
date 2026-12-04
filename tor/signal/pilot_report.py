"""Summarise exploratory Phase 1 pilot records without reading data splits."""
from __future__ import annotations

import argparse
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from tor.config import get_settings
from tor.runlog import read_all
from tor.signal.verdict import pooled_sd

FINE_TUNING_ARMS = ("head", "lora", "full", "scratch")
REFERENCE_ARMS = ("rocketpfn", "mr_hydra")
CPU_ARMS = ("mr_hydra", "minirocket_ridge")
CELL_KEY = ("model", "dataset", "budget", "arm", "seed")


def _key(config: dict) -> tuple:
    return tuple(config.get(field) for field in CELL_KEY)


def load_cells(runlog: Path) -> pd.DataFrame:
    """Load pilot records and keep one record per cell.

    For duplicate keys, the last ``ok`` record in file order wins, even when a
    later checkpoint retry failed. If no record is ok, the last record wins.
    """
    records = [record for record in read_all(Path(runlog)) if record.kind == "pilot"]
    grouped: dict[tuple, list] = defaultdict(list)
    for record in records:
        grouped[_key(record.config)].append(record)

    rows = []
    duplicates = 0
    selected_by_key = {}
    for key, group in grouped.items():
        duplicates += len(group) - 1
        ok_records = [record for record in group if record.status == "ok"]
        record = (ok_records or group)[-1]
        selected_by_key[key] = record
        config = record.config
        extra = record.extra or {}
        cost = record.cost or {}
        rows.append({
            "model": config.get("model"),
            "dataset": config.get("dataset"),
            "budget": config.get("budget"),
            "arm": config.get("arm"),
            "seed": config.get("seed"),
            "grad_ckpt": bool(config.get("grad_ckpt", False)),
            "status": record.status,
            "accuracy": extra.get("accuracy"),
            "initial_loss": extra.get("initial_loss"),
            "n_classes": extra.get("n_classes"),
            "wall_s": cost.get("wall_s"),
            "peak_gpu_mem_mib": cost.get("peak_gpu_mem_mib"),
            "cpu_cores": cost.get("cpu_cores"),
            "run_id": record.run_id,
            "extra": extra,
            "cost": cost,
            "record_count": len(group),
        })
    df = pd.DataFrame(rows)
    if df.empty:
        df = pd.DataFrame(columns=[
            *CELL_KEY, "grad_ckpt", "status", "accuracy", "initial_loss",
            "n_classes", "wall_s", "peak_gpu_mem_mib", "cpu_cores", "run_id",
            "extra", "cost", "record_count",
        ])
    df.attrs["records_read"] = len(records)
    df.attrs["duplicates"] = duplicates
    retry_records = [
        record for record in records if bool(record.config.get("grad_ckpt", False))
    ]
    retry_keys = {_key(record.config) for record in retry_records}
    df.attrs["grad_ckpt_retries"] = len(retry_records)
    df.attrs["grad_ckpt_retry_keys_ok"] = sum(
        1 for key in retry_keys
        if key in selected_by_key and selected_by_key[key].status == "ok"
    )
    return df


def _valid_accuracy(row) -> bool:
    try:
        value = float(row["accuracy"])
        return row["status"] == "ok" and math.isfinite(value)
    except (TypeError, ValueError):
        return False


def _per_dataset(df: pd.DataFrame) -> dict:
    groups: dict[tuple, list] = defaultdict(list)
    for _, row in df.iterrows():
        groups[(row["dataset"], row["budget"], row["model"], row["arm"])].append(row)

    result = {}
    for key, rows in groups.items():
        values = [float(row["accuracy"]) for row in rows if _valid_accuracy(row)]
        result[key] = {
            "mean": float(np.mean(values)) if values else None,
            "sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
            "n_seeds": len(values),
        }
    return result


def _comparisons(df: pd.DataFrame) -> dict:
    grouped: dict[tuple, list] = defaultdict(list)
    for _, row in df.iterrows():
        if _valid_accuracy(row):
            grouped[(row["dataset"], row["budget"], row["model"], row["arm"])].append(
                (int(row["seed"]), float(row["accuracy"]))
            )

    available = sorted({(model, arm, budget)
                        for _, budget, model, arm in grouped})
    result = {}
    for model, arm, budget in available:
        for reference in REFERENCE_ARMS:
            if arm == reference:
                continue
            deltas, spreads = [], []
            for dataset in sorted({d for d, b, m, a in grouped
                                   if b == budget and m == model and a == arm}):
                arm_values = [value for _, value in grouped[(dataset, budget, model, arm)]]
                ref_values = [value for _, value in grouped.get(
                    (dataset, budget, "none", reference), []
                )]
                if not arm_values or not ref_values:
                    continue
                deltas.append(float(np.mean(arm_values) - np.mean(ref_values)))
                if len(arm_values) >= 2 and len(ref_values) >= 2:
                    spreads.append(pooled_sd(arm_values, ref_values))
            result[(model, arm, budget, reference)] = {
                "n_datasets": len(deltas),
                "mean_delta": float(np.mean(deltas)) if deltas else None,
                "across_dataset_sd": (
                    float(np.std(deltas, ddof=1)) if len(deltas) > 1 else None
                ),
                "mean_seed_sd": float(np.mean(spreads)) if spreads else None,
                "n_seed_sd_datasets": len(spreads),
            }
    return result


def _costs(df: pd.DataFrame) -> dict:
    groups: dict[tuple, list] = defaultdict(list)
    for _, row in df.iterrows():
        groups[(row["model"], row["arm"])].append(row)

    full_by_run_id = {
        row["run_id"]: row
        for _, row in df.iterrows()
        if row["arm"] == "full" and row["run_id"] is not None
    }
    ft_by_full_run_id: dict[str, list] = defaultdict(list)
    for _, row in df.iterrows():
        if row["arm"] != "ft_tabpfn":
            continue
        parent_id = (row["extra"] or {}).get("from_full_run_id")
        if parent_id in full_by_run_id:
            ft_by_full_run_id[parent_id].append(row)

    result = {}
    for key, rows in groups.items():
        is_cpu = key[1] in CPU_ARMS
        known_walls = []
        wall_complete = True
        has_unlinked_ft = False
        for row in rows:
            wall = row["wall_s"]
            if row["arm"] == "ft_tabpfn":
                parent_id = (row["extra"] or {}).get("from_full_run_id")
                if parent_id not in full_by_run_id:
                    has_unlinked_ft = True
                    wall_complete = False
                    continue
            elif row["arm"] == "full":
                linked_ft = ft_by_full_run_id.get(row["run_id"], [])
                linked_walls = [ft["wall_s"] for ft in linked_ft]
                if any(value is None or pd.isna(value) for value in linked_walls):
                    wall_complete = False
                    continue
                wall = (
                    float(wall) - sum(float(value) for value in linked_walls)
                    if wall is not None and not pd.isna(wall) else None
                )
            if wall is None or pd.isna(wall):
                wall_complete = False
                continue
            known_walls.append(float(wall))
        wall_total = sum(known_walls) if wall_complete else None
        wall_missing = "missing: unlinked" if has_unlinked_ft else "missing: unmeasured"

        if is_cpu:
            core_hours = []
            complete = True
            for row in rows:
                cost = row["cost"] or {}
                wall, cores = cost.get("wall_s"), cost.get("cpu_cores")
                if wall is None or cores is None or pd.isna(wall) or pd.isna(cores):
                    complete = False
                    continue
                core_hours.append(float(wall) * float(cores) / 3600)
            cpu_hours = sum(core_hours) if complete else None
            gpu_hours = 0.0
        else:
            gpu_hours = wall_total / 3600 if wall_total is not None else None
            cpu_hours = 0.0

        peaks = [row["peak_gpu_mem_mib"] for row in rows]
        peak_complete = all(value is not None and not pd.isna(value) for value in peaks)
        peak = max((float(value) for value in peaks), default=None) if peak_complete else None
        total = (
            (gpu_hours or 0.0) + (cpu_hours or 0.0)
            if gpu_hours is not None and cpu_hours is not None else None
        )
        result[key] = {
            "gpu_hours": gpu_hours if gpu_hours is not None else wall_missing,
            "cpu_core_hours": cpu_hours if cpu_hours is not None else "missing: unmeasured",
            "max_peak_gpu_mem_mib": (
                peak if peak is not None else "missing: unmeasured"
            ),
            "total_hours": total if total is not None else wall_missing,
        }
    return result


def _initial_loss_sanity(df: pd.DataFrame) -> dict:
    groups: dict[tuple, list] = defaultdict(list)
    for _, row in df.iterrows():
        if row["status"] == "ok" and row["arm"] in FINE_TUNING_ARMS:
            groups[(row["model"], row["arm"])].append(row)

    result = {}
    for key, rows in groups.items():
        failing = []
        within = 0
        for row in rows:
            loss = row["initial_loss"]
            classes = row["n_classes"]
            valid = True
            try:
                loss, classes = float(loss), int(classes)
                expected = math.log(classes)
                valid = (math.isfinite(loss) and classes > 1 and expected > 0
                         and expected / 1.5 <= loss <= expected * 1.5)
            except (TypeError, ValueError, OverflowError):
                valid = False
            if valid:
                within += 1
            else:
                failing.append(tuple(row[field] for field in CELL_KEY))
        total = len(rows)
        result[key] = {
            "ok_cells": total,
            "within_count": within,
            "within_fraction": within / total if total else None,
            "failing_cells": sorted(failing, key=lambda cell: tuple(map(str, cell))),
        }
    return result


def summarise(df: pd.DataFrame) -> dict:
    """Compute report tables from the de-duplicated pilot cell frame."""
    statuses = Counter(str(status) for status in df.get("status", []))
    ok_cells = sum(1 for _, row in df.iterrows() if _valid_accuracy(row))
    missing_accuracy = sum(
        1 for _, row in df.iterrows()
        if row["status"] == "ok" and not _valid_accuracy(row)
    )
    datasets = sorted({str(value) for value in df.get("dataset", []) if value is not None})
    return {
        "counts": {
            "records_read": int(df.attrs.get("records_read", len(df))),
            "ok_cells": ok_cells,
            "failed_cells_by_status": dict(sorted(
                (status, count) for status, count in statuses.items() if status != "ok"
            )),
            "ok_without_accuracy": missing_accuracy,
            "grad_ckpt_retries": int(df.attrs.get("grad_ckpt_retries", 0)),
            "grad_ckpt_retry_keys_ok": int(
                df.attrs.get("grad_ckpt_retry_keys_ok", 0)
            ),
            "datasets": len(datasets),
            "dataset_names": datasets,
            "duplicates_removed": int(df.attrs.get("duplicates", 0)),
        },
        "per_dataset": _per_dataset(df),
        "comparisons": _comparisons(df),
        "costs": _costs(df),
        "initial_loss_sanity": _initial_loss_sanity(df),
        "cells": df,
    }


def _fmt(value, places=4, missing="missing: unmeasured") -> str:
    if value is None:
        return missing
    if isinstance(value, str):
        return value
    return f"{value:.{places}f}"


def _cell_key_text(key: tuple) -> str:
    return "/".join(str(part) for part in key)


def render(summary: dict) -> str:
    """Render the summary markdown from a ``summarise`` result."""
    counts = summary["counts"]
    lines = [
        "# Phase 1 pilot summary",
        "",
        "Exploratory pilot data. Accuracy on a held-out 30% of the TRAIN split only. "
        "No margin or hypothesis is chosen here.",
        "",
        "## Counts",
        "",
        f"- Pilot records read: {counts['records_read']}",
        f"- Ok cells with accuracy: {counts['ok_cells']}",
        f"- Ok cells without accuracy: {counts['ok_without_accuracy']}",
        f"- Duplicate records removed: {counts['duplicates_removed']}",
        f"- Grad-checkpoint retries: {counts['grad_ckpt_retries']}; "
        f"keys ending ok: {counts['grad_ckpt_retry_keys_ok']}",
        f"- Datasets: {counts['datasets']}" +
        (f" ({', '.join(counts['dataset_names'])})" if counts["dataset_names"] else ""),
    ]
    if counts["failed_cells_by_status"]:
        lines.append("- Failed/missing cells by status:")
        lines.extend(f"  - {status}: {count}"
                     for status, count in sorted(counts["failed_cells_by_status"].items()))
    else:
        lines.append("- Failed/missing cells by status: none recorded")

    lines += [
        "",
        "## Per dataset × budget × model × arm",
        "",
        "| dataset | budget | model | arm | mean | SD (ddof=1) | n_seeds |",
        "|---|---|---|---|---:|---:|---:|",
    ]
    for (dataset, budget, model, arm), stats in sorted(summary["per_dataset"].items()):
        sd = _fmt(stats["sd"], missing="missing: <2 seeds>")
        lines.append(
            f"| {dataset} | {budget} | {model} | {arm} | "
            f"{_fmt(stats['mean'])} | {sd} | {stats['n_seeds']} |"
        )

    lines += [
        "",
        "## Comparisons to model-free references",
        "",
        "Seed spread is pooled SD, `sqrt((var_arm + var_reference) / 2)`, ddof=1; "
        "mean seed SD averages eligible dataset-level pooled SDs.",
        "",
        "| model | arm | budget | reference | mean Δ | across-dataset SD (ddof=1) | "
        "mean seed SD | n datasets |",
        "|---|---|---|---|---:|---:|---:|---:|",
    ]
    for (model, arm, budget, reference), stats in sorted(summary["comparisons"].items()):
        lines.append(
            f"| {model} | {arm} | {budget} | {reference} | "
            f"{_fmt(stats['mean_delta'])} | "
            f"{_fmt(stats['across_dataset_sd'], missing='missing: <2 datasets')} | "
            f"{_fmt(stats['mean_seed_sd'], missing='missing: <2 seeds')} | "
            f"{stats['n_datasets']} |"
        )

    lines += [
        "",
        "## Cost per model × arm",
        "",
        "| model | arm | GPU-hours | CPU core-hours | max peak GPU memory (MiB) | total hours |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for (model, arm), cost in sorted(summary["costs"].items()):
        lines.append(
            f"| {model} | {arm} | {_fmt(cost['gpu_hours'])} | "
            f"{_fmt(cost['cpu_core_hours'])} | {_fmt(cost['max_peak_gpu_mem_mib'])} | "
            f"{_fmt(cost['total_hours'])} |"
        )

    lines += [
        "",
        "## Initial-loss sanity (descriptive; no threshold verdict)",
        "",
        "Fraction of ok fine-tuning cells whose `extra.initial_loss` is within a factor "
        "1.5 of `ln(n_classes)`. Missing or invalid values are not counted as within.",
        "",
        "| model | mode | within fraction | ok fine-tuning cells | failing cells by key |",
        "|---|---|---:|---:|---|",
    ]
    for (model, mode), stats in sorted(summary["initial_loss_sanity"].items()):
        fraction = (
            f"{stats['within_count']}/{stats['ok_cells']} "
            f"({_fmt(stats['within_fraction'] * 100, 1)}%)"
            if stats["ok_cells"] else "missing: no ok fine-tuning cells"
        )
        failed = ", ".join(_cell_key_text(key) for key in stats["failing_cells"]) or "none"
        lines.append(
            f"| {model} | {mode} | {fraction} | {stats['ok_cells']} | {failed} |"
        )
    if not summary["initial_loss_sanity"]:
        lines.append("| missing: no ok fine-tuning cells | — | missing: no ok fine-tuning cells | 0 | none |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runlog", type=Path, default=get_settings().runlog_path)
    parser.add_argument("--out-dir", type=Path, default=Path("reports/pilot"))
    args = parser.parse_args(argv)

    cells = load_cells(args.runlog)
    summary = summarise(cells)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "summary.md").write_text(render(summary), encoding="utf-8")
    cells.to_csv(args.out_dir / "cells.csv", index=False)
    print(f"wrote {args.out_dir / 'summary.md'} and {args.out_dir / 'cells.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
