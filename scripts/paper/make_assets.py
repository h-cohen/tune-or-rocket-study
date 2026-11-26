#!/usr/bin/env python
"""Generate every number, table and figure of the workshop paper from run records.

Source of truth: `runs/runlog.jsonl`, records of kind "pilot" and "signal2" only.  Both kinds
measure accuracy on a held-out 30% of the TRAIN split; the official test split is never read
(and never appears in these records).

Outputs (written to --out, default `paper/generated`):

    numbers.tex      one \\newcommand per number quoted in the text
    tab_main.tex     main accuracy table (booktabs, single column)
    tab_pretrain.tex pretraining / probe gains per model
    fig_delta.pdf    per-dataset delta of the best FM arm vs the best training-free arm
    fig_cost.pdf     accuracy vs GPU-hours per arm (full data)
    provenance.md    sources, filters, record counts, definitions

Determinism: no RNG, no timestamps, every iteration order sorted or fixed by a module constant.
Run: `python scripts/paper/make_assets.py --out paper/generated`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

KINDS = ("pilot", "signal2")
WTL_MARGIN = 0.01
DEFAULT_RUNLOG = Path("runs/runlog.jsonl")
DEFAULT_METADATA = Path("data/metadata.csv")

# Run-log model names -> LaTeX label.  The macro suffix must stay letters-only.
MODEL_LABEL = {
    "mantisv2": "MantisV2",
    "moment-base": "Moment-base",
    "chronos-bolt-base": "Chronos-Bolt",
    "moment-large": "Moment-Large",
    "unishape": "UniShape",
}
MODEL_MACRO = {
    "mantisv2": "Mantis",
    "moment-base": "Momentbase",
    "chronos-bolt-base": "Chronosbolt",
    "moment-large": "Momentlarge",
    "unishape": "Unishape",
}
BASE_MODELS = ("mantisv2", "moment-base", "chronos-bolt-base")
ALL_MODELS = ("mantisv2", "moment-base", "chronos-bolt-base", "moment-large", "unishape")

BUDGET_MACRO = {"per_class_5": "Five", "fraction_1.0": "Full"}
BUDGET_LABEL = {"per_class_5": "5 per class", "fraction_1.0": "Full data"}
BUDGETS = ("per_class_5", "fraction_1.0")

REF_MACRO = {"rocketpfn": "Rocketpfn", "mr_hydra": "Mrhydra"}
REF_LABEL = {"rocketpfn": "RocketPFN", "mr_hydra": "MR-Hydra"}
REF_ARMS = ("rocketpfn", "mr_hydra")

# Arms shown as "FM fine-tuning" rows in the main table (one row per base model and arm).
MAIN_ARMS = ("probe", "head", "lora", "full", "scratch", "ft_tabpfn")
ARM_LABEL = {
    "probe": "probe",
    "head": "head",
    "lora": "LoRA",
    "full": "full",
    "scratch": "scratch",
    "ft_tabpfn": "FT-TabPFN",
}
# Best-of comparison arms of the W/T/L block (three base models).
WTL_ARMS = ("full", "lora", "ft_tabpfn")
# Arms eligible for "best FM" (tuned = the signal2 config chosen on the inner validation split).
FM_ARMS = ("probe", "head", "lora", "full", "ft_tabpfn", "tuned")
COST_ARMS = ("probe", "head", "lora", "full", "scratch", "ft_tabpfn", "grid", "tuned",
             "probe_random", "mr_hydra", "rocketpfn")

ACC_FMT = "{:.3f}"
DELTA_FMT = "{:+.3f}"
HOURS_FMT = "{:.1f}"

PDF_METADATA = {"Creator": "scripts/paper/make_assets.py", "CreationDate": None,
                "ModDate": None}

PLOT_RC = {
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "legend.fontsize": 6,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.linewidth": 0.6,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


# ---------------------------------------------------------------- loading

def _config_key(config: dict) -> str:
    return json.dumps(config, sort_keys=True, separators=(",", ":"), default=str)


def read_records(path: Path) -> list[dict]:
    """Parse the JSONL run log (never reads any dataset file)."""
    records = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("kind") in KINDS:
                records.append(record)
    return records


def _row(kind: str, record: dict) -> dict:
    config = record.get("config") or {}
    extra = record.get("extra") or {}
    cost = record.get("cost") or {}
    accuracy = extra.get("accuracy")
    try:
        accuracy = float(accuracy) if accuracy is not None else float("nan")
    except (TypeError, ValueError):
        accuracy = float("nan")
    return {
        "kind": kind,
        "dataset": config.get("dataset"),
        "budget": config.get("budget"),
        "model": config.get("model"),
        "arm": config.get("arm"),
        "seed": config.get("seed"),
        "lr": config.get("lr"),
        "epoch_multiplier": config.get("epoch_multiplier"),
        "experiment": config.get("experiment"),
        "status": record.get("status"),
        "accuracy": accuracy,
        "wall_s": (cost.get("wall_s") if isinstance(cost.get("wall_s"), (int, float)) else None),
        "cpu_cores": (cost.get("cpu_cores")
                      if isinstance(cost.get("cpu_cores"), (int, float)) else None),
        "hosted": cost.get("hosted"),
        "run_id": record.get("run_id"),
    }


def cells_frame(records: list[dict]) -> tuple[pd.DataFrame, dict]:
    """Deduplicate to one cell per (kind, config) and drop every failed cell.

    Rule (same as `tor/signal/signal2_report.py`): records sharing a config collapse to the last
    `ok` record, preferring non-grad-checkpoint retries.  Failed cells (oom/error) are excluded
    per cell, never imputed.
    """
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for record in records:
        grouped[(record.get("kind"), _config_key(record.get("config") or {}))].append(record)

    rows, dropped = [], Counter()
    ok_raw = 0
    for (kind, _), group in sorted(grouped.items()):
        ok = [record for record in group if record.get("status") == "ok"]
        if not ok:
            dropped[kind] += 1
            continue
        ok_raw += 1
        plain = [record for record in ok if not (record.get("config") or {}).get("grad_ckpt", False)]
        rows.append(_row(kind, (plain or ok)[-1]))

    cells = pd.DataFrame(rows)
    cells = cells[np.isfinite(cells["accuracy"].astype(float))].reset_index(drop=True)
    summary = {
        "records_raw": len(records),
        "config_keys": len(grouped),
        "cells_ok": ok_raw,
        "failed_cells": dict(sorted(dropped.items())),
        "cells_used": len(cells),
    }
    return cells, summary


def load_cells(runlog: Path) -> tuple[pd.DataFrame, dict]:
    return cells_frame(read_records(Path(runlog)))


# ---------------------------------------------------------------- helpers

def _sel(cells: pd.DataFrame, **eq) -> pd.DataFrame:
    sub = cells
    for column, value in eq.items():
        if value is None:
            continue
        sub = sub[sub[column] == value]
    return sub


def reference_table(cells: pd.DataFrame) -> pd.DataFrame:
    """(dataset, budget, seed) -> rocketpfn / mr_hydra accuracy and their best."""
    refs = cells[cells["arm"].isin(REF_ARMS)]
    table = refs.pivot_table(index=["dataset", "budget", "seed"], columns="arm",
                             values="accuracy", aggfunc="mean")
    for arm in REF_ARMS:
        if arm not in table.columns:
            table[arm] = np.nan
    table = table.dropna(subset=list(REF_ARMS)).reset_index()
    table["best_free"] = table[list(REF_ARMS)].max(axis=1)
    return table


def with_reference(cells: pd.DataFrame, refs: pd.DataFrame) -> pd.DataFrame:
    merged = cells.merge(refs, on=["dataset", "budget", "seed"], how="inner")
    merged["delta_rocketpfn"] = merged["accuracy"] - merged["rocketpfn"]
    merged["delta_mr_hydra"] = merged["accuracy"] - merged["mr_hydra"]
    merged["delta_best_free"] = merged["accuracy"] - merged["best_free"]
    return merged


def per_dataset_mean(frame: pd.DataFrame, column: str) -> pd.Series:
    """Average seeds first (one value per dataset), keeping the dataset index."""
    if frame.empty:
        return pd.Series(dtype=float)
    return frame.groupby("dataset")[column].mean()


def _dataset_mean(frame: pd.DataFrame, column: str) -> float | None:
    values = per_dataset_mean(frame, column)
    return float(values.mean()) if len(values) else None


def _missing(reason: str) -> str:
    return "--"


class NumberBook:
    """Ordered collection of LaTeX macros; every name must be letters-only."""

    def __init__(self) -> None:
        self.items: list[tuple[str, str]] = []
        self.names: set[str] = set()
        self.missing: list[tuple[str, str]] = []

    def add(self, name: str, text: str, reason: str | None = None) -> None:
        if not name.isalpha():
            raise ValueError(f"macro name {name!r} must be letters only")
        if name in self.names:
            raise ValueError(f"duplicate macro \\num{name}")
        self.names.add(name)
        if text == "--" and reason:
            self.missing.append((name, reason))
        self.items.append((name, text))

    def delta(self, name: str, value: float | None, reason: str) -> None:
        self.add(name, DELTA_FMT.format(value) if value is not None else _missing(reason), reason)

    def hours(self, name: str, value: float | None, reason: str) -> None:
        self.add(name, HOURS_FMT.format(value) if value is not None else _missing(reason), reason)

    def count(self, name: str, value: int | None, reason: str) -> None:
        self.add(name, str(int(value)) if value is not None else _missing(reason), reason)

    def render(self, source: str) -> str:
        lines = [
            "% Generated by scripts/paper/make_assets.py -- do not edit by hand.",
            f"% Source: {source} (kinds pilot, signal2); accuracy on held-out 30% of TRAIN.",
            "% Deltas are in accuracy units, 3 decimals; hours are wall-clock, 1 decimal.",
            "",
        ]
        for name, text in self.items:
            lines.append(f"\\newcommand{{\\num{name}}}{{{text}}}")
        return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- statistics

def best_fm_cells(cells: pd.DataFrame, refs: pd.DataFrame) -> pd.DataFrame:
    """Per (dataset, budget, seed): best FM accuracy and its delta vs the best free arm."""
    fm = cells[cells["arm"].isin(FM_ARMS) & cells["model"].isin(ALL_MODELS)]
    if fm.empty:
        return pd.DataFrame()
    best = fm.groupby(["dataset", "budget", "seed"], as_index=False)["accuracy"].max()
    merged = best.merge(refs[["dataset", "budget", "seed", "best_free"]],
                        on=["dataset", "budget", "seed"], how="inner")
    merged["delta"] = merged["accuracy"] - merged["best_free"]
    return merged


def wtl_counts(deltas: pd.Series, margin: float = WTL_MARGIN) -> dict:
    """Wins/ties/losses per dataset; ties are inclusive at +-margin (1e-9 float guard)."""
    eps = 1e-9
    wins = int((deltas > margin + eps).sum())
    ties = int((deltas.abs() <= margin + eps).sum())
    return {"wins": wins, "ties": ties, "losses": int(len(deltas) - wins - ties),
            "n": int(len(deltas))}


def spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 3 or len(y) < 3:
        return None
    from scipy.stats import spearmanr

    value = float(spearmanr(x, y).statistic)
    return value if math.isfinite(value) else None


# ---------------------------------------------------------------- numbers

def build_numbers(cells: pd.DataFrame, metadata: pd.DataFrame) -> tuple[NumberBook, dict]:
    refs = reference_table(cells)
    book = NumberBook()
    info: dict = {}

    datasets = sorted(str(d) for d in cells["dataset"].dropna().unique())
    seeds = sorted({int(s) for s in _sel(cells, kind="pilot")["seed"].dropna().unique()})
    book.count("NDatasets", len(datasets), "no dataset cells")
    book.count("NSeeds", len(seeds), "no pilot seeds")
    book.count("NModels", len(ALL_MODELS), "no models")

    full = with_reference(_sel(cells, arm="full"), refs)
    info["full_delta"] = {}
    for model in ALL_MODELS:
        for budget in BUDGETS:
            sub = full[(full["model"] == model) & (full["budget"] == budget)]
            for ref in REF_ARMS:
                name = f"FullDelta{MODEL_MACRO[model]}{BUDGET_MACRO[budget]}{REF_MACRO[ref]}"
                value = _dataset_mean(sub, f"delta_{ref}")
                book.delta(name, value, f"no full fine-tune cells for {model} at {budget}")
                info["full_delta"][(model, budget, ref)] = {
                    "mean_delta": value,
                    "n_datasets": int(sub["dataset"].nunique()) if not sub.empty else 0,
                }

    wtl = cells[cells["arm"].isin(WTL_ARMS) & cells["model"].isin(BASE_MODELS)]
    best_fm = wtl.groupby(["dataset", "budget", "seed"], as_index=False)["accuracy"].max()
    wtl_merged = best_fm.merge(refs[["dataset", "budget", "seed", "best_free"]],
                               on=["dataset", "budget", "seed"], how="inner")
    wtl_merged["delta"] = wtl_merged["accuracy"] - wtl_merged["best_free"]
    info["wtl"] = {}
    for budget in BUDGETS:
        sub = wtl_merged[wtl_merged["budget"] == budget]
        per_ds = per_dataset_mean(sub, "delta")
        counts = wtl_counts(per_ds)
        suffix = BUDGET_MACRO[budget]
        book.count(f"Wins{suffix}", counts["wins"], "no paired cells")
        book.count(f"Ties{suffix}", counts["ties"], "no paired cells")
        book.count(f"Losses{suffix}", counts["losses"], "no paired cells")
        book.delta(f"WtlDelta{suffix}", float(per_ds.mean()) if len(per_ds) else None,
                   "no paired cells")
        info["wtl"][budget] = {**counts, "mean_delta":
                               float(per_ds.mean()) if len(per_ds) else None}

    scratch = _sel(cells, arm="scratch")
    gain = full[["model", "dataset", "budget", "seed", "accuracy"]].merge(
        scratch[["model", "dataset", "budget", "seed", "accuracy"]],
        on=["model", "dataset", "budget", "seed"], how="inner", suffixes=("", "_scratch"))
    gain = gain[gain["model"].isin(BASE_MODELS)].copy()
    gain["delta"] = gain["accuracy"] - gain["accuracy_scratch"]
    book.delta("PretrainGainMean", _dataset_mean(gain, "delta") if len(gain) else None,
               "no paired full/scratch cells")
    book.delta("PretrainGainMedian", float(gain["delta"].median()) if len(gain) else None,
               "no paired full/scratch cells")
    for budget in BUDGETS:
        book.delta(f"PretrainGainMean{BUDGET_MACRO[budget]}",
                   _dataset_mean(gain[gain["budget"] == budget], "delta") if len(gain) else None,
                   "no paired full/scratch cells")
    info["pretrain"] = {"pairs": int(len(gain)),
                        "models": sorted(gain["model"].unique()) if len(gain) else []}

    probe = _sel(cells, arm="probe")
    random_probe = _sel(cells, arm="probe_random")
    probe_gain = probe[["model", "dataset", "budget", "seed", "accuracy"]].merge(
        random_probe[["model", "dataset", "budget", "seed", "accuracy"]],
        on=["model", "dataset", "budget", "seed"], how="inner", suffixes=("_pre", "_rand"))
    probe_gain["delta"] = probe_gain["accuracy_pre"] - probe_gain["accuracy_rand"]
    book.delta("ProbeGainMean",
               float(probe_gain["delta"].mean()) if len(probe_gain) else None,
               "no paired probe/probe_random cells")
    info["probe_gain"] = {"pairs": int(len(probe_gain))}
    for model in ALL_MODELS:
        sub = probe_gain[probe_gain["model"] == model]
        book.delta(f"ProbeGain{MODEL_MACRO[model]}",
                   float(sub["delta"].mean()) if len(sub) else None,
                   f"no paired probe/probe_random cells for {model}")
        for budget in BUDGETS:
            sub_b = sub[sub["budget"] == budget]
            book.delta(f"ProbeGain{MODEL_MACRO[model]}{BUDGET_MACRO[budget]}",
                       float(sub_b["delta"].mean()) if len(sub_b) else None,
                       f"no paired cells for {model} at {budget}")

    random_mr = random_probe.merge(refs[["dataset", "budget", "seed", "mr_hydra"]],
                                   on=["dataset", "budget", "seed"], how="inner")
    random_mr["delta"] = random_mr["accuracy"] - random_mr["mr_hydra"]
    book.delta("RandomProbeMinusMrhydraMean",
               float(random_mr["delta"].mean()) if len(random_mr) else None,
               "no paired probe_random/mr_hydra cells")
    info["random_probe_mr"] = {"pairs": int(len(random_mr))}

    grid = cells[(cells["arm"] == "grid") & (cells["model"] == "mantisv2")
                 & (cells["budget"] == "fraction_1.0") & (cells["seed"] == 0)]
    oracle = None
    if not grid.empty:
        best = grid.groupby("dataset", as_index=False)["accuracy"].max()
        best = best.merge(refs[(refs["budget"] == "fraction_1.0") & (refs["seed"] == 0)],
                          on=["dataset"], how="inner")
        best["delta"] = best["accuracy"] - best["best_free"]
        counts = wtl_counts(best["delta"])
        book.delta("OracleDeltaMean", float(best["delta"].mean()),
                   "no grid cells")
        book.count("OracleWins", counts["wins"], "no grid cells")
        book.count("OracleTies", counts["ties"], "no grid cells")
        book.count("OracleLosses", counts["losses"], "no grid cells")
        book.count("OracleNdatasets", counts["n"], "no grid cells")
        oracle = {"n_datasets": counts["n"], "mean_delta": float(best["delta"].mean()),
                  "wins": counts["wins"], "ties": counts["ties"], "losses": counts["losses"]}
    info["oracle"] = oracle

    gpu_hours = {}
    for arm in COST_ARMS:
        sub = _sel(cells, arm=arm)
        if sub.empty or sub["wall_s"].isna().any():
            value = None
        else:
            value = float(sub["wall_s"].sum()) / 3600.0
        gpu_hours[arm] = value
        book.hours(f"GpuHours{''.join(part.capitalize() for part in arm.split('_'))}",
                   value, f"no measured wall time for {arm}")
    total = None if any(v is None for v in gpu_hours.values()) else float(sum(gpu_hours.values()))
    book.hours("GpuHoursTotal", total, "unmeasured wall time")
    info["gpu_hours"] = gpu_hours

    for arm in ("mr_hydra", "rocketpfn"):
        sub = _sel(cells, arm=arm)
        if sub.empty or sub["cpu_cores"].isna().any() or sub["wall_s"].isna().any():
            value = None
        else:
            value = float((sub["cpu_cores"] * sub["wall_s"]).sum()) / 3600.0
        book.hours(f"{REF_MACRO[arm]}CpuCoreHours", value, f"no measured CPU time for {arm}")

    fm = best_fm_cells(cells, refs)
    for budget in BUDGETS:
        sub = fm[fm["budget"] == budget] if not fm.empty else fm
        per_ds = per_dataset_mean(sub, "delta")
        book.delta(f"BestFmDeltaAll{BUDGET_MACRO[budget]}",
                   float(per_ds.mean()) if len(per_ds) else None, "no best-FM cells")
        n_train = []
        for dataset in per_ds.index:
            match = metadata.loc[metadata["name"] == dataset, "n_train"]
            n_train.append(float(match.iloc[0]) if len(match) else float("nan"))
        xs = np.asarray(n_train, dtype=float)
        ys = per_ds.to_numpy(dtype=float)
        keep = np.isfinite(xs) & np.isfinite(ys)
        rho = spearman(xs[keep], ys[keep])
        book.delta(f"SpearmanBestFmNTrain{BUDGET_MACRO[budget]}", rho,
                   f"no n_train values for {budget}")

    return book, info


# ---------------------------------------------------------------- tables

def table_main(cells: pd.DataFrame, refs: pd.DataFrame) -> str:
    rows = [(model, arm) for model in BASE_MODELS for arm in MAIN_ARMS]
    rows += [("none", "mr_hydra"), ("none", "rocketpfn")]
    merged = with_reference(cells, refs)

    values: dict[tuple, dict] = {}
    n_datasets = {}
    for budget in BUDGETS:
        present = {}
        for model, arm in rows:
            sub = merged[(merged["model"] == model) & (merged["arm"] == arm)]
            present[(model, arm)] = set(sub[sub["budget"] == budget]["dataset"])
        common = set.intersection(*present.values()) if present else set()
        n_datasets[budget] = len(common)
        for model, arm in rows:
            sub = merged[(merged["model"] == model) & (merged["arm"] == arm)
                         & (merged["budget"] == budget) & merged["dataset"].isin(common)]
            values[(model, arm, budget)] = {
                "accuracy": _dataset_mean(sub, "accuracy"),
                "delta": _dataset_mean(sub, "delta_rocketpfn"),
            }

    lines = [
        "% Generated by scripts/paper/make_assets.py -- do not edit by hand.",
        "\\begin{table}[t]",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\caption{Mean accuracy on the held-out 30\\% of the TRAIN split (exploratory) and mean "
        "accuracy difference vs.\\ RocketPFN, at 5 examples per class and with the full training "
        "split. Average over seeds, then datasets "
        f"($n={n_datasets['per_class_5']}$ datasets at 5 per class, "
        f"$n={n_datasets['fraction_1.0']}$ with full data).}}",
        "\\label{tab:main}",
        "\\begin{tabular}{@{}lrrrr@{}}",
        "\\toprule",
        " & \\multicolumn{2}{c}{5 per class} & \\multicolumn{2}{c}{Full data} \\\\",
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
        "Arm & Acc. & $\\Delta$ & Acc. & $\\Delta$ \\\\",
        "\\midrule",
    ]
    model_groups = {BASE_MODELS[0]: True, BASE_MODELS[1]: True, BASE_MODELS[2]: True}
    for model in BASE_MODELS:
        if model_groups.get(model):
            lines.append(f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{MODEL_LABEL[model]}}}}} \\\\")
        for arm in MAIN_ARMS:
            cells_row = []
            for budget in BUDGETS:
                entry = values[(model, arm, budget)]
                acc = ACC_FMT.format(entry["accuracy"]) if entry["accuracy"] is not None else "--"
                delta = (DELTA_FMT.format(entry["delta"])
                         if entry["delta"] is not None else "--")
                cells_row += [acc, delta]
            lines.append(f"{ARM_LABEL[arm]} & " + " & ".join(cells_row) + " \\\\")
        if model != BASE_MODELS[-1]:
            lines.append("\\midrule")
    lines.append("\\midrule")
    lines.append("\\multicolumn{5}{@{}l}{\\emph{Training-free}} \\\\")
    for arm in ("mr_hydra", "rocketpfn"):
        cells_row = []
        for budget in BUDGETS:
            entry = values[("none", arm, budget)]
            acc = ACC_FMT.format(entry["accuracy"]) if entry["accuracy"] is not None else "--"
            delta = DELTA_FMT.format(entry["delta"]) if entry["delta"] is not None else "--"
            cells_row += [acc, delta]
        lines.append(f"{REF_LABEL[arm]} & " + " & ".join(cells_row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines) + "\n"


def table_pretrain(cells: pd.DataFrame) -> str:
    probe = cells[cells["arm"] == "probe"][["model", "dataset", "budget", "seed", "accuracy"]]
    rand = cells[cells["arm"] == "probe_random"][["model", "dataset", "budget", "seed",
                                                  "accuracy"]]
    full = cells[cells["arm"] == "full"][["model", "dataset", "budget", "seed", "accuracy"]]
    scratch = cells[cells["arm"] == "scratch"][["model", "dataset", "budget", "seed",
                                                "accuracy"]]
    budget = "fraction_1.0"

    def _pair(left, right, name_l, name_r):
        merged = left.merge(right, on=["model", "dataset", "budget", "seed"], how="inner",
                            suffixes=(name_l, name_r))
        merged["delta"] = merged[f"accuracy{name_l}"] - merged[f"accuracy{name_r}"]
        return merged[merged["budget"] == budget]

    probe_pair = _pair(probe, rand, "_pre", "_rand")
    ft_pair = _pair(full, scratch, "_full", "_scratch")
    # Models without a scratch arm still have a full fine-tune cell: report it alone.
    ft_only = full[(full["budget"] == budget)
                   & ~full["model"].isin(ft_pair["model"].unique())]

    def _mean(frame, column, model):
        sub = frame[frame["model"] == model]
        per_ds = per_dataset_mean(sub, column)
        return float(per_ds.mean()) if len(per_ds) else None

    lines = [
        "% Generated by scripts/paper/make_assets.py -- do not edit by hand.",
        "\\begin{table}[t]",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\caption{Linear-probe and full fine-tune accuracy with full data. Probe gain is "
        "pretrained minus random-initialised backbone; fine-tune gain is full fine-tune minus the "
        "same architecture trained from scratch. Paired cells only; means over datasets. "
        "``--'' marks an arm that does not exist for that model.}",
        "\\label{tab:pretrain}",
        "\\begin{tabular}{@{}lrrrrrr@{}}",
        "\\toprule",
        " & \\multicolumn{3}{c}{Linear probe} & \\multicolumn{3}{c}{Full fine-tune} \\\\",
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
        "Model & pre. & rand. & gain & FT & scratch & gain \\\\",
        "\\midrule",
    ]
    for model in ALL_MODELS:
        pre = _mean(probe_pair, "accuracy_pre", model)
        rnd = _mean(probe_pair, "accuracy_rand", model)
        p_gain = _mean(probe_pair, "delta", model)
        ft = _mean(ft_pair, "accuracy_full", model)
        sc = _mean(ft_pair, "accuracy_scratch", model)
        f_gain = _mean(ft_pair, "delta", model)
        if ft is None:
            ft = _mean(ft_only, "accuracy", model)
        row = [MODEL_LABEL[model]]
        row.append(ACC_FMT.format(pre) if pre is not None else "--")
        row.append(ACC_FMT.format(rnd) if rnd is not None else "--")
        row.append(DELTA_FMT.format(p_gain) if p_gain is not None else "--")
        row.append(ACC_FMT.format(ft) if ft is not None else "--")
        row.append(ACC_FMT.format(sc) if sc is not None else "--")
        row.append(DELTA_FMT.format(f_gain) if f_gain is not None else "--")
        lines.append(" & ".join(row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- figures

def figure_delta(cells: pd.DataFrame, refs: pd.DataFrame, path: Path) -> dict:
    fm = best_fm_cells(cells, refs)
    series = {}
    for budget in BUDGETS:
        sub = fm[fm["budget"] == budget]
        series[budget] = per_dataset_mean(sub, "delta")
    if not any(len(values) for values in series.values()):
        raise ValueError("no paired best-FM / best-free cells for the delta figure")
    sort_budget = "fraction_1.0" if len(series["fraction_1.0"]) else "per_class_5"
    order = series[sort_budget].sort_values(ascending=False).index.tolist()

    plt.rcParams.update(PLOT_RC)
    fig, ax = plt.subplots(figsize=(3.25, 2.05))
    x = np.arange(len(order))
    styles = {
        "per_class_5": dict(color="0.55", marker="o", linestyle=(0, (1.2, 1.2)),
                            markersize=3.0, linewidth=0.7, label="5 per class"),
        "fraction_1.0": dict(color="0.0", marker="s", linestyle="-",
                             markersize=2.6, linewidth=0.7, label="full data"),
    }
    for budget in BUDGETS:
        values = series[budget].reindex(order).to_numpy(dtype=float)
        ax.plot(x, values, **styles[budget])
    ax.axhline(0.0, color="0.3", linewidth=0.6, linestyle=":")
    ax.set_ylabel("$\\Delta$ accuracy (best FM $-$ best free)")
    ax.set_xlabel("Dataset (sorted by full-data $\\Delta$)")
    ax.set_xticks([0, len(order) - 1])
    ax.set_xticklabels(["1", str(len(order))])
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper right", handlelength=1.6, borderaxespad=0.2)
    fig.tight_layout(pad=0.3)
    fig.savefig(path, metadata=PDF_METADATA)
    plt.close(fig)
    return {"n_datasets": len(order),
            "mean_delta": {budget: float(series[budget].mean()) for budget in BUDGETS}}


def figure_cost(cells: pd.DataFrame, path: Path) -> dict:
    budget = "fraction_1.0"
    arms = [arm for arm in COST_ARMS if arm not in ("grid", "tuned", "probe_random")]
    sub = cells[(cells["budget"] == budget) & cells["arm"].isin(arms)]
    points = []
    for model in list(ALL_MODELS) + ["none"]:
        for arm in arms:
            part = sub[(sub["model"] == model) & (sub["arm"] == arm)]
            if part.empty or part["wall_s"].isna().any():
                continue
            points.append({
                "model": model, "arm": arm,
                "accuracy": float(part.groupby("dataset")["accuracy"].mean().mean()),
                "hours": float(part["wall_s"].mean()) / 3600.0,
                "n": int(part["dataset"].nunique()),
            })
    if not points:
        raise ValueError("no measured costs at full data")

    plt.rcParams.update(PLOT_RC)
    fig = plt.figure(figsize=(3.25, 3.0))
    ax = fig.add_axes([0.17, 0.48, 0.79, 0.49])
    markers = {"probe": "o", "head": "^", "lora": "s", "full": "D", "scratch": "v",
               "ft_tabpfn": "P", "mr_hydra": "X", "rocketpfn": "*"}
    shades = {"mantisv2": "0.0", "moment-base": "0.30", "chronos-bolt-base": "0.50",
              "moment-large": "0.68", "unishape": "0.80", "none": "0.0"}
    arm_handles, seen = [], set()
    for point in sorted(points, key=lambda p: (p["arm"], p["model"])):
        ax.plot(point["hours"], point["accuracy"], linestyle="none",
                marker=markers[point["arm"]],
                markersize=6.0 if point["arm"] in REF_ARMS else 4.4,
                markerfacecolor=shades[point["model"]],
                markeredgecolor=shades[point["model"]], markeredgewidth=0.6)
        if point["arm"] not in seen:
            seen.add(point["arm"])
            handle, = ax.plot([], [], linestyle="none", marker=markers[point["arm"]],
                              markersize=4.4, color="0.15",
                              label=("MR-Hydra" if point["arm"] == "mr_hydra"
                                     else "RocketPFN" if point["arm"] == "rocketpfn"
                                     else ARM_LABEL[point["arm"]]))
            arm_handles.append(handle)
    for point in points:
        if point["arm"] == "mr_hydra":
            ax.annotate("MR-Hydra", (point["hours"], point["accuracy"]),
                        textcoords="offset points", xytext=(3, -7), fontsize=5.5, color="0.2")
        if point["arm"] == "rocketpfn":
            ax.annotate("RocketPFN", (point["hours"], point["accuracy"]),
                        textcoords="offset points", xytext=(-24, 3), fontsize=5.5, color="0.2")
    model_handles = [plt.Line2D([], [], linestyle="none", marker="o", markersize=4,
                                markerfacecolor=shades[model], markeredgecolor=shades[model],
                                label=MODEL_LABEL[model]) for model in ALL_MODELS]
    ax.set_xscale("log")
    ax.set_xlabel("GPU-hours per run (log scale)")
    ax.set_ylabel("Mean accuracy (full data)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.legend(handles=arm_handles, frameon=False, loc="lower center",
               bbox_to_anchor=(0.5, 0.20), ncol=3, handlelength=1.0,
               columnspacing=0.9, fontsize=5.8)
    fig.legend(handles=model_handles, frameon=False, loc="lower center",
               bbox_to_anchor=(0.5, 0.03), ncol=3, handlelength=0.8,
               columnspacing=0.7, fontsize=5.8)
    fig.savefig(path, metadata=PDF_METADATA)
    plt.close(fig)
    return {"n_points": len(points), "arms": arms}


# ---------------------------------------------------------------- provenance

def _git_commit(path: Path) -> str:
    try:
        out = subprocess.run(["git", "log", "-1", "--format=%H", "--", str(path)],
                             capture_output=True, text=True, check=True).stdout.strip()
        return out or "not committed"
    except (OSError, subprocess.CalledProcessError):
        return "unknown (git unavailable)"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def provenance(cells: pd.DataFrame, summary: dict, book: NumberBook, infos: dict,
               runlog: Path, metadata: Path) -> str:
    datasets = sorted(str(d) for d in cells["dataset"].dropna().unique())
    raw = read_records(runlog)
    failures = Counter((record.get("kind"), (record.get("config") or {}).get("model"),
                        record.get("status")) for record in raw
                       if record.get("status") != "ok")
    duplicates = summary["records_raw"] - summary["config_keys"]
    failed_cells = summary["config_keys"] - summary["cells_ok"]
    commit = _git_commit(runlog)
    commit_line = f"- Run-log commit: `{commit}`."
    all_datasets = set(datasets)
    unishape = _sel(cells, model="unishape")
    unishape_lines = []
    unishape_raw = [record for record in raw
                    if (record.get("config") or {}).get("model") == "unishape"]
    unishape_failed = Counter(record.get("status") for record in unishape_raw
                              if record.get("status") != "ok")
    for arm in ("full", "probe", "probe_random", "tuned"):
        for budget in BUDGETS:
            sub = unishape[(unishape["arm"] == arm) & (unishape["budget"] == budget)]
            present = set(sub["dataset"])
            absent = sorted(all_datasets - present)
            if not present:
                continue
            unishape_lines.append(
                f"  - {arm} at {budget}: {len(present)} of {len(all_datasets)} datasets"
                + (f"; absent: {', '.join(absent)}" if absent else " (all datasets present)"))
    lines = [
        "# Provenance of the generated paper assets",
        "",
        "Generated by `scripts/paper/make_assets.py`. No number in this directory is typed by "
        "hand.",
        "",
        "## Source",
        "",
        f"- Run log: `{runlog}`",
        f"- SHA-256 of the run log used: `{_sha256(runlog)}`",
        f"- Git commit that last changed `{runlog}`: `{commit}`",
        f"- Dataset metadata: `{metadata}` (only `n_train` is used, for the Spearman block)",
        "- Record kinds read: `pilot` and `signal2` only.",
        "- Measurement: accuracy on a held-out 30% of the TRAIN split. The official test split is "
        "never read by these records and is not touched by this script.",
        "",
        "## Filters",
        "",
        f"- Records parsed: {summary['records_raw']} (kinds pilot, signal2).",
        f"- Distinct configs: {summary['config_keys']}. Records that repeat an earlier config "
        f"collapse to the last `ok` record of that config (preferring non-grad-checkpoint "
        f"retries): {duplicates} repeated record(s).",
        f"- Configs with no `ok` record (excluded per cell, never imputed): {failed_cells}.",
        f"- Cells with status `ok` and a finite accuracy: {summary['cells_used']}.",
        f"- Registered number macros: {len(book.items)}; macros without data (`--`): "
        f"{len(book.missing)}.",
        "- Failed cells are excluded per cell and never imputed. Failures present in the log "
        "(after the same dedup):",
    ]
    for (kind, model, status), count in sorted(failures.items(), key=lambda item: str(item[0])):
        lines.append(f"  - {kind} / {model} / {status}: {count}")
    lines += [
        "",
        "## Coverage",
        "",
        f"- Datasets: {len(datasets)} ({', '.join(datasets)}).",
        f"- Seeds: 0, 1, 2 in `pilot`; seed 0 (plus 1-2 for the random-init probes) in `signal2`.",
        "- Per-model arms present:",
        "  - mantisv2, moment-base: probe, head, LoRA, full, scratch, FT-TabPFN, and tuned "
        "(signal2, seed 0);",
        "  - chronos-bolt-base: probe, head, LoRA, full, scratch, FT-TabPFN;",
        "  - moment-large, unishape: probe and full only (signal2; full data and 5 per class).",
        "",
        "## Definitions",
        "",
        "- Budgets: `per_class_5` = 5 examples per class (\u201cfive\u201d); `fraction_1.0` = full "
        "training split (\u201cfull\u201d).",
        "- Averaging order: average seeds first (one number per dataset), then datasets. Paired "
        "comparisons use identical (dataset, budget, seed) cells only.",
        "- Best training-free (`best free`) = max over RocketPFN and MR-Hydra on the same "
        "(dataset, budget, seed).",
        "- Best FM = max over the FM arms available in that cell: probe, head, LoRA, full, "
        "FT-TabPFN, tuned. `grid` (a 6-config oracle) and `scratch` (random init) are excluded "
        "from \u201cbest FM\u201d; `scratch` is used only for the pretraining gain.",
        "- W/T/L: best of {full, LoRA, FT-TabPFN} over the three base models vs best free; a win "
        f"is a per-dataset mean delta > +{WTL_MARGIN:.2f}, a tie is |delta| <= {WTL_MARGIN:.2f}, "
        "a loss is < -0.01.",
        "- Pretraining gain = full fine-tune minus the same architecture trained from scratch "
        "(paired cells, three base models; mean over datasets, and the median over all pairs).",
        "- Probe gain = pretrained linear probe minus random-initialised linear probe (paired "
        "cells, all five models); listed per model and over all pairs.",
        "- Random probe - MR-Hydra = random-initialised linear probe minus MR-Hydra (paired "
        "cells, all five models).",
        "- Oracle = mantisv2 best of the six grid configs (3 learning rates x 2 epoch "
        "multipliers) at full data, seed 0, scored on the held-out 30% (optimistic; never used "
        "for a gate).",
        "- GPU-hours = sum of measured `cost.wall_s` over the cells of an arm / 3600, both "
        "budgets, all models. CPU core-hours of a baseline = sum(`cpu_cores` x `wall_s`) / 3600 "
        "(the host was shared, so these are upper bounds on exclusive cost).",
        "- Spearman rho is computed across the 20 per-dataset best-FM deltas against "
        "`data/metadata.csv` `n_train` (the full train split size, not the 5-per-class sample).",
        "",
        "## Per output",
        "",
        "### numbers.tex",
        "",
        commit_line,
        "- Source: all `pilot` + `signal2` cells above; filters as in \u201cFilters\u201d.",
        "- Per model x budget x reference: mean delta of the `full` arm vs RocketPFN and "
        "MR-Hydra. n datasets per cell:",
    ]
    for (model, budget, ref), entry in sorted(infos["full_delta"].items()):
        lines.append(f"  - {model} / {budget} / {ref}: n={entry['n_datasets']}, "
                     f"mean delta={entry['mean_delta'] if entry['mean_delta'] is None else round(entry['mean_delta'], 3)}")
    lines += [
        f"- W/T/L block: n={infos['wtl']['per_class_5']['n']} datasets at 5 per class, "
        f"n={infos['wtl']['fraction_1.0']['n']} with full data; best of {len(WTL_ARMS)} arms x "
        f"{len(BASE_MODELS)} base models vs best free.",
        f"- Pretraining gain: {infos['pretrain']['pairs']} paired cells, "
        f"models {', '.join(infos['pretrain']['models']) or 'none'}.",
        f"- Probe gain: {infos['probe_gain']['pairs']} paired cells over all five models.",
        f"- Random probe - MR-Hydra: {infos['random_probe_mr']['pairs']} paired cells.",
    ]
    if infos["oracle"]:
        oracle = infos["oracle"]
        lines.append(f"- Oracle: mantisv2, full data, seed 0, n={oracle['n_datasets']} datasets, "
                     f"mean delta={oracle['mean_delta']:.3f}, W/T/L="
                     f"{oracle['wins']}/{oracle['ties']}/{oracle['losses']}.")
    lines += [
        "- GPU-hours per arm (both budgets, all models): "
        + ", ".join(f"{arm}={value:.1f}" if value is not None else f"{arm}=missing: unmeasured"
                    for arm, value in infos["gpu_hours"].items()) + ".",
        "",
        "### tab_main.tex",
        "",
        commit_line,
        "- Rows: probe, head, LoRA, full, scratch, FT-TabPFN for the three base models, plus "
        "MR-Hydra and RocketPFN.",
        "- Datasets: restricted to the intersection of datasets where every listed row has at "
        "least one ok cell at that budget (denominators in the caption).",
        "- Cells: mean accuracy over seeds then datasets; delta vs RocketPFN per "
        "(dataset, budget, seed), then the same averaging.",
        "",
        "### tab_pretrain.tex",
        "",
        commit_line,
        "- Full data only (both-budget values are in numbers.tex as `\\numProbeGain*Five/Full` "
        "and `\\numFullDelta*`).",
        "- Probe block: probe vs probe_random, paired cells, all five models.",
        "- Fine-tune block: full vs scratch, paired cells; models without a scratch arm "
        "(moment-large, unishape) show `--`.",
        "",
        "### fig_delta.pdf",
        "",
        commit_line,
        "- Per dataset: best FM minus best free, mean over seeds, for both budgets; datasets "
        "sorted by the full-data delta (descending).",
        f"- n datasets: 5 per class {infos['fig_delta']['n_datasets']}, full data "
        f"{infos['fig_delta']['n_datasets']}.",
        "",
        "### fig_cost.pdf",
        "",
        commit_line,
        "- Full data only; one point per (model, arm): mean accuracy over datasets vs mean "
        "measured wall time per run (log x).",
        "- Arms shown: " + ", ".join(infos["fig_cost"]["arms"]) + ".",
        "- FT-TabPFN wall time is the measured TabPFN fit inside the full-fine-tune cell, as "
        "recorded by the run; no value is estimated.",
        "",
        "### UniShape OOM cells",
        "",
        commit_line,
        "- UniShape records with a failed status are excluded per cell; no value is imputed.",
        "- Failures in the log: " + (", ".join(f"{status} x{count}" for status, count
                                               in sorted(unishape_failed.items())) or "none") + ".",
        "- Datasets contributing after exclusion:",
    ] + unishape_lines + [
        "",
        "## Missing numbers",
        "",
    ]
    if book.missing:
        for name, reason in book.missing:
            lines.append(f"- `\\num{name}`: missing: {reason}")
    else:
        lines.append("- None.")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("paper/generated"))
    parser.add_argument("--runlog", type=Path, default=DEFAULT_RUNLOG)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    cells, summary = load_cells(args.runlog)
    metadata = pd.read_csv(args.metadata)

    book, infos = build_numbers(cells, metadata)
    refs = reference_table(cells)

    (args.out / "numbers.tex").write_text(
        book.render(f"{args.runlog} @ {_git_commit(args.runlog)}"), encoding="utf-8")
    (args.out / "tab_main.tex").write_text(table_main(cells, refs), encoding="utf-8")
    (args.out / "tab_pretrain.tex").write_text(table_pretrain(cells), encoding="utf-8")
    infos["fig_delta"] = figure_delta(cells, refs, args.out / "fig_delta.pdf")
    infos["fig_cost"] = figure_cost(cells, args.out / "fig_cost.pdf")
    (args.out / "provenance.md").write_text(
        provenance(cells, summary, book, infos, args.runlog, args.metadata), encoding="utf-8")

    print(f"wrote {len(list(args.out.iterdir()))} files to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
