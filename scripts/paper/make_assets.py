#!/usr/bin/env python
"""Generate every number, table and figure of the workshop paper from run records.

Source of truth: `runs/runlog.jsonl`, records of kind "pilot" and "signal2" only.  Both kinds
measure accuracy on a held-out 30% of the TRAIN split; the official test split is never read
(and never appears in these records).

Outputs (written to --out, default `paper/generated`):

    numbers.tex      one \\newcommand per number quoted in the text
    tab_main.tex     main accuracy table (booktabs, single column)
    tab_pretrain.tex pretraining / probe gains per model
    tab_stats_full.tex     paired tests: full fine-tune vs the two references
    tab_stats_bestfm.tex   paired test: best FM arm vs best training-free baseline
    tab_stats_pretrain.tex paired tests: pretraining and probe gains
    tab_minirocket_pairs.tex paired tests: full fine-tune vs MiniRocket + ridge (E4)
    tab_oracle.tex   oracle delta and W/T/L per model and budget
    tab_equiv.tex    equivalence (TOST) and power per comparison, from scripts/paper/equivalence.py
    fig_delta.pdf    per-dataset delta of the best FM arm vs the best training-free arm
    fig_cost.pdf     accuracy vs GPU-hours per arm (full data, GPU arms only)
    fig_cd.pdf       critical-difference diagram (both budgets)
    provenance.md    sources, filters, record counts, definitions, missing cells

Determinism: no timestamps, every iteration order sorted or fixed by a module constant.  The only
RNG is the bootstrap, which uses `numpy.random.default_rng(0)` independently for every interval.
The equivalence block is computed by `scripts/paper/equivalence.py` (imported, not re-implemented);
its bootstrap and power simulation use their own fixed seeds.  Run:
`python scripts/paper/make_assets.py --out paper/generated`.  Add `--strict` to exit non-zero
when any data cell behind a paper table is missing (a failed attempt leaves a missing cell only
when no sibling config succeeded; nothing is imputed).
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import importlib.util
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
from scipy.stats import friedmanchisquare, rankdata, studentized_range, wilcoxon  # noqa: E402

KINDS = ("pilot", "signal2")
WTL_MARGIN = 0.01
BOOTSTRAP_RESAMPLES = 10000
BOOTSTRAP_SEED = 0
ALPHA = 0.05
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
# At fraction_1.0 the E1/E2 grid cells train on the inner 80% split, so they cannot bound
# full-data tuning.  Only experiments whose fraction_1.0 grid trains on 100% of the training
# pool feed that oracle (E1c; E1b for chronos-bolt-base).  per_class_5 uses no inner split, so
# its oracle keeps every grid experiment unchanged.
FULL_DATA_GRID_EXPERIMENTS = ("E1b", "E1c")

REF_MACRO = {"rocketpfn": "Rocketpfn", "mr_hydra": "Mrhydra", "minirocket_ridge": "MiniRocket"}
REF_LABEL = {"rocketpfn": "RocketPFN", "mr_hydra": "MR-Hydra",
             "minirocket_ridge": "MiniRocket"}
REF_ARMS = ("rocketpfn", "mr_hydra")
# ROCKET ladder (E4): the three training-free methods ordered by the H1 hypothesis
# (MiniRocket <= MR-Hydra <= RocketPFN in mean accuracy).  Shown as the training-free block of
# tab_main and ranked in fig_cd.  `best_free` keeps its frozen definition max(RocketPFN, MR-Hydra)
# (REF_ARMS): folding MiniRocket into it would silently redefine every existing best-FM number,
# so the ladder is reported as its own block instead (see provenance.md, "Definitions").
ROCKET_LADDER = ("minirocket_ridge", "mr_hydra", "rocketpfn")
# Directed ladder comparisons for the paired test block: (left, right) reads left - right.
LADDER_PAIRS = (("minirocket_ridge", "mr_hydra"), ("minirocket_ridge", "rocketpfn"),
                ("mr_hydra", "rocketpfn"))
# FM fine-tune vs MiniRocket (E4): each model's `full` arm minus MiniRocket + ridge, read
# left - right (positive favours fine-tuning).  One family of 5 models x 2 budgets = 10 pairs,
# Holm-adjusted inside it.  Separate from `FullStat*` (vs RocketPFN/MR-Hydra), so no existing
# number moves when these cells appear.
FM_MINIROCKET_REF = "minirocket_ridge"
# CPU-only arms: reported as CPU core-hours (sum of cpu_cores x wall_s / 3600), never GPU-hours.
CPU_COST_ARMS = ("mr_hydra", "minirocket_ridge")

# Critical-difference methods: (label, macro stem, run-log model, arm).  The macro stem is used by
# the \numRank<Method><Budget> macros, so it must stay letters-only.
CD_METHODS = tuple((MODEL_LABEL[model], MODEL_MACRO[model], model, "full")
                   for model in ALL_MODELS) + (
    (REF_LABEL["minirocket_ridge"], REF_MACRO["minirocket_ridge"], "none", "minirocket_ridge"),
    (REF_LABEL["mr_hydra"], REF_MACRO["mr_hydra"], "none", "mr_hydra"),
    (REF_LABEL["rocketpfn"], REF_MACRO["rocketpfn"], "none", "rocketpfn"),
)

# Arms shown as "FM fine-tuning" rows in the main table (one row per base model and arm).
# Scratch is a control reported in the pretraining table, not in the main accuracy table.
MAIN_ARMS = ("probe", "head", "lora", "full", "ft_tabpfn")
ARM_LABEL = {
    "probe": "probe",
    "head": "head",
    "lora": "LoRA",
    "full": "full",
    "scratch": "scratch",
    "ft_tabpfn": "FT-TabPFN",
}
# Arm order used by the provenance coverage list (derived from the cells, never typed).
COVERAGE_ARMS = ("probe", "probe_random", "head", "lora", "full", "scratch", "ft_tabpfn",
                 "grid", "tuned")
COVERAGE_ARM_LABEL = {**ARM_LABEL, "probe_random": "probe-random", "grid": "grid",
                      "tuned": "tuned"}
# Best-of comparison arms (all five models where they exist).  Every "best FM" in the paper uses
# exactly this set, scored by its seed mean per dataset before taking the maximum.
WTL_ARMS = ("full", "lora", "ft_tabpfn")
# Arms with a measured GPU cost.  FT-TabPFN is a derived component of its parent full run: it is
# reported on its own but never added to the GPU-hour total.  MR-Hydra is CPU-only.
GPU_COST_ARMS = ("probe", "head", "lora", "full", "scratch", "grid", "tuned", "probe_random",
                 "rocketpfn")
DERIVED_GPU_ARM = "ft_tabpfn"
COST_ARMS = GPU_COST_ARMS + (DERIVED_GPU_ARM, *CPU_COST_ARMS)

# Equivalence (TOST) and power block.  `scripts/paper/equivalence.py` owns every definition and
# the margins; this module only registers its numbers.  LaTeX control sequences are letters only,
# so a margin suffix is spelled out (0.02 -> "DTwo", 0.03 -> "DThree").
EQUIV_MARGINS = (0.02, 0.03)
EQUIV_MARGIN_SUFFIX = {0.02: "DTwo", 0.03: "DThree"}
# A paired TOST and an SD need at least two datasets; below that the block prints `--` with a
# reason instead of a verdict (the report itself is only ever run on the 20 datasets).
EQUIV_MIN_DATASETS = 2
# Verdict words as they appear in a table cell (the macros carry the full word).
EQUIV_VERDICT_CELL = {
    "equivalent": "equiv.",
    "not equivalent": "not equiv.",
    "inconclusive": "inconcl.",
}
# Caption label of each Holm family in the tab_equiv frame (sizes are read from the frame, so a
# family that is absent from the run log is not claimed in the caption).
EQUIV_FAMILY_CAPTION = {
    "parity": "best FM vs.\\ best free",
    "mantis_full": "MantisV2 full vs.\\ its two references",
    "probe_gain": "the two probe-gain models vs.\\ probe-random",
    "ladder": "the MiniRocket ladder (three pairs $\\times$ two budgets)",
    "fm_minirocket": "the five fine-tuned models vs.\\ MiniRocket (five models $\\times$ two budgets)",
}

ACC_FMT = "{:.3f}"
DELTA_FMT = "{:+.3f}"
HOURS_FMT = "{:.1f}"
RANK_FMT = "{:.2f}"
CD_FMT = "{:.2f}"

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
        "gpu_model": cost.get("gpu_model"),
        "device": extra.get("device"),
        "from_full_run_id": extra.get("from_full_run_id"),
        "run_id": record.get("run_id"),
    }


def cells_frame(records: list[dict]) -> tuple[pd.DataFrame, dict]:
    """Deduplicate to one cell per (kind, config) and drop every failed attempt.

    Rule (same as `tor/signal/signal2_report.py`): records sharing a config collapse to the last
    `ok` record, preferring non-grad-checkpoint retries.  A failed config is dropped; it leaves a
    missing cell only when no sibling config (identical apart from gradient checkpointing) has an
    `ok` record, and no value is ever imputed. A checkpointed sibling that also succeeded is the
    same cell, so only its non-checkpointed record becomes a row. Every `ok` record of a config
    that is not the one used is reported as superseded (`summary["superseded"]`), so a deliberate
    rerun of an existing cell (E2c) is listed in provenance.md instead of being counted twice.
    """
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for record in records:
        grouped[(record.get("kind"), _config_key(record.get("config") or {}))].append(record)

    used_rows: list[tuple[str, dict]] = []
    dropped = Counter()
    failed_detail: Counter = Counter()
    failed_recovered: Counter = Counter()
    superseded: list[dict] = []
    ok_raw = 0
    for (kind, _key), group in sorted(grouped.items()):
        ok = [record for record in group if record.get("status") == "ok"]
        if not ok:
            dropped[kind] += 1
            last = group[-1]
            key = (kind, (last.get("config") or {}).get("model"), last.get("status"))
            failed_detail[key] += 1
            # A failed attempt is not a missing cell when its sibling config (identical except
            # for gradient checkpointing) has an ok record: that record is the cell used.
            sibling = dict(last.get("config") or {})
            sibling["grad_ckpt"] = not bool(sibling.get("grad_ckpt", False))
            if any(record.get("status") == "ok"
                   for record in grouped.get((kind, _config_key(sibling)), [])):
                failed_recovered[key] += 1
            continue
        ok_raw += 1
        plain = [record for record in ok if not (record.get("config") or {}).get("grad_ckpt", False)]
        used = (plain or ok)[-1]
        used_rows.append((kind, used))
        if len(ok) > 1:
            config = used.get("config") or {}
            superseded.append({
                "kind": kind, "model": config.get("model"), "dataset": config.get("dataset"),
                "budget": config.get("budget"), "arm": config.get("arm"),
                "seed": config.get("seed"), "n_ok": len(ok), "used": used.get("run_id"),
                "superseded": [record.get("run_id") for record in ok
                               if record.get("run_id") != used.get("run_id")],
            })

    # One row per cell: a checkpointed run whose non-checkpointed sibling also succeeded is the
    # same cell (the sibling-failure branch above uses the same rule), never a second row.
    plain_cells = {(kind, _config_key({**(used.get("config") or {}), "grad_ckpt": False}))
                   for kind, used in used_rows
                   if not (used.get("config") or {}).get("grad_ckpt", False)}
    rows, duplicate_siblings = [], 0
    for kind, used in used_rows:
        config = used.get("config") or {}
        if config.get("grad_ckpt", False) and (kind, _config_key(
                {**config, "grad_ckpt": False})) in plain_cells:
            duplicate_siblings += 1
            continue
        rows.append(_row(kind, used))

    cells = pd.DataFrame(rows)
    cells = cells[np.isfinite(cells["accuracy"].astype(float))].reset_index(drop=True)
    superseded.sort(key=lambda item: tuple(str(item[field]) for field in
                                           ("kind", "model", "arm", "budget", "dataset", "seed")))
    summary = {
        "records_raw": len(records),
        "config_keys": len(grouped),
        "cells_ok": ok_raw,
        "failed_cells": dict(sorted(dropped.items())),
        "failed_detail": dict(sorted(failed_detail.items(), key=lambda item: str(item[0]))),
        "failed_recovered": dict(sorted(failed_recovered.items(), key=lambda item: str(item[0]))),
        "superseded": superseded,
        "duplicate_siblings": duplicate_siblings,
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


def main_models(cells: pd.DataFrame) -> tuple[str, ...]:
    """Models present in the main table: every model with at least one full fine-tune cell."""
    present = tuple(model for model in ALL_MODELS
                    if not _sel(cells, model=model, arm="full").empty)
    return present or BASE_MODELS


def minirocket_present(cells: pd.DataFrame) -> bool:
    """True once the E4 arm (MiniRocket + ridge) has at least one cell.

    The whole ROCKET ladder block (tab_main row, `Ladder*` macros, rank entry, equivalence
    comparisons, required cells) joins the assets only then, so a run log without E4 reproduces
    the assets exactly as they were and a half-run arm is reported as missing, never averaged in.
    """
    return "arm" in cells.columns and bool((cells["arm"] == "minirocket_ridge").any())


def table_free_arms(cells: pd.DataFrame) -> tuple[str, ...]:
    """Training-free rows of tab_main: MiniRocket (once E4 has cells), MR-Hydra, RocketPFN."""
    return ROCKET_LADDER if minirocket_present(cells) else ("mr_hydra", "rocketpfn")


def fm_minirocket_stem(model: str, budget: str) -> str:
    """Letters-only macro stem for one FM-vs-MiniRocket pair: ``FmVsMini`` + model + budget.

    ``mantisv2`` / ``per_class_5`` -> ``FmVsMiniMantisFive``.  The same stem carries the paired
    test macros (``\\numFmVsMini*Mean/CiLo/CiHi/P``) and the equivalence macros
    (``\\numEquiv*FmVsMini*``), so one pair is one stem everywhere.
    """
    return f"FmVsMini{MODEL_MACRO[model]}{BUDGET_MACRO[budget]}"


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
        self.add(name, fmt_delta(value) if value is not None else _missing(reason), reason)

    def hours(self, name: str, value: float | None, reason: str) -> None:
        self.add(name, HOURS_FMT.format(value) if value is not None else _missing(reason), reason)

    def count(self, name: str, value: int | None, reason: str) -> None:
        self.add(name, str(int(value)) if value is not None else _missing(reason), reason)

    def pvalue(self, name: str, value: float | None, reason: str) -> None:
        self.add(name, fmt_p(value), reason)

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

def best_fm_cells(cells: pd.DataFrame, refs: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per (dataset, budget): best FM by seed mean, and its delta vs seed-mean best free.

    Order matters (PI ruling R1): every candidate arm is first scored by its mean over seeds, and
    only then is the maximum taken.  Candidates are {full, LoRA, FT-TabPFN} over all five models
    where they exist; best free is max(seed-mean MR-Hydra, seed-mean RocketPFN).  This is the one
    definition used by W/T/L, fig_delta, the Spearman correlations and every ``best FM`` macro.
    """
    columns = ["dataset", "budget", "model", "arm", "accuracy", "best_free", "delta"]
    fm = cells[cells["arm"].isin(WTL_ARMS) & cells["model"].isin(ALL_MODELS)]
    if fm.empty:
        return pd.DataFrame(columns=columns)
    seed_mean = (fm.groupby(["dataset", "budget", "model", "arm"], as_index=False)["accuracy"]
                   .mean())
    model_order = {model: i for i, model in enumerate(ALL_MODELS)}
    arm_order = {arm: i for i, arm in enumerate(WTL_ARMS)}
    seed_mean["_m"] = seed_mean["model"].map(model_order)
    seed_mean["_a"] = seed_mean["arm"].map(arm_order)
    seed_mean = seed_mean.sort_values(["dataset", "budget", "_m", "_a"])
    best = seed_mean.loc[seed_mean.groupby(["dataset", "budget"])["accuracy"].idxmax()]
    best = best[["dataset", "budget", "model", "arm", "accuracy"]]

    refs_mean = (cells[cells["arm"].isin(REF_ARMS)]
                 .groupby(["dataset", "budget", "arm"])["accuracy"].mean().unstack("arm"))
    for arm in REF_ARMS:
        if arm not in refs_mean.columns:
            refs_mean[arm] = np.nan
    best_free = (refs_mean[list(REF_ARMS)].max(axis=1).rename("best_free").reset_index())
    merged = best.merge(best_free, on=["dataset", "budget"], how="inner")
    merged["delta"] = merged["accuracy"] - merged["best_free"]
    return merged[columns].reset_index(drop=True)


def dataset_seed_mean(cells: pd.DataFrame, arm: str, model: str | None = None,
                      budget: str | None = None) -> pd.Series:
    """One accuracy per dataset: mean over seeds for a single arm (and optional model/budget)."""
    sub = cells[cells["arm"] == arm]
    if model is not None:
        sub = sub[sub["model"] == model]
    if budget is not None:
        sub = sub[sub["budget"] == budget]
    return sub.groupby("dataset")["accuracy"].mean()


def paired_delta(left: pd.Series, right: pd.Series) -> pd.Series:
    """Per-dataset difference over the datasets present in both series."""
    index = left.index.intersection(right.index)
    return (left.reindex(index) - right.reindex(index)).dropna()


def probe_gain_series(cells: pd.DataFrame, model: str, budget: str) -> pd.Series:
    """One probe gain per dataset: seed-mean pretrained probe minus seed-mean random probe.

    Both sides are averaged over their own seeds first (the same pairing as every reference
    delta), so this one definition feeds the ``\\numProbeRand*`` macros and tab_pretrain.
    """
    return paired_delta(dataset_seed_mean(cells, "probe", model, budget),
                        dataset_seed_mean(cells, "probe_random", model, budget))


def random_mr_series(cells: pd.DataFrame, model: str, budget: str) -> pd.Series:
    """One random-probe minus MR-Hydra delta per dataset, seeds averaged first on both sides."""
    return paired_delta(dataset_seed_mean(cells, "probe_random", model, budget),
                        dataset_seed_mean(cells, "mr_hydra", None, budget))


def arm_reference_deltas(cells: pd.DataFrame, arm: str, model: str | None, budget: str,
                         ref: str) -> pd.Series:
    """One delta per dataset: seed-mean arm minus seed-mean reference on the same budget.

    Both sides are averaged over their own seeds *first*, so a difference never mixes a
    single-seed arm cell with a multi-seed reference cell (or vice versa); datasets where
    either side has no cell are dropped, never imputed.  This is the one definition behind
    every reference delta in the paper: the ``\\numFullDelta*`` macros, the ``FullStat*``
    comparisons and the tab_main delta columns.
    """
    left = dataset_seed_mean(cells, arm, model, budget)
    right = dataset_seed_mean(cells, ref, None, budget)
    return paired_delta(left, right)


def bootstrap_ci(values, resamples: int = BOOTSTRAP_RESAMPLES,
                 seed: int = BOOTSTRAP_SEED) -> tuple[float | None, float | None]:
    """Percentile 95% CI of the mean over datasets (independent default_rng(seed) per call)."""
    array = np.asarray(list(values), dtype=float)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return None, None
    rng = np.random.default_rng(seed)
    draws = array[rng.integers(0, array.size, size=(resamples, array.size))].mean(axis=1)
    low, high = np.percentile(draws, [2.5, 97.5])
    return float(low), float(high)


def wilcoxon_p(values, alternative: str = "two-sided") -> float | None:
    """Signed-rank p on per-dataset differences; None when there is nothing to test."""
    diffs = np.asarray(list(values), dtype=float)
    diffs = diffs[np.isfinite(diffs)]
    if diffs.size == 0:
        return None
    if np.allclose(diffs, 0.0):
        return 1.0
    try:
        return float(wilcoxon(diffs, zero_method="wilcox", alternative=alternative).pvalue)
    except ValueError:
        return None


def holm_adjust(pvalues: dict) -> dict:
    """Holm step-down adjustment inside one family; None entries stay None."""
    items = sorted(((key, p) for key, p in pvalues.items() if p is not None),
                   key=lambda item: item[1])
    adjusted: dict = {key: None for key in pvalues}
    running = 0.0
    total = len(items)
    for position, (key, p) in enumerate(items):
        running = max(running, min(1.0, (total - position) * p))
        adjusted[key] = running
    return adjusted


def fmt_delta(value: float | None) -> str:
    """Signed 3-decimal delta; anything that rounds to zero prints as an unsigned ``0.000``."""
    if value is None:
        return "--"
    if abs(value) < 0.0005:
        return "0.000"
    return DELTA_FMT.format(value)


def fmt_p(value: float | None) -> str:
    """Bare p-value payload, for cells under a ``p`` column header."""
    if value is None:
        return "--"
    if not math.isfinite(value):
        return "--"
    return "<0.001" if value < 0.001 else f"{value:.3f}"


def fmt_p_label(value: float | None) -> str:
    """A p-value written out in running text: ``p<0.001`` or ``p=0.012``, never ``p=<...``."""
    if value is None or not math.isfinite(value):
        return "--"
    return "p<0.001" if value < 0.001 else f"p={value:.3f}"


def _fmt_effect(value: float | None) -> str:
    """An unsigned effect size (an MDE, a distance): 3 decimals, or ``--`` when it is not finite."""
    if value is None or not math.isfinite(float(value)):
        return "--"
    return ACC_FMT.format(value)


NUMBER_WORDS = ("No", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine",
                "Ten")


def _count_word(count: int) -> str:
    """A small count spelled out, for provenance prose (``Six comparisons``, not ``6``)."""
    return NUMBER_WORDS[count] if 0 <= count < len(NUMBER_WORDS) else str(count)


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
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    from scipy.stats import spearmanr

    value = float(spearmanr(x, y).statistic)
    return value if math.isfinite(value) else None


def spearman_pvalue(x: np.ndarray, y: np.ndarray) -> float | None:
    """Two-sided p-value of the Spearman correlation, on the same finite pairs as `spearman`."""
    if len(x) < 3 or len(y) < 3:
        return None
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    from scipy.stats import spearmanr

    value = float(spearmanr(x, y).pvalue)
    return value if math.isfinite(value) else None


# ---------------------------------------------------------------- numbers

def oracle_table(cells: pd.DataFrame, refs: pd.DataFrame, model: str,
                 budget: str) -> pd.DataFrame | None:
    """Best of the six full-data grid configs per dataset (seed 0) vs the seed-0 best free arm.

    At fraction_1.0 only grid cells trained on 100% of the training pool count (E1c, plus E1b
    for chronos-bolt-base); the E1/E2 cells trained on the inner 80% are excluded so the bound
    is not undercut by the smaller fitting set. At per_class_5 every grid cell counts.
    """
    grid = cells[(cells["arm"] == "grid") & (cells["model"] == model)
                 & (cells["budget"] == budget) & (cells["seed"] == 0)]
    if budget == "fraction_1.0":
        grid = grid[grid["experiment"].isin(FULL_DATA_GRID_EXPERIMENTS)]
    if grid.empty:
        return None
    best = grid.groupby("dataset", as_index=False)["accuracy"].max()
    ref = refs[(refs["budget"] == budget) & (refs["seed"] == 0)][["dataset", "best_free"]]
    best = best.merge(ref, on="dataset", how="inner")
    if best.empty:
        return None
    best["delta"] = best["accuracy"] - best["best_free"]
    return best


def add_statistics(book: NumberBook, cells: pd.DataFrame, refs: pd.DataFrame,
                   info: dict) -> None:
    """Paired tests, bootstrap CIs and Holm adjustment (PI ruling R3)."""
    stats: dict = {"full_refs": {}, "ladder": {}, "fm_minirocket": {}, "ft_scratch": {},
                   "probe_rand": {}, "best_fm": {}, "oracle": info.get("oracle_all", {})}

    fm = best_fm_cells(cells, refs)
    raw = {}
    for budget in BUDGETS:
        sub = fm[fm["budget"] == budget] if not fm.empty else fm
        diffs = sub["delta"] if not sub.empty else pd.Series(dtype=float)
        if len(diffs) == 0:
            continue
        low, high = bootstrap_ci(diffs)
        raw[budget] = wilcoxon_p(diffs)
        stats["best_fm"][budget] = {
            "mean": float(diffs.mean()), "ci_low": low, "ci_high": high,
            "p_raw": raw[budget], "n": int(len(diffs))}
    adjusted = holm_adjust(raw)
    for budget, entry in stats["best_fm"].items():
        name = f"BestFmStat{BUDGET_MACRO[budget]}"
        reason = f"no paired best-FM cells at {budget}"
        book.delta(name + "Mean", entry["mean"], reason)
        book.delta(name + "CiLo", entry["ci_low"], reason)
        book.delta(name + "CiHi", entry["ci_high"], reason)
        book.pvalue(name + "P", adjusted.get(budget), reason)
        entry["p"] = adjusted.get(budget)

    raw = {}
    for model in ALL_MODELS:
        for budget in BUDGETS:
            for ref in REF_ARMS:
                diffs = arm_reference_deltas(cells, "full", model, budget, ref)
                if len(diffs) == 0:
                    continue
                low, high = bootstrap_ci(diffs)
                raw[(model, budget, ref)] = wilcoxon_p(diffs)
                stats["full_refs"][(model, budget, ref)] = {
                    "mean": float(diffs.mean()), "ci_low": low, "ci_high": high,
                    "p_raw": raw[(model, budget, ref)], "n": int(len(diffs))}
    adjusted = holm_adjust(raw)
    for key, entry in stats["full_refs"].items():
        model, budget, ref = key
        name = f"FullStat{MODEL_MACRO[model]}{BUDGET_MACRO[budget]}{REF_MACRO[ref]}"
        reason = f"no paired full/{ref} cells for {model} at {budget}"
        book.delta(name + "Mean", entry["mean"], reason)
        book.delta(name + "CiLo", entry["ci_low"], reason)
        book.delta(name + "CiHi", entry["ci_high"], reason)
        book.pvalue(name + "P", adjusted.get(key), reason)
        entry["p"] = adjusted.get(key)

    raw = {}
    if minirocket_present(cells):
        for left, right in LADDER_PAIRS:
            for budget in BUDGETS:
                diffs = arm_reference_deltas(cells, left, None, budget, right)
                if len(diffs) == 0:
                    continue
                low, high = bootstrap_ci(diffs)
                raw[(left, right, budget)] = wilcoxon_p(diffs)
                stats["ladder"][(left, right, budget)] = {
                    "mean": float(diffs.mean()), "ci_low": low, "ci_high": high,
                    "p_raw": raw[(left, right, budget)], "n": int(len(diffs))}
    adjusted = holm_adjust(raw)
    for key, entry in stats["ladder"].items():
        left, right, budget = key
        name = f"Ladder{REF_MACRO[left]}{BUDGET_MACRO[budget]}{REF_MACRO[right]}"
        reason = f"no paired {left}/{right} cells at {budget}"
        book.delta(name + "Mean", entry["mean"], reason)
        book.delta(name + "CiLo", entry["ci_low"], reason)
        book.delta(name + "CiHi", entry["ci_high"], reason)
        book.pvalue(name + "P", adjusted.get(key), reason)
        entry["p"] = adjusted.get(key)

    # FM full fine-tune minus MiniRocket + ridge (E4), one family over the 10 model x budget
    # pairs.  Same seed-mean pairing, CI and two-sided test as every other reference comparison;
    # Holm is inside this family only, so `FullStat*` (vs RocketPFN/MR-Hydra) is untouched.
    raw = {}
    if minirocket_present(cells):
        for model in ALL_MODELS:
            for budget in BUDGETS:
                diffs = arm_reference_deltas(cells, "full", model, budget, FM_MINIROCKET_REF)
                if len(diffs) == 0:
                    continue
                low, high = bootstrap_ci(diffs)
                raw[(model, budget)] = wilcoxon_p(diffs)
                stats["fm_minirocket"][(model, budget)] = {
                    "mean": float(diffs.mean()), "ci_low": low, "ci_high": high,
                    "p_raw": raw[(model, budget)], "n": int(len(diffs))}
    adjusted = holm_adjust(raw)
    for key, entry in stats["fm_minirocket"].items():
        model, budget = key
        name = fm_minirocket_stem(model, budget)
        reason = f"no paired full/{FM_MINIROCKET_REF} cells for {model} at {budget}"
        book.delta(name + "Mean", entry["mean"], reason)
        book.delta(name + "CiLo", entry["ci_low"], reason)
        book.delta(name + "CiHi", entry["ci_high"], reason)
        book.pvalue(name + "P", adjusted.get(key), reason)
        entry["p"] = adjusted.get(key)

    raw = {}
    for model in BASE_MODELS:
        for budget in BUDGETS:
            diffs = paired_delta(dataset_seed_mean(cells, "full", model, budget),
                                 dataset_seed_mean(cells, "scratch", model, budget))
            if len(diffs) == 0:
                continue
            low, high = bootstrap_ci(diffs)
            raw[(model, budget)] = wilcoxon_p(diffs, alternative="greater")
            stats["ft_scratch"][(model, budget)] = {
                "mean": float(diffs.mean()), "ci_low": low, "ci_high": high,
                "p_raw": raw[(model, budget)], "n": int(len(diffs))}
    adjusted = holm_adjust(raw)
    for key, entry in stats["ft_scratch"].items():
        model, budget = key
        name = f"FtScratch{MODEL_MACRO[model]}{BUDGET_MACRO[budget]}"
        reason = f"no paired full/scratch cells for {model} at {budget}"
        book.delta(name + "Mean", entry["mean"], reason)
        book.delta(name + "CiLo", entry["ci_low"], reason)
        book.delta(name + "CiHi", entry["ci_high"], reason)
        book.pvalue(name + "P", adjusted.get(key), reason)
        entry["p"] = adjusted.get(key)

    raw = {}
    for model in ALL_MODELS:
        for budget in BUDGETS:
            diffs = probe_gain_series(cells, model, budget)
            if len(diffs) == 0:
                continue
            low, high = bootstrap_ci(diffs)
            raw[(model, budget)] = wilcoxon_p(diffs, alternative="greater")
            stats["probe_rand"][(model, budget)] = {
                "mean": float(diffs.mean()), "ci_low": low, "ci_high": high,
                "p_raw": raw[(model, budget)], "n": int(len(diffs))}
    adjusted = holm_adjust(raw)
    for key, entry in stats["probe_rand"].items():
        model, budget = key
        name = f"ProbeRand{MODEL_MACRO[model]}{BUDGET_MACRO[budget]}"
        reason = f"no paired probe/probe_random cells for {model} at {budget}"
        book.delta(name + "Mean", entry["mean"], reason)
        book.delta(name + "CiLo", entry["ci_low"], reason)
        book.delta(name + "CiHi", entry["ci_high"], reason)
        book.pvalue(name + "P", adjusted.get(key), reason)
        entry["p"] = adjusted.get(key)

    for (model, budget), entry in sorted(stats["oracle"].items()):
        name = f"Oracle{MODEL_MACRO[model]}{BUDGET_MACRO[budget]}"
        reason = f"no grid cells for {model} at {budget}"
        book.delta(name + "Mean", entry["mean_delta"], reason)
        book.delta(name + "CiLo", entry["ci_low"], reason)
        book.delta(name + "CiHi", entry["ci_high"], reason)
        book.count(name + "Wins", entry["wins"], reason)
        book.count(name + "Ties", entry["ties"], reason)
        book.count(name + "Losses", entry["losses"], reason)
        book.count(name + "Ndatasets", entry["n_datasets"], reason)

    # Critical-difference block: one average rank per method and budget (1 = most accurate,
    # ties averaged), the Friedman p, and the Nemenyi CD.  The single \numCdValue macro carries
    # the full-data CD; the per-budget values are also registered when panels exist.
    info["cd"] = {}
    for budget in BUDGETS:
        panel = _cd_panel(cells, budget)
        info["cd"][budget] = panel
        suffix = BUDGET_MACRO[budget]
        reason = f"no complete critical-difference block at {budget}"
        book.pvalue(f"FriedmanP{suffix}", panel["p"] if panel else None, reason)
        rank_by_label = ({label: float(value) for label, value
                          in zip(panel["labels"], panel["average_ranks"])} if panel else {})
        for label, macro, _model, _arm in CD_METHODS:
            value = rank_by_label.get(label)
            if panel and value is None:
                this_reason = f"no {label} cells at {budget}"
            else:
                this_reason = reason
            book.add(f"Rank{macro}{suffix}", RANK_FMT.format(value) if value is not None
                     else _missing(this_reason), this_reason)
        book.add(f"CdValue{suffix}", CD_FMT.format(panel["cd"]) if panel
                 else _missing(reason), reason)
    full_panel = info["cd"].get("fraction_1.0")
    if full_panel:
        book.add("CdValue", CD_FMT.format(full_panel["cd"]))
    else:
        book.add("CdValue", "--", "no full-data critical-difference block")

    info["stats"] = stats


@functools.lru_cache(maxsize=1)
def _equivalence_module():
    """Import ``scripts/paper/equivalence.py`` (same directory) once, lazily.

    Lazy because that module imports this one back by path (for ``holm_adjust`` and the shared
    per-dataset definitions); a module-level import here would close the loop at import time.
    """
    path = Path(__file__).with_name("equivalence.py")
    spec = importlib.util.spec_from_file_location("paper_equivalence", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def equivalence_stem(key: str) -> str:
    """Letters-only macro stem for one comparison key of the equivalence report.

    Derived from the existing label maps, in the style of ``FullStat*``/``BestFmStat*``::
        parity_fraction_1.0        -> BestFmFull
        parity_per_class_5         -> BestFmFive
        mantis_full_rocketpfn      -> MantisFullRocketpfn
        probe_gain_unishape        -> UnishapeProbeFull
        ladder_minirocket_ridge_mr_hydra_per_class_5 -> LadderMiniRocketFiveMrhydra
        fm_minirocket_mantisv2_fraction_1.0         -> FmVsMiniMantisFull
    """
    if key.startswith("parity_"):
        return "BestFm" + BUDGET_MACRO[key[len("parity_"):]]
    if key.startswith("mantis_full_"):
        return "MantisFull" + REF_MACRO[key[len("mantis_full_"):]]
    if key.startswith("probe_gain_"):
        return MODEL_MACRO[key[len("probe_gain_"):]] + "ProbeFull"
    if key.startswith("ladder_"):
        for budget in BUDGETS:
            suffix = "_" + budget
            if key.endswith(suffix):
                pair = key[len("ladder_"):-len(suffix)]
                for left, right in LADDER_PAIRS:
                    if pair == f"{left}_{right}":
                        return ("Ladder" + REF_MACRO[left] + BUDGET_MACRO[budget]
                                + REF_MACRO[right])
    if key.startswith("fm_minirocket_"):
        for budget in BUDGETS:
            suffix = "_" + budget
            if key.endswith(suffix):
                model = key[len("fm_minirocket_"):-len(suffix)]
                if model in ALL_MODELS:
                    return fm_minirocket_stem(model, budget)
    raise KeyError(f"unregistered equivalence comparison {key!r}")


def add_equivalence(book: NumberBook, cells: pd.DataFrame, info: dict) -> None:
    """Register the exploratory equivalence (TOST) and power block as macros.

    Nothing is recomputed here: ``scripts/paper/equivalence.py`` returns the per-comparison frame
    (mean difference, 90% interval, both MDEs, and at each margin both TOST versions with their
    Holm-adjusted p and verdict).  One macro family per comparison, in the existing style::

        \\numEquivMde<Stem>                       MDE of the paired t-test
        \\numEquivBootstrapVerdict<Stem>DTwo      bootstrap TOST verdict at 0.02
        \\numEquivBootstrapP<Stem>DTwo            its Holm-adjusted p
        \\numEquivSignedRankVerdict<Stem>DThree   signed-rank TOST verdict at 0.03
        \\numEquivSignedRankP<Stem>DThree         its Holm-adjusted p
        \\numEquivCountBootstrapDTwo              comparisons equivalent at 0.02
        \\numEquivCountSignedRankDTwo
        \\numEquivMdeSmallest / \\numEquivMdeLargest
    """
    module = _equivalence_module()
    frame = module.analyse(module.comparison_rows(cells))
    wide = frame.drop_duplicates("key").set_index("key")
    info["equivalence"] = {"frame": frame, "margins": EQUIV_MARGINS}

    for key in frame["key"].drop_duplicates():
        row = wide.loc[key]
        stem = equivalence_stem(key)
        n = int(row["n_datasets"])
        reason = f"fewer than two paired datasets for the {key} comparison"
        enough = n >= EQUIV_MIN_DATASETS
        book.add(f"EquivMde{stem}",
                 _fmt_effect(row["mde_t"]) if enough else _missing(reason), reason)
        for margin in EQUIV_MARGINS:
            suffix = EQUIV_MARGIN_SUFFIX[margin]
            entry = frame[(frame["key"] == key) & np.isclose(frame["delta"], margin)].iloc[0]
            for label, verdict_column, p_column in (
                    ("Bootstrap", "boot_verdict", "boot_p_holm"),
                    ("SignedRank", "wilcoxon_verdict", "wilcoxon_p_holm")):
                book.add(f"Equiv{label}Verdict{stem}{suffix}",
                         str(entry[verdict_column]) if enough else _missing(reason), reason)
                book.pvalue(f"Equiv{label}P{stem}{suffix}",
                            entry[p_column] if enough else None, reason)

    two = frame[np.isclose(frame["delta"], EQUIV_MARGINS[0])]
    reason = "no equivalence comparisons"
    counts = {
        "bootstrap": int((two["boot_verdict"] == module.VERDICT_EQUIVALENT).sum()),
        "signed_rank": int((two["wilcoxon_verdict"] == module.VERDICT_EQUIVALENT).sum()),
        "comparisons": int(len(two)),
    }
    book.count("EquivCountBootstrapDTwo", counts["bootstrap"], reason)
    book.count("EquivCountSignedRankDTwo", counts["signed_rank"], reason)

    mde_values = pd.to_numeric(wide["mde_t"], errors="coerce").to_numpy(dtype=float)
    mde_values = mde_values[np.isfinite(mde_values)]
    reason = "no finite t-test MDE over the comparisons"
    smallest = float(mde_values.min()) if mde_values.size else None
    largest = float(mde_values.max()) if mde_values.size else None
    book.add("EquivMdeSmallest", _fmt_effect(smallest) if smallest is not None
             else _missing(reason), reason)
    book.add("EquivMdeLargest", _fmt_effect(largest) if largest is not None
             else _missing(reason), reason)
    info["equivalence"].update({"counts": counts, "mde_smallest": smallest,
                                "mde_largest": largest})


def build_numbers(cells: pd.DataFrame, metadata: pd.DataFrame) -> tuple[NumberBook, dict]:
    refs = reference_table(cells)
    book = NumberBook()
    info: dict = {}

    datasets = sorted(str(d) for d in cells["dataset"].dropna().unique())
    seeds = sorted({int(s) for s in _sel(cells, kind="pilot")["seed"].dropna().unique()})
    book.count("NDatasets", len(datasets), "no dataset cells")
    book.count("NSeeds", len(seeds), "no pilot seeds")
    book.count("NModels", len(ALL_MODELS), "no models")

    full = _sel(cells, arm="full")
    info["full_delta"] = {}
    for model in ALL_MODELS:
        for budget in BUDGETS:
            for ref in REF_ARMS:
                name = f"FullDelta{MODEL_MACRO[model]}{BUDGET_MACRO[budget]}{REF_MACRO[ref]}"
                diffs = arm_reference_deltas(cells, "full", model, budget, ref)
                value = float(diffs.mean()) if len(diffs) else None
                book.delta(name, value, f"no full fine-tune cells for {model} at {budget}")
                info["full_delta"][(model, budget, ref)] = {
                    "mean_delta": value,
                    "n_datasets": int(len(diffs)),
                }

    fm = best_fm_cells(cells, refs)
    info["wtl"] = {}
    for budget in BUDGETS:
        sub = fm[fm["budget"] == budget] if not fm.empty else fm
        per_ds = sub.set_index("dataset")["delta"] if not sub.empty else pd.Series(dtype=float)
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

    # One probe-gain definition everywhere: seed means first, then pair by dataset.  The
    # \numProbeRand* macros (add_statistics) and tab_pretrain both use probe_gain_series.
    info["probe_gain"] = {
        "pairs": sum(len(probe_gain_series(cells, model, budget))
                     for model in ALL_MODELS for budget in BUDGETS),
        "models": [model for model in ALL_MODELS
                   if any(len(probe_gain_series(cells, model, budget)) for budget in BUDGETS)],
    }

    random_mr_series_by_key = {(model, budget): random_mr_series(cells, model, budget)
                               for model in ALL_MODELS for budget in BUDGETS}
    for (model, budget), series in sorted(random_mr_series_by_key.items()):
        book.delta(f"RandomProbeMinusMrhydra{MODEL_MACRO[model]}{BUDGET_MACRO[budget]}",
                   float(series.mean()) if len(series) else None,
                   f"no paired probe_random/mr_hydra cells for {model} at {budget}")
    random_mr_all = [series for series in random_mr_series_by_key.values() if len(series)]
    random_mr_all = (pd.concat(random_mr_all, ignore_index=True) if random_mr_all
                     else pd.Series(dtype=float))
    book.delta("RandomProbeMinusMrhydraMean",
               float(random_mr_all.mean()) if len(random_mr_all) else None,
               "no paired probe_random/mr_hydra cells")
    info["random_probe_mr"] = {"pairs": int(len(random_mr_all))}

    info["oracle_all"] = {}
    for model in ALL_MODELS:
        for budget in BUDGETS:
            table = oracle_table(cells, refs, model, budget)
            if table is None:
                continue
            counts = wtl_counts(table["delta"])
            low, high = bootstrap_ci(table["delta"])
            info["oracle_all"][(model, budget)] = {
                "n_datasets": counts["n"],
                "mean_delta": float(table["delta"].mean()),
                "ci_low": low, "ci_high": high,
                "wins": counts["wins"], "ties": counts["ties"], "losses": counts["losses"],
            }
    legacy = info["oracle_all"].get(("mantisv2", "fraction_1.0"))
    info["oracle"] = legacy
    if legacy:
        book.delta("OracleDeltaMean", legacy["mean_delta"], "no grid cells")
        book.count("OracleWins", legacy["wins"], "no grid cells")
        book.count("OracleTies", legacy["ties"], "no grid cells")
        book.count("OracleLosses", legacy["losses"], "no grid cells")
        book.count("OracleNdatasets", legacy["n_datasets"], "no grid cells")

    gpu_hours = {}
    unmeasured = False
    for arm in GPU_COST_ARMS:
        sub = _sel(cells, arm=arm)
        gpu = sub[sub["gpu_model"].notna() | (sub["device"] == "cuda")]
        if gpu.empty:
            value = None
        elif gpu["wall_s"].isna().any():
            value = None
            unmeasured = True
        else:
            value = float(gpu["wall_s"].sum()) / 3600.0
        gpu_hours[arm] = value
        book.hours(f"GpuHours{''.join(part.capitalize() for part in arm.split('_'))}",
                   value, f"no measured GPU wall time for {arm}")
    total = (None if unmeasured
             else float(sum(value for value in gpu_hours.values() if value is not None)))
    book.hours("GpuHoursTotal", total, "unmeasured wall time")
    info["gpu_hours"] = gpu_hours
    info["gpu_total"] = total

    derived = _sel(cells, arm=DERIVED_GPU_ARM)
    derived_hours = (None if derived.empty or derived["wall_s"].isna().any()
                     else float(derived["wall_s"].sum()) / 3600.0)
    book.hours("GpuHoursFtTabpfn", derived_hours, "no measured wall time for ft_tabpfn")
    info["derived_gpu_hours"] = derived_hours

    # CPU core-hours are defined only for the CPU-only arms (MR-Hydra, MiniRocket + ridge).
    # RocketPFN runs on the GPU and is reported in GPU-hours above.
    info["cpu_hours"] = {}
    for arm in CPU_COST_ARMS:
        sub = _sel(cells, arm=arm)
        if sub.empty or sub["cpu_cores"].isna().any() or sub["wall_s"].isna().any():
            value = None
        else:
            value = float((sub["cpu_cores"] * sub["wall_s"]).sum()) / 3600.0
        info["cpu_hours"][arm] = value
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
        pvalue = spearman_pvalue(xs[keep], ys[keep])
        book.delta(f"SpearmanBestFmNTrain{BUDGET_MACRO[budget]}", rho,
                   f"no n_train values for {budget}")
        book.pvalue(f"SpearmanBestFmNTrain{BUDGET_MACRO[budget]}P", pvalue,
                    f"no n_train values for {budget}")

    add_statistics(book, cells, refs, info)
    add_equivalence(book, cells, info)

    return book, info


# ---------------------------------------------------------------- tables

def table_main(cells: pd.DataFrame) -> str:
    models = main_models(cells)
    rows = [(model, arm) for model in models for arm in MAIN_ARMS]
    rows += [("none", arm) for arm in table_free_arms(cells)]

    # Delta is the same seed-mean pairing as the FullDelta/FullStat macros; accuracy is the
    # arm's own seed mean.  Both are reported on the common dataset block of every row.
    deltas = {(model, arm, budget): arm_reference_deltas(cells, arm, model, budget, "rocketpfn")
              for budget in BUDGETS for model, arm in rows}
    values: dict[tuple, dict] = {}
    n_datasets = {}
    for budget in BUDGETS:
        active = [(model, arm) for model, arm in rows
                  if len(deltas[(model, arm, budget)])]
        common = (set.intersection(*[set(deltas[(model, arm, budget)].index)
                                     for model, arm in active]) if active else set())
        n_datasets[budget] = len(common)
        for model, arm in rows:
            sub = _sel(cells, arm=arm, budget=budget, model=model)
            sub = sub[sub["dataset"].isin(common)]
            diffs = deltas[(model, arm, budget)].reindex(sorted(common)).dropna()
            values[(model, arm, budget)] = {
                "accuracy": _dataset_mean(sub, "accuracy"),
                "delta": float(diffs.mean()) if len(diffs) else None,
            }

    lines = [
        "% Generated by scripts/paper/make_assets.py -- do not edit by hand.",
        # Placed right after its appendix heading: [h] first, then top/bottom/float page.
        "\\begin{table}[!htbp]",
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
    model_groups = {model: True for model in models}
    for model in models:
        if model_groups.get(model):
            lines.append(f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{MODEL_LABEL[model]}}}}} \\\\")
        for arm in MAIN_ARMS:
            cells_row = []
            for budget in BUDGETS:
                entry = values[(model, arm, budget)]
                acc = ACC_FMT.format(entry["accuracy"]) if entry["accuracy"] is not None else "--"
                delta = fmt_delta(entry["delta"])
                cells_row += [acc, delta]
            lines.append(f"{ARM_LABEL[arm]} & " + " & ".join(cells_row) + " \\\\")
        if model != models[-1]:
            lines.append("\\midrule")
    lines.append("\\midrule")
    lines.append("\\multicolumn{5}{@{}l}{\\emph{Training-free}} \\\\")
    for arm in table_free_arms(cells):
        cells_row = []
        for budget in BUDGETS:
            entry = values[("none", arm, budget)]
            acc = ACC_FMT.format(entry["accuracy"]) if entry["accuracy"] is not None else "--"
            delta = fmt_delta(entry["delta"])
            cells_row += [acc, delta]
        lines.append(f"{REF_LABEL[arm]} & " + " & ".join(cells_row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    # One appendix table per page: end the page here so the next appendix section heading
    # starts a fresh page and its own table prints directly below that heading.
    lines.append("\\clearpage")
    return "\n".join(lines) + "\n"


def table_pretrain(cells: pd.DataFrame) -> str:
    full = cells[cells["arm"] == "full"][["model", "dataset", "budget", "seed", "accuracy"]]
    scratch = cells[cells["arm"] == "scratch"][["model", "dataset", "budget", "seed",
                                                "accuracy"]]
    budget = "fraction_1.0"

    def _pair(left, right, name_l, name_r):
        merged = left.merge(right, on=["model", "dataset", "budget", "seed"], how="inner",
                            suffixes=(name_l, name_r))
        merged["delta"] = merged[f"accuracy{name_l}"] - merged[f"accuracy{name_r}"]
        return merged[merged["budget"] == budget]

    ft_pair = _pair(full, scratch, "_full", "_scratch")
    # Models without a scratch arm still have a full fine-tune cell: report it alone.
    ft_only = full[(full["budget"] == budget)
                   & ~full["model"].isin(ft_pair["model"].unique())]

    def _mean(frame, column, model):
        sub = frame[frame["model"] == model]
        per_ds = per_dataset_mean(sub, column)
        return float(per_ds.mean()) if len(per_ds) else None

    def _probe_row(model):
        """Probe cells under the one seed-mean pairing (probe_gain_series)."""
        gains = probe_gain_series(cells, model, budget)
        index = gains.index
        pre = dataset_seed_mean(cells, "probe", model, budget).reindex(index)
        rand = dataset_seed_mean(cells, "probe_random", model, budget).reindex(index)
        return (float(pre.mean()) if len(index) else None,
                float(rand.mean()) if len(index) else None,
                float(gains.mean()) if len(index) else None)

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
        pre, rnd, p_gain = _probe_row(model)
        ft = _mean(ft_pair, "accuracy_full", model)
        sc = _mean(ft_pair, "accuracy_scratch", model)
        f_gain = _mean(ft_pair, "delta", model)
        if ft is None:
            ft = _mean(ft_only, "accuracy", model)
        row = [MODEL_LABEL[model]]
        row.append(ACC_FMT.format(pre) if pre is not None else "--")
        row.append(ACC_FMT.format(rnd) if rnd is not None else "--")
        row.append(fmt_delta(p_gain))
        row.append(ACC_FMT.format(ft) if ft is not None else "--")
        row.append(ACC_FMT.format(sc) if sc is not None else "--")
        row.append(fmt_delta(f_gain))
        lines.append(" & ".join(row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines) + "\n"


def _delta_ci(entry: dict | None, key: str = "mean") -> str:
    if not entry:
        return "--"
    mean = entry.get(key)
    low, high = entry.get("ci_low"), entry.get("ci_high")
    if mean is None:
        return "--"
    if low is None or high is None:
        return fmt_delta(mean)
    return f"{fmt_delta(mean)} [{fmt_delta(low)}, {fmt_delta(high)}]"


def table_stats_full(info: dict) -> str:
    """Paired-test summary: full fine-tuning against the two training-free references."""
    stats = info.get("stats", {})
    lines = [
        "% Generated by scripts/paper/make_assets.py -- do not edit by hand.",
        "% Mean per-dataset differences (seeds averaged first), percentile bootstrap 95% CI",
        "% (10000 resamples over datasets), paired Wilcoxon signed-rank p (Holm-adjusted).",
        "",
        "\\begin{table}[t]",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\caption{Full fine-tuning against the two stronger training-free baselines, RocketPFN "
        "and MR-Hydra. $\\Delta$ is the mean "
        "per-dataset accuracy difference (95\\% bootstrap CI over datasets); $p$ is the paired "
        "two-sided Wilcoxon signed-rank test, Holm-adjusted over the 5 models $\\times$ 2 "
        "references $\\times$ 2 budgets family.}",
        "\\label{tab:stats-full}",
        "\\begin{tabular}{@{}llrrrr@{}}",
        "\\toprule",
        " & & \\multicolumn{2}{c}{vs RocketPFN} & \\multicolumn{2}{c}{vs MR-Hydra} \\\\",
        "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}",
        "Model & Budget & $\\Delta$ [95\\% CI] & $p$ & $\\Delta$ [95\\% CI] & $p$ \\\\",
        "\\midrule",
    ]
    for model in ALL_MODELS:
        for budget in BUDGETS:
            rocket = stats.get("full_refs", {}).get((model, budget, "rocketpfn"))
            hydra = stats.get("full_refs", {}).get((model, budget, "mr_hydra"))
            lines.append(" & ".join([
                MODEL_LABEL[model], BUDGET_LABEL[budget],
                _delta_ci(rocket), fmt_p(rocket.get("p")) if rocket else "--",
                _delta_ci(hydra), fmt_p(hydra.get("p")) if hydra else "--",
            ]) + " \\\\")
        if model != ALL_MODELS[-1]:
            lines.append("\\midrule")
    lines += [
        "\\bottomrule", "\\end{tabular}", "\\end{table}",
    ]
    return "\n".join(lines) + "\n"


def table_stats_bestfm(info: dict) -> str:
    """Paired test: best fine-tuned arm vs best training-free baseline."""
    stats = info.get("stats", {})
    lines = [
        "% Generated by scripts/paper/make_assets.py -- do not edit by hand.",
        "% Mean per-dataset differences (seeds averaged first), percentile bootstrap 95% CI",
        "% (10000 resamples over datasets), paired Wilcoxon signed-rank p (Holm-adjusted).",
        "",
        "\\begin{table}[t]",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\caption{Best fine-tuned arm vs best training-free baseline, with the same definition "
        "as the W/T/L counts (each candidate scored by its seed mean, then the maximum over "
        "full/LoRA/FT-TabPFN and all five models). $p$ is the paired two-sided Wilcoxon "
        "signed-rank test, Holm-adjusted over the two budgets.}",
        "\\label{tab:stats-bestfm}",
        "\\begin{tabular}{@{}lrrr@{}}",
        "\\toprule",
        "Budget & $\\Delta$ [95\\% CI] & $p$ & $n$ \\\\",
        "\\midrule",
    ]
    for budget in BUDGETS:
        entry = stats.get("best_fm", {}).get(budget)
        lines.append(" & ".join([
            BUDGET_LABEL[budget], _delta_ci(entry),
            fmt_p(entry.get("p")) if entry else "--",
            str(entry["n"]) if entry else "--",
        ]) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines) + "\n"


def table_stats_pretrain(info: dict) -> str:
    """Paired tests: full fine-tune minus scratch and pretrained probe minus random probe."""
    stats = info.get("stats", {})
    lines = [
        "% Generated by scripts/paper/make_assets.py -- do not edit by hand.",
        "% Mean per-dataset differences (seeds averaged first), percentile bootstrap 95% CI",
        "% (10000 resamples over datasets), one-sided paired Wilcoxon signed-rank p (Holm).",
        "",
        "\\begin{table}[t]",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\caption{Pretraining effect. ``FT $-$ scratch'' is full fine-tuning minus the same "
        "architecture trained from scratch (three base models); ``probe $-$ random'' is the "
        "pretrained linear probe minus the random-initialised probe (five models). $\\Delta$ is "
        "the mean per-dataset difference with a 95\\% bootstrap CI; $p$ is the one-sided paired "
        "Wilcoxon signed-rank test (greater), Holm-adjusted within each family.}",
        "\\label{tab:stats-pretrain}",
        "\\begin{tabular}{@{}llrr@{}}",
        "\\toprule",
        "Model & Budget & $\\Delta$ [95\\% CI] & $p$ \\\\",
        "\\midrule",
        "\\multicolumn{4}{@{}l}{\\emph{Full fine-tune $-$ scratch}} \\\\",
    ]
    for model in BASE_MODELS:
        for budget in BUDGETS:
            entry = stats.get("ft_scratch", {}).get((model, budget))
            lines.append(" & ".join([MODEL_LABEL[model], BUDGET_LABEL[budget],
                                     _delta_ci(entry),
                                     fmt_p(entry.get("p")) if entry else "--"]) + " \\\\")
    lines.append("\\midrule")
    lines.append("\\multicolumn{4}{@{}l}{\\emph{Pretrained probe $-$ random probe}} \\\\")
    for model in ALL_MODELS:
        for budget in BUDGETS:
            entry = stats.get("probe_rand", {}).get((model, budget))
            lines.append(" & ".join([MODEL_LABEL[model], BUDGET_LABEL[budget],
                                     _delta_ci(entry),
                                     fmt_p(entry.get("p")) if entry else "--"]) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines) + "\n"


def table_minirocket_pairs(info: dict) -> str:
    """Paired test: each model's full fine-tune arm vs MiniRocket + ridge (E4), both budgets."""
    stats = info.get("stats", {})
    lines = [
        "% Generated by scripts/paper/make_assets.py -- do not edit by hand.",
        "% Mean per-dataset differences (seeds averaged first), percentile bootstrap 95% CI",
        "% (10000 resamples over datasets), paired two-sided Wilcoxon signed-rank p",
        "% (Holm-adjusted over the 5 models x 2 budgets family).",
        "",
        "\\begin{table}[t]",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\caption{Full fine-tune of each model against MiniRocket + ridge. $\\Delta$ is the mean "
        "per-dataset accuracy difference (95\\% bootstrap CI over datasets), positive when "
        "fine-tuning is more accurate; $p$ is the paired two-sided Wilcoxon signed-rank test, "
        "Holm-adjusted over the 5 models $\\times$ 2 budgets family.}",
        "\\label{tab:minirocket-pairs}",
        "\\begin{tabular}{@{}lrrrr@{}}",
        "\\toprule",
        " & \\multicolumn{2}{c}{5 per class} & \\multicolumn{2}{c}{Full data} \\\\",
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
        "Model & $\\Delta$ [95\\% CI] & $p$ & $\\Delta$ [95\\% CI] & $p$ \\\\",
        "\\midrule",
    ]
    for model in ALL_MODELS:
        row = [MODEL_LABEL[model]]
        for budget in BUDGETS:
            entry = stats.get("fm_minirocket", {}).get((model, budget))
            row += [_delta_ci(entry), fmt_p(entry.get("p")) if entry else "--"]
        lines.append(" & ".join(row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines) + "\n"


def table_oracle(stats: dict) -> str:
    """Compact oracle table: one row per model, one (delta [CI], W/T/L) block per budget."""
    oracle = stats.get("oracle", {})
    lines = [
        "% Generated by scripts/paper/make_assets.py -- do not edit by hand.",
        "% Oracle = best of the six full-data grid configs on the held-out split (seed 0) minus the",
        "% seed-0 best training-free arm; at full data only settings trained on 100% of the training",
        "% pool count, never the settings trained on an inner 80% of it.",
        "% Percentile bootstrap 95% CI over datasets; W/T/L tie band +/-0.01.",
        "\\begin{table}[t]",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\caption{Oracle: the best of six learning-rate and training-length grid settings chosen "
        "on the held-out split itself (seed 0), minus the seed-0 best training-free arm. At full "
        "data only settings trained on 100\\% of the training pool enter, never the settings "
        "trained on an inner 80\\% of it. $\\Delta$ "
        "is the mean per-dataset accuracy difference with a 95\\% bootstrap CI; W/T/L counts "
        "datasets with $\\Delta>0.01$, $|\\Delta|\\le0.01$, $\\Delta<-0.01$. ``--'' marks a model "
        "and budget without grid cells.}",
        "\\label{tab:oracle}",
        "\\begin{tabular}{@{}lrrrr@{}}",
        "\\toprule",
        " & \\multicolumn{2}{c}{5 per class} & \\multicolumn{2}{c}{Full data} \\\\",
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
        "Model & $\\Delta$ [95\\% CI] & W/T/L & $\\Delta$ [95\\% CI] & W/T/L \\\\",
        "\\midrule",
    ]
    for model in ALL_MODELS:
        row = [MODEL_LABEL[model]]
        for budget in BUDGETS:
            entry = oracle.get((model, budget))
            if not entry:
                row += ["--", "--"]
                continue
            row.append(_delta_ci(entry, "mean_delta"))
            row.append(f"{entry['wins']}/{entry['ties']}/{entry['losses']}")
        lines.append(" & ".join(row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines) + "\n"


def _verdict_cell(verdict: str | None, pvalue: float | None) -> str:
    """A TOST verdict and its Holm-adjusted p, as one table cell."""
    if verdict is None:
        return "--"
    return f"{EQUIV_VERDICT_CELL.get(verdict, verdict)} ({fmt_p(pvalue)})"


def table_equiv(info: dict) -> str:
    """Equivalence (TOST) and power, one row per comparison (numbers from equivalence.py)."""
    block = info.get("equivalence") or {}
    frame = block.get("frame")
    frame = frame if frame is not None else pd.DataFrame()
    margins = block.get("margins", EQUIV_MARGINS)
    wide = frame.drop_duplicates("key") if not frame.empty else frame
    n_datasets = int(wide["n_datasets"].max()) if not wide.empty else 0
    family_sizes = (wide.groupby("family", observed=True).size().to_dict()
                    if not wide.empty and "family" in wide.columns else {})
    family_text = "; ".join(
        f"{EQUIV_FAMILY_CAPTION.get(str(family), str(family))} ({count})"
        for family, count in family_sizes.items()) or "one comparison family"
    lines = [
        "% Generated by scripts/paper/make_assets.py -- do not edit by hand.",
        "% Equivalence (TOST) and power, computed by scripts/paper/equivalence.py and imported.",
        "% Per-dataset differences (seeds averaged first), 90% percentile bootstrap interval,",
        "% TOST at margins 0.02 and 0.03 by bootstrap and by paired Wilcoxon signed-rank.",
        "",
        # Placed right after its appendix heading: [h] first, then top/bottom/float page.
        "\\begin{table}[!htbp]",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\caption{Exploratory equivalence (TOST) and power. $\\Delta$ is the mean per-dataset "
        "accuracy difference with its 90\\% percentile-bootstrap interval over "
        f"$n={n_datasets}$ datasets; MDE is the minimum detectable effect of the paired $t$-test "
        "at 80\\% power, $\\alpha=0.05$. Every comparison is tested at margins "
        "$\\delta=0.02$ and $\\delta=0.03$ by two versions: \\emph{boot} is the "
        "percentile-bootstrap TOST (interval and matching tail fractions, a test about the "
        "mean) and \\emph{SR} the Wilcoxon signed-rank TOST (a test about the median shift). "
        "Within each margin, Holm is applied inside each comparison family separately; family "
        f"sizes in brackets: {family_text}. Cells give the verdict with its Holm-adjusted $p$: "
        "\\emph{equiv.} = $p<0.05$, "
        "\\emph{not equiv.} = the interval lies entirely outside $[-\\delta,+\\delta]$, "
        "\\emph{inconcl.} = neither. All values are exploratory (held-out 30\\% of TRAIN).}",
        "\\label{tab:equiv}",
        # Scale the tabular down to the text width; no cell content, number or column order
        # changes (the table is wider than \\linewidth at \\scriptsize).
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{@{}lrrrrrr@{}}",
        "\\toprule",
        " & & & \\multicolumn{2}{c}{$\\delta=0.02$} & \\multicolumn{2}{c}{$\\delta=0.03$} \\\\",
        "\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
        "Comparison & $\\Delta$ [90\\% CI] & MDE & boot & SR & boot & SR \\\\",
        "\\midrule",
    ]
    by_key = ({row["key"]: row for _, row in wide.iterrows()} if not wide.empty else {})
    for key, row in by_key.items():
        cells_row = [str(row["comparison"]),
                     _delta_ci({"mean": row["mean_diff"], "ci_low": row["ci90_low"],
                                "ci_high": row["ci90_high"]}),
                     _fmt_effect(row["mde_t"])]
        enough = int(row["n_datasets"]) >= EQUIV_MIN_DATASETS
        for margin in margins:
            entry = frame[(frame["key"] == key) & np.isclose(frame["delta"], margin)]
            entry = entry.iloc[0] if len(entry) else None
            for verdict_column, p_column in (("boot_verdict", "boot_p_holm"),
                                             ("wilcoxon_verdict", "wilcoxon_p_holm")):
                cells_row.append(_verdict_cell(entry[verdict_column], entry[p_column])
                                 if entry is not None and enough else "--")
        lines.append(" & ".join(cells_row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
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
    return {"n_datasets": {budget: int(len(series[budget])) for budget in BUDGETS},
            "mean_delta": {budget: float(series[budget].mean()) for budget in BUDGETS}}


def figure_cost(cells: pd.DataFrame, path: Path) -> dict:
    budget = "fraction_1.0"
    # GPU-hours only: MR-Hydra is CPU-only and FT-TabPFN is a derived component of its parent
    # full run, so neither belongs on this axis (PI ruling R2).
    arms = ["probe", "head", "lora", "full", "scratch", "rocketpfn"]
    sub = cells[(cells["budget"] == budget) & cells["arm"].isin(arms)]
    points = []
    for model in list(ALL_MODELS) + ["none"]:
        for arm in arms:
            part = sub[(sub["model"] == model) & (sub["arm"] == arm)]
            part = part[part["gpu_model"].notna() | (part["device"] == "cuda")]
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


def _cd_panel(cells: pd.DataFrame, budget: str) -> dict | None:
    methods = list(CD_METHODS)
    series = {}
    for label, _macro, model, arm in methods:
        values = dataset_seed_mean(cells, arm, model, budget)
        if len(values):
            series[label] = values
    if len(series) < 3:
        return None
    common = sorted(set.intersection(*[set(values.index) for values in series.values()]))
    if len(common) < 3:
        return None
    labels = list(series)
    matrix = np.array([[float(series[label].loc[dataset]) for label in labels]
                       for dataset in common])
    # Rank 1 = most accurate on the dataset; ties get the average rank (scipy default).
    ranks = np.apply_along_axis(lambda row: rankdata(-row), 1, matrix)
    k, n = len(labels), len(common)
    q = float(studentized_range.ppf(1.0 - ALPHA, k, np.inf))
    cd = q / math.sqrt(2.0) * math.sqrt(k * (k + 1) / (6.0 * n))
    pvalue = float(friedmanchisquare(*[matrix[:, j] for j in range(k)]).pvalue)
    return {"labels": labels, "average_ranks": ranks.mean(axis=0), "p": pvalue, "cd": cd,
            "k": k, "n": n}


def _significance_groups(order: list[int], ranks: np.ndarray, cd: float) -> list[tuple[int, int]]:
    groups, start = [], 0
    while start < len(order):
        end = start
        while end + 1 < len(order) and ranks[order[end + 1]] - ranks[order[start]] <= cd:
            end += 1
        if end > start:
            groups.append((start, end))
        start = end + 1 if end > start else start + 1
    return groups


def _draw_cd(ax, panel: dict, title: str) -> None:
    labels, ranks, cd, k = panel["labels"], panel["average_ranks"], panel["cd"], panel["k"]
    order = list(np.argsort(ranks, kind="stable"))
    mid = (1.0 + k) / 2.0
    ax.set_axis_off()
    ax.set_xlim(0.4, k + 1.9)
    ax.plot([0.5, k + 0.5], [0.0, 0.0], color="0.0", linewidth=0.6)
    for rank in range(1, k + 1):
        ax.plot([rank, rank], [0.0, 0.08], color="0.0", linewidth=0.5)
        ax.text(rank, -0.10, str(rank), ha="center", va="top", fontsize=6.0)
    ax.text((0.5 + k + 0.5) / 2.0, -0.42, "average rank", ha="center", va="top", fontsize=6.5)

    for row, index in enumerate(order):
        y = k - row
        ax.plot([ranks[index], ranks[index]], [0.05, y], color="0.65", linewidth=0.5,
                linestyle=(0, (0.8, 1.2)))
        marker = "o"
        if labels[index] == "MR-Hydra":
            marker = "s"
        elif labels[index] == "RocketPFN":
            marker = "^"
        ax.plot([ranks[index]], [y], marker=marker, markersize=3.4, color="0.0",
                linestyle="none")
        to_right = ranks[index] <= mid
        ax.text(ranks[index] + (0.09 if to_right else -0.09), y, labels[index],
                ha="left" if to_right else "right", va="center", fontsize=5.8)

    bar_y = k + 0.55
    ax.plot([0.5, 0.5 + cd], [bar_y, bar_y], color="0.0", linewidth=1.6,
            solid_capstyle="butt")
    ax.text(0.5 + cd / 2.0, bar_y + 0.12, f"CD = {cd:.2f}", ha="center", va="bottom",
            fontsize=5.8)

    groups = _significance_groups(order, ranks, cd)
    for level, (start, end) in enumerate(groups):
        y = -0.75 - 0.26 * level
        ax.plot([ranks[order[start]], ranks[order[end]]], [y, y], color="0.0", linewidth=2.2,
                solid_capstyle="butt")
    ax.set_ylim(-0.75 - 0.26 * max(len(groups) - 1, 0) - 0.25, k + 0.95)
    ax.set_title(title, fontsize=6.5, pad=2)


def figure_cd(cells: pd.DataFrame, path: Path) -> dict:
    """Critical-difference diagrams: full fine-tune per model vs the two free baselines."""
    panels = {budget: _cd_panel(cells, budget) for budget in BUDGETS}
    if not any(panels.values()):
        raise ValueError("no complete blocks for the critical-difference figure")
    plt.rcParams.update(PLOT_RC)
    fig, axes = plt.subplots(2, 1, figsize=(3.25, 4.2))
    info = {}
    for ax, budget in zip(axes, BUDGETS):
        panel = panels[budget]
        if panel is None:
            ax.set_axis_off()
            continue
        title = (f"{BUDGET_LABEL[budget]}: Friedman ${fmt_p_label(panel['p'])}$, "
                 f"CD={panel['cd']:.2f} ($k$={panel['k']}, $N$={panel['n']})")
        _draw_cd(ax, panel, title)
        info[budget] = {"p": panel["p"], "cd": panel["cd"], "k": panel["k"],
                        "n": panel["n"],
                        "ranks": {label: float(rank) for label, rank
                                  in zip(panel["labels"], panel["average_ranks"])}}
    fig.tight_layout(pad=0.3)
    fig.savefig(path, metadata=PDF_METADATA)
    plt.close(fig)
    return info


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


def coverage_lines(cells: pd.DataFrame) -> list[str]:
    """Per-model arm coverage, derived from the cells and grouped by identical arm sets."""
    groups: list[tuple[tuple[str, ...], list[str]]] = []
    for model in ALL_MODELS:
        subset = cells[cells["model"] == model]
        arms = tuple(arm for arm in COVERAGE_ARMS if not subset[subset["arm"] == arm].empty)
        for known, models in groups:
            if known == arms:
                models.append(model)
                break
        else:
            groups.append((arms, [model]))
    lines = []
    for arms, models in groups:
        subset = cells[cells["model"].isin(models)]
        labels = ", ".join(COVERAGE_ARM_LABEL[arm] for arm in arms) or "no arms"
        kinds = sorted({str(kind) for kind in subset["kind"].dropna()})
        budgets = [BUDGET_LABEL[budget] for budget in BUDGETS
                   if not subset[subset["budget"] == budget].empty]
        notes = []
        if kinds:
            notes.append("kinds: " + ", ".join(kinds))
        if len(budgets) == len(BUDGETS):
            notes.append("both budgets")
        elif budgets:
            notes.append("budget: " + ", ".join(budgets))
        suffix = f" ({'; '.join(notes)})" if notes else ""
        lines.append(f"  - {', '.join(models)}: {labels}{suffix}.")
    return lines


def missing_cells(cells: pd.DataFrame) -> list[dict]:
    """Data cells behind a paper table that are absent after dedup (failed/OOM, never imputed)."""
    datasets = sorted(str(d) for d in cells["dataset"].dropna().unique())
    expected = set(datasets)
    main_rows = {(model, arm) for model in main_models(cells) for arm in MAIN_ARMS}
    main_rows |= {("none", arm) for arm in table_free_arms(cells)}
    stats_rows = {(model, "full") for model in ALL_MODELS}
    pretrain_rows = ({(model, "probe") for model in ALL_MODELS}
                     | {(model, "probe_random") for model in ALL_MODELS}
                     | {(model, "full") for model in ALL_MODELS}
                     | {(model, "scratch") for model in BASE_MODELS})
    rows = sorted(main_rows | stats_rows | pretrain_rows, key=lambda item: (item[0], item[1]))
    entries: dict[tuple, dict] = {}
    for model, arm in rows:
        used_by = []
        if (model, arm) in main_rows:
            used_by.append("tab_main")
        if (model, arm) in stats_rows:
            used_by.append("tab_stats_full")
        if (model, arm) == ("none", FM_MINIROCKET_REF) or (model, arm) in stats_rows:
            used_by.append("tab_minirocket_pairs")
        if (model, arm) in pretrain_rows:
            used_by.append("tab_pretrain")
        for budget in BUDGETS:
            sub = cells[(cells["arm"] == arm) & (cells["model"] == model)
                        & (cells["budget"] == budget)]
            absent = sorted(expected - set(sub["dataset"]))
            if absent:
                entries[(model, arm, budget)] = {
                    "model": model, "arm": arm, "budget": budget, "datasets": absent,
                    "tables": ", ".join(used_by)}
    for model in ALL_MODELS:
        for budget in BUDGETS:
            grid = cells[(cells["arm"] == "grid") & (cells["model"] == model)
                         & (cells["budget"] == budget)]
            if grid.empty:
                continue
            absent = sorted(expected - set(grid["dataset"]))
            if absent:
                entries[(model, "grid", budget)] = {
                    "model": model, "arm": "grid", "budget": budget, "datasets": absent,
                    "tables": "tab_oracle"}
    return [entries[key] for key in sorted(entries)]


def provenance(cells: pd.DataFrame, summary: dict, book: NumberBook, infos: dict,
               runlog: Path, metadata: Path) -> str:
    datasets = sorted(str(d) for d in cells["dataset"].dropna().unique())
    pilot_seeds = sorted({int(s) for s in _sel(cells, kind="pilot")["seed"].dropna().unique()})
    signal2_seeds = sorted({int(s) for s in _sel(cells, kind="signal2")["seed"].dropna().unique()})
    duplicates = summary["records_raw"] - summary["config_keys"]
    failed_cells = summary["config_keys"] - summary["cells_ok"]
    failed_detail = summary.get("failed_detail", {})
    failed_recovered = summary.get("failed_recovered", {})
    recovered_total = sum(failed_recovered.values())
    unrecovered_total = failed_cells - recovered_total
    missing = missing_cells(cells)
    commit = _git_commit(runlog)
    commit_line = f"- Run-log commit: `{commit}`."
    all_datasets = set(datasets)
    unishape = _sel(cells, model="unishape")
    unishape_lines = []
    unishape_failed = Counter(status for (kind, model, status), count
                              in failed_detail.items() if model == "unishape"
                              for _ in range(count))
    equiv = infos.get("equivalence") or {}
    equiv_frame = equiv.get("frame")
    equiv_wide = None
    if equiv_frame is not None and not equiv_frame.empty:
        equiv_wide = equiv_frame.drop_duplicates("key")
        equiv_counts = equiv.get("counts", {})
        equiv_n = sorted({int(value) for value in equiv_wide["n_datasets"]})
        equiv_line = (
            f"- Datasets per comparison: {', '.join(str(value) for value in equiv_n)}; "
            f"equivalent at 0.02: bootstrap {equiv_counts.get('bootstrap')} of "
            f"{equiv_counts.get('comparisons')}, signed-rank "
            f"{equiv_counts.get('signed_rank')} of {equiv_counts.get('comparisons')}; MDE "
            f"(t-test) from {_fmt_effect(equiv.get('mde_smallest'))} to "
            f"{_fmt_effect(equiv.get('mde_largest'))}.")
    else:
        equiv_line = "- No equivalence comparison rows were available."
    equiv_ladder = (equiv_wide is not None
                    and any(str(key).startswith("ladder_") for key in equiv_wide["key"]))
    equiv_fm_pairs = (equiv_wide is not None
                      and any(str(key).startswith("fm_minirocket_") for key in equiv_wide["key"]))
    equiv_family_count = (int(equiv_wide["family"].nunique()) if equiv_wide is not None else 3)
    equiv_families = _count_word(equiv_family_count).lower()
    equiv_ladder_clause = (", MiniRocket vs MR-Hydra and vs RocketPFN (both budgets)"
                           if equiv_ladder else "")
    equiv_fm_clause = (" and each of the five full fine-tunes vs MiniRocket (both budgets)"
                       if equiv_fm_pairs else "")
    equiv_count = 0 if equiv_wide is None else len(equiv_wide)
    e4_cells = _sel(cells, arm="minirocket_ridge")
    if e4_cells.empty:
        e4_text = ("no cells yet — the arm (E4, MiniRocket + ridge) is implemented and "
                   "authorized but not run, so its tab_main row, `RankMiniRocket*`, "
                   "`MiniRocketCpuCoreHours`, `Ladder*` and ladder equivalence macros are absent "
                   "rather than silently zero")
    else:
        missing_e4 = sorted({f"{entry['budget']}: {', '.join(entry['datasets'])}"
                             for entry in missing if entry["arm"] == "minirocket_ridge"})
        e4_text = (f"{e4_cells['dataset'].nunique()} dataset(s), {len(e4_cells)} cells"
                   + ("; missing — " + "; ".join(missing_e4) if missing_e4
                      else "; complete for every dataset and budget"))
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
        f"- Configs with no `ok` record (failed attempts, never imputed): {failed_cells}.",
        f"- Of those failed attempts, {recovered_total} have a successful sibling config (same "
        f"dataset, budget, model, arm and seed; only the gradient-checkpointing flag differs), "
        f"so {unrecovered_total} attempt(s) leave a missing data cell. A failed attempt only "
        "removes a cell when no sibling succeeds.",
        f"- Cells with status `ok` and a finite accuracy: {summary['cells_used']}.",
        f"- Gradient-checkpointed runs dropped as a second copy of a cell whose non-checkpointed "
        f"record also succeeded: {summary.get('duplicate_siblings', 0)} "
        f"(one row per cell, the non-checkpointed record).",
        f"- Registered number macros: {len(book.items)}; macros without data (`--`): "
        f"{len(book.missing)}.",
        "- Failed attempts after the same dedup (configs with no `ok` record), recovered by a "
        "gradient-checkpointed retry or by their non-checkpointed sibling where one succeeded:",
    ]
    for (kind, model, status), count in sorted(failed_detail.items(),
                                               key=lambda item: str(item[0])):
        recovered = int(failed_recovered.get((kind, model, status), 0))
        lines.append(f"  - {kind} / {model} / {status}: {count} "
                     f"(recovered by a sibling config: {recovered}, "
                     f"still missing: {count - recovered})")
    superseded = summary.get("superseded", [])
    lines += [
        "",
        "### Superseded `ok` records",
        "",
        "- A config with more than one `ok` record keeps the last `ok` record (preferring "
        "non-gradient-checkpoint runs); every earlier `ok` record of that config is superseded "
        "by it, never counted as a second cell. A deliberate rerun of an existing cell appears "
        "here, not as an extra cell (E2c reruns the `full` seed-0 cells of moment-large and "
        "unishape with the identical config).",
        f"- Cells with a superseded `ok` record: {len(superseded)}.",
    ]
    for entry in superseded:
        lines.append(
            f"  - {entry['kind']} / {entry['model']} / {entry['arm']} / {entry['budget']} / "
            f"{entry['dataset']} / seed {entry['seed']}: {entry['n_ok']} `ok` record(s); used "
            f"`{entry['used']}`; superseded "
            + ", ".join(f"`{run_id}`" for run_id in entry["superseded"]) + ".")
    if not superseded:
        lines.append("  - None.")
    lines += [
        "",
        "## Coverage",
        "",
        f"- Datasets: {len(datasets)} ({', '.join(datasets)}).",
        f"- Seeds present: pilot {pilot_seeds or 'none'}; signal2 {signal2_seeds or 'none'}. "
        "Grid and oracle settings use seed 0 only.",
        "- Per-model arms present (derived from the cells; arms with at least one ok cell):",
    ] + coverage_lines(cells) + [
        f"- MiniRocket + ridge (E4): {e4_text}.",
        "",
        "## Definitions",
        "",
        "- Budgets: `per_class_5` = 5 examples per class (\u201cfive\u201d); `fraction_1.0` = full "
        "training split (\u201cfull\u201d).",
        "- Averaging order: average seeds first (one number per dataset), then datasets. Paired "
        "comparisons pair datasets at the same budget after each side is averaged over its own "
        "seeds (identical `FullDelta*`/`FullStat*` definition).",
        "- Best training-free (`best free`) = max(seed-mean RocketPFN, seed-mean MR-Hydra) per "
        "(dataset, budget).",
        "- ROCKET ladder (E4): MiniRocket + ridge (aeon MiniRocket 10,000 kernels -> "
        "StandardScaler(with_mean=False) -> RidgeClassifierCV over logspace(-3,3,10), alpha by the "
        "classifier's internal CV on the training rows only), MR-Hydra and RocketPFN. The ladder "
        "is reported as its own block (tab_main, fig_cd, `Ladder*` and `Equiv*Ladder*` macros) and "
        "joins the assets only once the MiniRocket arm has cells; it "
        "does not enter `best free`, so every best-FM number keeps its frozen definition. Paired "
        "ladder differences read left minus right after each side is averaged over its own seeds.",
        "- FM fine-tune vs MiniRocket (E4): each model's `full` arm minus MiniRocket + ridge, "
        "paired by dataset at the same budget after each side is averaged over its own seeds "
        "(the same definition as `\\numFullDelta*` and the ladder pairs). Positive means "
        "fine-tuning is more accurate. Holm is applied inside this ten-pair family only, so the "
        "`FullStat*` family (vs RocketPFN/MR-Hydra) is unchanged.",
        "- Best FM = max over the seed means of {full, LoRA, FT-TabPFN} over all five models "
        "(MantisV2, MOMENT-base, Chronos-Bolt-base, MOMENT-large, UniShape) where they exist. "
        "Each candidate is scored by its mean over seeds before the maximum is taken, so the "
        "winner is a single arm per dataset, not a different arm per seed. `grid` (a 6-config "
        "oracle) and `scratch` (random init) are excluded from \u201cbest FM\u201d. This one "
        "definition feeds W/T/L, fig_delta, the Spearman correlations and every `best FM` macro.",
        "- W/T/L: the best FM above (same definition) vs best free; a win is a per-dataset mean "
        f"delta > +{WTL_MARGIN:.2f}, a tie is |delta| <= {WTL_MARGIN:.2f}, a loss is "
        f"< -{WTL_MARGIN:.2f}.",
        "- Pretraining gain = full fine-tune minus the same architecture trained from scratch "
        "(paired cells, three base models; mean over datasets, and the median over all pairs).",
        "- Probe gain = pretrained linear probe minus random-initialised linear probe (paired "
        "cells, all five models); listed per model and over all pairs. Both sides are averaged "
        "over their own seeds per dataset before the difference (the same definition as the "
        "`ProbeRand*` macros and tab_pretrain).",
        "- Random probe - MR-Hydra = random-initialised linear probe minus MR-Hydra (paired "
        "datasets, all five models and both budgets; seeds averaged first on each side).",
        "- Oracle = best of the six grid configs (3 learning rates x 2 epoch multipliers) at seed "
        "0, scored on the held-out 30% (optimistic; never used for a gate). At full data only "
        "grid cells trained on 100% of the training pool count (E1c, plus E1b for "
        "chronos-bolt-base); the E1/E2 inner-80% cells are excluded. At 5 per class every grid "
        "cell counts. Computed for every (model, budget) where such grid cells exist.",
        "- Statistics: per-dataset differences use seeds averaged first; 95% CIs are percentile "
        f"bootstrap intervals over datasets ({BOOTSTRAP_RESAMPLES} resamples, "
        f"`numpy.random.default_rng({BOOTSTRAP_SEED})` recomputed per interval); p-values are "
        "paired two-sided Wilcoxon signed-rank tests (`zero_method=\"wilcox\"`) for the reference "
        "comparisons and one-sided (greater) for the pretraining controls, Holm-adjusted within "
        "each stated family. p-values print as three decimals or `p<0.001`.",
        "- GPU-hours = sum of measured `cost.wall_s` over GPU cells of an arm / 3600, both "
        "budgets, all models. A cell is a GPU cell when `cost.gpu_model` is set or "
        "`extra.device == \"cuda\"`. FT-TabPFN is a derived component of its parent full run "
        "(`extra.from_full_run_id`, `run_id` = parent + `-ft_tabpfn`): its hours are reported "
        "separately and excluded from every total. MR-Hydra is CPU-only and appears only as CPU "
        "core-hours = sum(`cpu_cores` x `wall_s`) / 3600 (the host was shared, so these are upper "
        "bounds on exclusive cost). MiniRocket + ridge is the other CPU-only arm and is reported "
        "the same way (`\\numMiniRocketCpuCoreHours`), never as GPU-hours.",
        "- Spearman rho is computed across the per-dataset best-FM deltas against "
        "`data/metadata.csv` `n_train` (the full train split size, not the 5-per-class sample).",
        "- Equivalence (tab_equiv.tex): exploratory TOST at margins 0.02 and 0.03, with a 90% "
        "percentile bootstrap interval (not the 95% intervals used elsewhere) and a Wilcoxon "
        "signed-rank TOST, Holm-adjusted inside each comparison family at each margin; the MDE "
        "is the paired t-test MDE at 80% power. Computed by `scripts/paper/equivalence.py` "
        "(imported, not re-implemented); it adds no accuracy and no new experiment.",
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
        mean_delta = entry["mean_delta"]
        lines.append(f"  - {model} / {budget} / {ref}: n={entry['n_datasets']}, "
                     f"mean delta={fmt_delta(mean_delta)}")
    lines += [
        f"- W/T/L block: n={infos['wtl']['per_class_5']['n']} datasets at 5 per class, "
        f"n={infos['wtl']['fraction_1.0']['n']} with full data; best of {len(WTL_ARMS)} arms x "
        f"{len(ALL_MODELS)} models vs best free (seed means first, then the maximum).",
        f"- Pretraining gain: {infos['pretrain']['pairs']} paired cells, "
        f"models {', '.join(infos['pretrain']['models']) or 'none'}.",
        f"- Probe gain: {infos['probe_gain']['pairs']} paired dataset cells over all five models.",
        f"- Random probe - MR-Hydra: {infos['random_probe_mr']['pairs']} paired dataset cells.",
        "- ROCKET ladder (MiniRocket + ridge vs MR-Hydra vs RocketPFN): per pair and budget, mean "
        "delta with its 95% CI and the paired two-sided Wilcoxon p, Holm-adjusted over the six "
        "pair x budget comparisons of the ladder family.",
        "- FM fine-tune vs MiniRocket (E4): per model and budget, mean delta (full arm minus "
        "MiniRocket) with its 95% CI and the paired two-sided Wilcoxon p, Holm-adjusted over the "
        f"{len(infos['stats']['fm_minirocket'])} model x budget comparisons of that family.",
    ]
    for (model, budget), entry in sorted(infos["stats"]["fm_minirocket"].items()):
        lines.append(f"- FM vs MiniRocket {model} / {budget}: n={entry['n']}, "
                     f"mean delta={fmt_delta(entry['mean'])}")
    for (model, budget), oracle in sorted(infos.get("oracle_all", {}).items()):
        lines.append(f"- Oracle {model} / {budget}: n={oracle['n_datasets']} datasets, "
                     f"mean delta={fmt_delta(oracle['mean_delta'])}, W/T/L="
                     f"{oracle['wins']}/{oracle['ties']}/{oracle['losses']}.")
    lines += [
        "- GPU-hours per arm (GPU cells only, both budgets, all models): "
        + ", ".join(f"{arm}={value:.1f}" if value is not None else f"{arm}=missing: unmeasured"
                    for arm, value in infos["gpu_hours"].items()) + ".",
        f"- GPU-hours total (excludes the derived FT-TabPFN fit): "
        f"{'missing' if infos.get('gpu_total') is None else round(infos['gpu_total'], 1)}.",
        f"- FT-TabPFN (derived from its parent full run, not added to totals): "
        f"{infos.get('derived_gpu_hours') if infos.get('derived_gpu_hours') is None else round(infos['derived_gpu_hours'], 1)} h.",
        "- CPU core-hours per CPU-only arm (all cells, both budgets; upper bounds, the host was "
        "shared): "
        + ", ".join(f"{arm}=" + ("missing: unmeasured" if value is None else f"{value:.1f}")
                    for arm, value in infos.get("cpu_hours", {}).items()) + ".",
        "",
        "### tab_main.tex",
        "",
        commit_line,
        "- Rows: probe, head, LoRA, full and FT-TabPFN for every model with a full fine-tune "
        "cell, plus MiniRocket, MR-Hydra and RocketPFN.",
        "- Datasets: restricted to the intersection of datasets where every row that has data at "
        "that budget has at least one ok cell (denominators in the caption); a row without data "
        "prints `--`.",
        "- Cells: mean accuracy over seeds then datasets; delta vs RocketPFN is the seed-mean "
        "difference per dataset (the same definition as the `\\numFullDelta*` macros), then the "
        "mean over the common dataset block.",
        "",
        "### tab_pretrain.tex",
        "",
        commit_line,
        "- Full data only (both-budget values are in numbers.tex as `\\numProbeRand*Five/Full` "
        "and `\\numFullDelta*`).",
        "- Probe block: probe vs probe_random, paired cells, all five models.",
        "- Fine-tune block: full vs scratch, paired cells; models without a scratch arm "
        "(moment-large, unishape) show `--`.",
        "",
        "### tab_stats_full.tex",
        "",
        commit_line,
        "- Full fine-tune vs each reference: per-dataset seed-mean differences, bootstrap CI, "
        "two-sided Wilcoxon p, Holm over the 5 models x 2 references x 2 budgets family.",
        "",
        "### tab_stats_bestfm.tex",
        "",
        commit_line,
        "- Best FM vs best free: the same tests in a family of the two budgets.",
        "",
        "### tab_stats_pretrain.tex",
        "",
        commit_line,
        "- Pretraining: full minus scratch (base models) and pretrained probe minus random probe "
        "(all models), one-sided Wilcoxon, Holm within each family.",
        "",
        "### tab_minirocket_pairs.tex",
        "",
        commit_line,
        "- Full fine-tune of each model vs MiniRocket + ridge: per-dataset seed-mean differences, "
        "bootstrap CI, two-sided Wilcoxon p, Holm over the 5 models x 2 budgets family. Present "
        "only once the MiniRocket arm has cells (E4); the macros are `\\numFmVsMini*`.",
        "",
        "### tab_oracle.tex",
        "",
        commit_line,
        "- One row per model (all five), one column block per budget: mean delta vs best free "
        "with its 95% bootstrap CI and W/T/L (tie band +/-0.01).",
        "- Same oracle cells and `\\numOracle*` macros as tab_oracle.tex; `--` marks a model "
        "and budget without grid cells.",
        "",
        "### tab_equiv.tex",
        "",
        commit_line,
        "- Computed by `scripts/paper/equivalence.py` (imported, not re-implemented) on the same "
        "per-dataset differences as `\\numBestFmStat*`, `\\numFullDelta*`, `\\numLadder*`, "
        "`\\numFmVsMini*` and "
        "`\\numProbeRand*`: "
        "seeds averaged first on each side, then paired by dataset, datasets the resampling unit "
        "(one value per dataset, `kinds` pilot and signal2 only, no oracle arm).",
        f"- {_count_word(equiv_count)} comparisons in {equiv_families} families: best FM vs "
        "best free "
        "(two budgets), "
        "MantisV2 full vs RocketPFN and vs MR-Hydra (full data), MantisV2 and UniShape probe vs "
        "probe-random (full data)" + equiv_ladder_clause + equiv_fm_clause + ".",
        f"- Mean difference and its 90% percentile bootstrap interval ({BOOTSTRAP_RESAMPLES} "
        "resamples over datasets, fixed seed; the same interval in both test versions); TOST at "
        "margins 0.02 and 0.03 by the bootstrap (the interval plus the matching one-sided tail "
        "fractions, a test about the mean) and by the Wilcoxon signed-rank test on d + delta "
        "(greater) and d - delta (less), a test about the median shift.",
        "- Holm adjustment is inside one family at one margin, separately per test version "
        "(parity: two budgets; MantisV2 full: two references; probe gain: two models"
        + ("; ladder: three pairs x two budgets" if equiv_ladder else "")
        + ("; FM vs MiniRocket: five models x two budgets" if equiv_fm_pairs else "") + "). Margins "
        "are not corrected against each other: they are three sensitivity analyses of the same "
        "data (0.01 is also computed but only shown in reports/equivalence/equivalence.md).",
        "- Verdicts: `equivalent` when the Holm-adjusted TOST p < 0.05, `not equivalent` when "
        "the 90% interval lies entirely outside [-delta, +delta], `inconclusive` otherwise. The "
        "table abbreviates them equiv. / not equiv. / inconcl. with the Holm-adjusted p.",
        "- MDE (t-test) = (t_{0.975,n-1} + t_{0.80,n-1}) * SD / sqrt(n) from the observed SD of "
        "the paired differences, 80% power, alpha 0.05. The report's signed-rank MDE (a "
        "shift-model simulation) is not tabulated here.",
        "- Macros: `\\numEquivMde<Stem>` per comparison, `\\numEquivMdeSmallest`/"
        "`\\numEquivMdeLargest` across comparisons, `\\numEquivBootstrapVerdict<Stem>DTwo`/"
        "`DThree` and `\\numEquivSignedRankVerdict<Stem>DThree`/`DTwo` with their "
        "`\\numEquiv*P*` Holm-adjusted p-values, and `\\numEquivCountBootstrapDTwo`/"
        "`\\numEquivCountSignedRankDTwo` (comparisons called equivalent at 0.02). Margins are "
        "spelled out because LaTeX control sequences are letters only (DTwo = 0.02).",
        equiv_line,
        "",
        "### fig_delta.pdf",
        "",
        commit_line,
        "- Per dataset: best FM (seed means first, then maximum over arms and models) minus best "
        "free; datasets sorted by the full-data delta (descending).",
        f"- n datasets: 5 per class {infos['fig_delta']['n_datasets']['per_class_5']}, full data "
        f"{infos['fig_delta']['n_datasets']['fraction_1.0']}.",
        "",
        "### fig_cd.pdf",
        "",
        commit_line,
        "- Two panels (5 per class, full data). Methods: full fine-tune of each of the five "
        "models, MiniRocket, MR-Hydra, RocketPFN; accuracy averaged over seeds per dataset, ranks "
        "per "
        "dataset (1 = most accurate, ties averaged), then average ranks over the datasets "
        "common to every method. A method without cells is absent from the panel (and from k).",
        "- Friedman test over the same block; Nemenyi critical difference at alpha=0.05 with the "
        "studentized range q from `scipy.stats.studentized_range` and k methods / N datasets. "
        "The same values are registered as `\\numRank<Method><Budget>`, "
        "`\\numFriedmanP<Budget>` and `\\numCdValue` (full data) in numbers.tex.",
    ]
    for budget, entry in sorted(infos["fig_cd"].items()):
        lines.append(f"  - {budget}: {fmt_p_label(entry['p'])}, CD={entry['cd']:.3f}, "
                     f"k={entry['k']}, N={entry['n']}.")
    lines += [
        "",
        "### fig_cost.pdf",
        "",
        commit_line,
        "- Full data only; one point per (model, arm): mean accuracy over datasets vs mean "
        "measured GPU wall time per run (log x).",
        "- Arms shown: " + ", ".join(infos["fig_cost"]["arms"]) + ".",
        "- GPU cells only (`cost.gpu_model` set or `extra.device == \"cuda\"`). MR-Hydra and "
        "MiniRocket are CPU-only (their cost is `\\numMrhydraCpuCoreHours` / "
        "`\\numMiniRocketCpuCoreHours`) and FT-TabPFN has no separate GPU measurement (it is "
        "inside its parent full "
        "run), so neither is plotted on the GPU-hours axis.",
        "",
        "### Missing cells",
        "",
        "- A data cell is missing only when its failed attempts have no successful sibling "
        "config; nothing is imputed. Every missing data cell behind a paper table is listed "
        "here; `--strict` exits non-zero while any remains.",
    ]
    if missing:
        for entry in missing:
            lines.append(f"  - {entry['tables']}: {entry['model']} / {entry['arm']} / "
                         f"{entry['budget']} missing {len(entry['datasets'])} dataset(s): "
                         f"{', '.join(entry['datasets'])}.")
    else:
        lines.append("  - None.")
    lines += [
        "",
        "### UniShape OOM cells",
        "",
        commit_line,
        "- UniShape failed attempts are recovered by a sibling config that succeeded (with or "
        "without gradient checkpointing); no value is imputed.",
        "- Failed attempts after dedup: " + (", ".join(f"{status} x{count}" for status, count
                                                   in sorted(unishape_failed.items())) or "none")
        + ".",
        "- Datasets contributing after dedup:",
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
    parser.add_argument("--strict", action="store_true",
                        help="exit non-zero when any data cell behind a paper table is missing")
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    cells, summary = load_cells(args.runlog)
    metadata = pd.read_csv(args.metadata)

    book, infos = build_numbers(cells, metadata)
    refs = reference_table(cells)

    (args.out / "numbers.tex").write_text(
        book.render(f"{args.runlog} @ {_git_commit(args.runlog)}"), encoding="utf-8")
    (args.out / "tab_main.tex").write_text(table_main(cells), encoding="utf-8")
    (args.out / "tab_pretrain.tex").write_text(table_pretrain(cells), encoding="utf-8")
    (args.out / "tab_stats_full.tex").write_text(table_stats_full(infos), encoding="utf-8")
    (args.out / "tab_stats_bestfm.tex").write_text(table_stats_bestfm(infos), encoding="utf-8")
    (args.out / "tab_stats_pretrain.tex").write_text(table_stats_pretrain(infos), encoding="utf-8")
    (args.out / "tab_minirocket_pairs.tex").write_text(table_minirocket_pairs(infos),
                                                       encoding="utf-8")
    (args.out / "tab_oracle.tex").write_text(table_oracle(infos["stats"]), encoding="utf-8")
    (args.out / "tab_equiv.tex").write_text(table_equiv(infos), encoding="utf-8")
    infos["fig_delta"] = figure_delta(cells, refs, args.out / "fig_delta.pdf")
    infos["fig_cost"] = figure_cost(cells, args.out / "fig_cost.pdf")
    infos["fig_cd"] = figure_cd(cells, args.out / "fig_cd.pdf")
    (args.out / "provenance.md").write_text(
        provenance(cells, summary, book, infos, args.runlog, args.metadata), encoding="utf-8")

    missing = missing_cells(cells)
    print(f"wrote {len(list(args.out.iterdir()))} files to {args.out}")
    if missing:
        print(f"warning: {len(missing)} missing data cell(s) behind paper tables "
              "(listed in provenance.md); failed attempts are recovered by sibling configs "
              "where one succeeded, and nothing is imputed")
        if args.strict:
            print("error: --strict and missing cells", flush=True)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
