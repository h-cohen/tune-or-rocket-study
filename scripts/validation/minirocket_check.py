"""Validate the E4 arm (MiniRocket + ridge, tor/baselines.py) against upstream aeon 1.6.0.

For a set of pilot datasets and both budgets, the SAME 70/30 TRAIN split and the SAME support
draw as the paper cells are reused (`tor/signal/pilot.py` helpers + `tor.splits.support_draw`).
Three things are fit and compared on the held-out 30 % of TRAIN only:

  ours      tor.baselines.minirocket_ridge(threads, random_state=seed), i.e. exactly the arm
            tor/signal/pilot.py::_run_free fits for the `minirocket_ridge` cells
  aeon      aeon.classification.convolution_based.MiniRocketClassifier(n_jobs=threads,
            random_state=seed) at its default configuration
  recorded  accuracy of the existing `pilot` `minirocket_ridge` cell for the same
            dataset/budget/seed in runs/runlog.jsonl (read only; absent until E4 has run)

Never loads the official test split (tor.data.load_train only), never touches the runlog.
Mirrors scripts/validation/baseline_check.py (the MR-Hydra validation); kept as its own script so
that report stays reproducible from unchanged code.

Usage:
  PYTHONPATH=. python scripts/validation/minirocket_check.py \
      --out reports/baseline_validation/minirocket
  PYTHONPATH=. python scripts/validation/minirocket_check.py --summary \
      --out reports/baseline_validation/minirocket
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from tor.baselines import minirocket_ridge
from tor.cost import limit_threads
from tor.data import load_train
from tor.runlog import read_all
from tor.signal.pilot import _load_split, _validate_data
from tor.splits import support_draw

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUNLOG = ROOT / "runs" / "runlog.jsonl"
DEFAULT_OUT = ROOT / "reports" / "baseline_validation" / "minirocket"
ARM = "minirocket_ridge"
BUDGETS = ((("per_class", 5), "per_class_5"), (("fraction", 1.0), "fraction_1.0"))
SMALL = ("TwoLeadECG", "GunPoint", "Car")
MEDIUM = ("WormsTwoClass", "SemgHandGenderCh2", "ScreenType")


def prepare(dataset: str, seed: int, budget) -> tuple[np.ndarray, np.ndarray, np.ndarray,
                                                     np.ndarray, dict]:
    """Return (Xtr, ytr, Xho, yho, info) with the paper cell's exact row selection."""
    X, y = load_train(dataset)
    pool, held = _load_split(dataset)
    X, y, pool, held = _validate_data(X, y, pool, held, dataset)
    if X.shape[1] != 1:
        raise ValueError(f"{dataset}: pilot cells are univariate, got {X.shape}")
    if not np.isfinite(X).all():
        raise ValueError(f"{dataset}: non-finite TRAIN values")
    classes = np.unique(y)
    yi = np.searchsorted(classes, y)
    if len(classes) == 0 or not np.array_equal(classes[yi], y):
        raise ValueError(f"{dataset}: labels are not sortable to class indices")
    tr = pool[support_draw(y[pool], budget, seed, dataset)]
    info = {
        "n_train": int(len(tr)),
        "n_heldout": int(len(held)),
        "n_classes": int(len(classes)),
        "n_train_full": int(len(y)),
        "length": int(X.shape[2]),
        "train_rows_equal_pool": bool(np.array_equal(tr, pool)),
    }
    return X[tr], yi[tr], X[held], yi[held], info


def fit_ours(Xtr, ytr, Xho, seed: int, threads: int):
    pipe = minirocket_ridge(threads=threads, random_state=seed)
    t0 = time.perf_counter()
    pipe.fit(Xtr, ytr)
    pred = np.asarray(pipe.predict(Xho))
    return pred, time.perf_counter() - t0


def fit_aeon(Xtr, ytr, Xho, seed: int, threads: int):
    from aeon.classification.convolution_based import MiniRocketClassifier

    clf = MiniRocketClassifier(n_jobs=threads, random_state=seed)
    t0 = time.perf_counter()
    clf.fit(Xtr, ytr)
    pred = np.asarray(clf.predict(Xho))
    return pred, time.perf_counter() - t0


def recorded_accuracy(runlog: Path) -> dict[tuple[str, str, int], dict]:
    """Latest ok pilot minirocket_ridge cell, per (dataset, budget, seed)."""
    out: dict[tuple[str, str, int], dict] = {}
    for rec in read_all(runlog):
        cfg = rec.config or {}
        if rec.kind != "pilot" or cfg.get("arm") != ARM or cfg.get("model") != "none":
            continue
        if rec.status != "ok" or rec.extra.get("accuracy") is None:
            continue
        key = (cfg["dataset"], cfg["budget"], int(cfg["seed"]))
        prev = out.get(key)
        if prev is None or (rec.started or "") >= (prev["started"] or ""):
            out[key] = {
                "accuracy": float(rec.extra["accuracy"]),
                "run_id": rec.run_id,
                "started": rec.started,
                "n_train": rec.extra.get("n_train"),
                "n_heldout": rec.extra.get("n_heldout"),
            }
    return out


def wilcoxon(a: np.ndarray, b: np.ndarray) -> tuple[float | None, str]:
    from scipy.stats import wilcoxon as _w

    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    if d.size == 0:
        return None, "no paired cells"
    if np.allclose(d, 0.0):
        return 1.0, "all paired differences exactly zero"
    try:
        return float(_w(a, b).pvalue), "two-sided signed-rank on paired accuracies"
    except ValueError as exc:  # e.g. all differences zero after dropping ties
        return None, f"not computable: {type(exc).__name__}: {exc}"


def _fmt(x, nd=4):
    return "—" if x is None else f"{x:.{nd}f}"


def _cell_value(row: dict, key: str):
    """Accuracy of one comparison side: 'ours'/'aeon' live in row['acc'], 'recorded' at top level."""
    return row.get("recorded") if key == "recorded" else row["acc"].get(key)


def _agreement(rows: list[dict], key: str) -> dict:
    ours = np.array([r["acc"]["ours"] for r in rows], float)
    other = np.array([np.nan if _cell_value(r, key) is None else _cell_value(r, key)
                      for r in rows], float)
    keep = ~np.isnan(other)
    diffs = ours[keep] - other[keep]
    p, note = wilcoxon(ours[keep], other[keep])
    r = None
    if len(diffs) > 1 and not np.allclose(ours[keep], ours[keep][0]):
        r = float(np.corrcoef(ours[keep], other[keep])[0, 1])
    return {"n": int(keep.sum()), "mean": float(diffs.mean()) if diffs.size else None,
            "mad": float(np.abs(diffs).mean()) if diffs.size else None,
            "max": float(np.abs(diffs).max()) if diffs.size else None,
            "r": r, "p": p, "note": note}


def _agreement_row(label: str, block: dict) -> str:
    r_text = "n/a" if block["r"] is None else f"{block['r']:.6f}"
    p_text = "n/a" if block["p"] is None else f"{block['p']:.4g}"
    return (f"| {label} | {block['n']} | {_fmt(block['mean'], 6)} "
            f"| {_fmt(block['mad'], 6)} | {_fmt(block['max'], 6)} "
            f"| {r_text} | {p_text} |")


def summarise(out: Path, rows: list[dict], threads: int, runlog: Path) -> Path:
    """Write summary.md and stats.json from cells.json (no fitting)."""
    import platform

    import aeon
    import numpy
    import scipy
    import sklearn

    ours = np.array([r["acc"]["ours"] for r in rows], float)
    overall = _agreement(rows, "aeon")
    by_budget = {budget: _agreement([r for r in rows if r["budget"] == budget], "aeon")
                 for _, budget in BUDGETS}
    rec = _agreement(rows, "recorded")
    agree = [r for r in rows if r.get("pred_ours") is not None and r.get("pred_aeon") is not None]
    pred_identical = sum(int(r["pred_ours"] == r["pred_aeon"]) for r in agree)
    mismatch = sum(1 for r in rows if r.get("split_mismatch"))
    p_text = "n/a" if overall["p"] is None else f"{overall['p']:.4g}"
    rec_text = (f", and the recorded paper-cell accuracies reproduce to "
                f"{rec['max']:.6f} max absolute difference" if rec["n"]
                else " (no recorded E4 cells exist yet)")
    verdict = ("the two implementations are statistically and practically indistinguishable "
               "(|mean difference| < 0.005)"
               if abs(overall["mean"] or 0.0) < 0.005 and (overall["max"] or 0.0) < 0.005 else
               "they are NOT indistinguishable at the |mean difference| < 0.005 threshold")

    lines = [
        "# MiniRocket + ridge baseline validation: our arm vs upstream aeon",
        "",
        "Generated by `scripts/validation/minirocket_check.py` (fit mode) and its `--summary` mode "
        "from `cells.json`. Read-only w.r.t. `runs/`, `tor/`, `paper/`; "
        "official test splits never loaded (`tor.data.load_train` only).",
        "",
        "## What was compared",
        "",
        "- **ours** — `tor.baselines.minirocket_ridge(threads, random_state=seed)`: "
        "`make_pipeline(MiniRocket(n_kernels=10000, max_dilations_per_kernel=32, n_jobs=threads, "
        "random_state=seed), StandardScaler(with_mean=False), "
        "RidgeClassifierCV(alphas=np.logspace(-3, 3, 10)))` — exactly the arm the `pilot` "
        "`minirocket_ridge` cells use (`tor/signal/pilot.py`, `_run_free`).",
        "- **aeon** — upstream `aeon.classification.convolution_based.MiniRocketClassifier` "
        f"(aeon {aeon.__version__}) at its default configuration with `random_state=seed`; only "
        f"`n_jobs={threads}` is set (thread count, not a model parameter).",
        "- **recorded** — the accuracy of the existing `pilot` `minirocket_ridge` cell for the same "
        f"dataset/budget/seed in `{runlog.relative_to(ROOT)}` (read only). Empty until E4 has run; "
        "re-run this report after the launch to fill that column.",
        "",
        "Split and rows: the paper's pilot 70/30 TRAIN split (`splits/pilot/<dataset>.json`) and "
        "the same support draw as the paper cells "
        "(`support_draw(y[pool], budget, seed, dataset)`; at the full-data budget it returns "
        "`np.arange(len(y))`, so the training set is the whole 70 % pool). Accuracy is on the "
        f"held-out 30 % of TRAIN. Cells whose `n_train`/`n_heldout` differ from the recorded cell "
        f"(`split_mismatch` flags: {mismatch}).",
        "",
        f"Environment: Python {platform.python_version()}, aeon {aeon.__version__}, "
        f"numpy {numpy.__version__}, scikit-learn {sklearn.__version__}, scipy {scipy.__version__}; "
        f"TOR_MAX_CORES={threads} (`n_jobs={threads}`).",
        "",
        "## Per-cell accuracies",
        "",
        "| dataset | budget | seed | n_train | n_heldout | classes | ours | aeon | recorded | "
        "ours\u2212aeon | ours\u2212recorded |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        d1 = r["acc"]["ours"] - r["acc"]["aeon"]
        d2 = None if r.get("recorded") is None else r["acc"]["ours"] - r["recorded"]
        d2_text = "—" if d2 is None else f"{d2:+.4f}"
        lines.append(
            f"| {r['dataset']} | {r['budget']} | {r['seed']} | {r['n_train']} | "
            f"{r['n_heldout']} | {r['n_classes']} | {_fmt(r['acc']['ours'])} | "
            f"{_fmt(r['acc']['aeon'])} | {_fmt(r.get('recorded'))} | {d1:+.4f} | "
            f"{d2_text} |"
        )
    per_ds = {}
    for r in rows:
        per_ds.setdefault(r["dataset"], []).append(r["acc"]["ours"] - r["acc"]["aeon"])
    lines += [
        "",
        "Dataset groups: small = " + ", ".join(SMALL) + "; medium = " + ", ".join(MEDIUM)
        + " (HandOutlines and ElectricDevices excluded as the two largest pilot datasets).",
        "",
        "## Agreement statistics",
        "",
        "| comparison | n cells | mean diff | mean abs diff | max abs diff | Pearson r "
        "| paired Wilcoxon p |",
        "|---|---|---|---|---|---|---|",
        _agreement_row("ours − aeon (all)", overall),
        _agreement_row("ours − aeon, 5 per class", by_budget["per_class_5"]),
        _agreement_row("ours − aeon, full data", by_budget["fraction_1.0"]),
        _agreement_row("ours − recorded", rec),
        "",
        f"Wilcoxon detail: ours vs aeon — {overall['note']} (scipy `wilcoxon`, two-sided, no "
        "zero-method correction; all zero differences -> p = 1).",
        "",
        "Per-dataset mean/max |ours \u2212 aeon|: " + "; ".join(
            f"{k}: mean diff {np.mean(v):+.4f}, max |diff| {np.max(np.abs(v)):.4f}"
            for k, v in per_ds.items()) + ".",
        "",
        f"Identical predicted labels (ours vs aeon) on the held-out rows: "
        f"{pred_identical}/{len(agree)} cells"
        + (" — every cell." if pred_identical == len(agree) == len(rows) else "."),
        "",
        "## Verdict",
        "",
        f"Mean absolute difference between our arm and upstream aeon is {overall['mad']:.6f} "
        f"(mean signed difference {overall['mean']:+.6f}), maximum absolute difference "
        f"{overall['max']:.6f}, paired Wilcoxon p = {p_text}" + rec_text + "; " + verdict + ".",
        "",
        "## Continuity with paper 1",
        "",
        "Paper 1's code and per-dataset tables are not available on this machine (`DECISIONS.md` "
        "2026-11-20), so its MiniRocket accuracies cannot be reproduced cell by cell here. The "
        "recipe compared above is aeon 1.6.0's `MiniRocketClassifier`: MiniRocket defaults "
        "(10,000 kernels, 32 dilations per kernel) + `StandardScaler(with_mean=False)` + "
        "`RidgeClassifierCV` over `logspace(-3, 3, 10)`, which is the recipe paper 1 reports "
        "using; only the aeon version and the per-seed kernel draw are qualifiers.",
        "",
    ]
    path = out / "summary.md"
    path.write_text("\n".join(lines))
    (out / "stats.json").write_text(json.dumps(
        {
            "n_cells": len(rows),
            "mad_ours_aeon": overall["mad"],
            "max_abs_diff_ours_aeon": overall["max"],
            "mean_diff_ours_aeon": overall["mean"],
            "wilcoxon_p_ours_aeon": overall["p"],
            "by_budget": by_budget,
            "n_recorded_cells": rec["n"],
            "mad_ours_recorded": rec["mad"],
            "max_abs_diff_ours_recorded": rec["max"],
            "wilcoxon_p_ours_recorded": rec["p"],
            "pred_identical_cells": pred_identical,
            "n_pred_cells": len(agree),
            "split_mismatch": mismatch,
            "threads": threads,
            "aeon_version": aeon.__version__,
            "verdict_indistinguishable_0p005": bool(
                abs(overall["mean"]) < 0.005 and overall["max"] < 0.005),
        },
        indent=1, default=str,
    ) + "\n")
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=[*SMALL, *MEDIUM])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--budgets", nargs="+", default=[key for _, key in BUDGETS],
                    choices=[key for _, key in BUDGETS],
                    help="budget keys to validate (default: both)")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--runlog", type=Path, default=DEFAULT_RUNLOG)
    ap.add_argument("--only", choices=["ours", "aeon"], default=None,
                    help="debug: fit a single implementation")
    ap.add_argument("--summary", action="store_true",
                    help="do not fit; rewrite summary.md/stats.json from an existing cells.json")
    args = ap.parse_args(argv)

    threads = max(1, min(args.threads, 16))
    limit_threads(threads)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.summary:
        rows = json.loads((args.out / "cells.json").read_text())
        path = summarise(args.out, rows, threads, args.runlog)
        print(f"wrote {path}")
        return 0
    rec_acc = recorded_accuracy(args.runlog)
    budgets = [(budget, key) for budget, key in BUDGETS if key in args.budgets]

    rows = []
    for dataset in args.datasets:
        for budget, budget_key in budgets:
            for seed in args.seeds:
                Xtr, ytr, Xho, yho, info = prepare(dataset, seed, budget)
                row = {"dataset": dataset, "budget": budget_key, "seed": seed, **info}
                acc = {}
                if args.only in (None, "ours"):
                    pred, wall = fit_ours(Xtr, ytr, Xho, seed, threads)
                    acc["ours"] = float((pred == yho).mean())
                    row["wall_ours_s"] = round(wall, 2)
                    row["pred_ours"] = pred.tolist()
                if args.only in (None, "aeon"):
                    pred, wall = fit_aeon(Xtr, ytr, Xho, seed, threads)
                    acc["aeon"] = float((pred == yho).mean())
                    row["wall_aeon_s"] = round(wall, 2)
                    row["pred_aeon"] = pred.tolist()
                rec = rec_acc.get((dataset, budget_key, seed))
                row["recorded"] = rec["accuracy"] if rec else None
                row["recorded_run_id"] = rec["run_id"] if rec else None
                if rec:
                    if rec["n_heldout"] is not None and rec["n_heldout"] != info["n_heldout"]:
                        row["split_mismatch"] = True
                    if rec["n_train"] is not None and rec["n_train"] != info["n_train"]:
                        row["split_mismatch"] = True
                row["acc"] = acc
                row["yho"] = yho.tolist()
                rows.append(row)
                print(json.dumps({k: v for k, v in row.items()
                                  if k not in ("pred_ours", "pred_aeon", "yho")}), flush=True)

    (args.out / "cells.json").write_text(json.dumps(rows, indent=1) + "\n")
    print(f"wrote {args.out / 'cells.json'} ({len(rows)} cells)")
    path = summarise(args.out, rows, threads, args.runlog)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
