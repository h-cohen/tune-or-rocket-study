"""Validate the paper's MR-Hydra arm (tor/baselines.py) against upstream aeon 1.6.0.

For a set of pilot datasets, the SAME 70/30 TRAIN split and the SAME full-data
training rows used by the paper cells are reused (tor/signal/pilot.py helpers +
tor.splits.support_draw).  Three things are fit and compared on the held-out 30 %
of TRAIN only:

  ours      make_pipeline(MRHydraFeatures(threads=16, random_state=seed), _ridge())
  aeon      MultiRocketHydraClassifier(n_jobs=16, random_state=seed)  (defaults)
  recorded  accuracy of the existing pilot cell in runs/runlog.jsonl (read only)

Never loads the official test split (tor.data.load_train only), never touches the
runlog.

Usage:
  python scripts/validation/baseline_check.py --out reports/baseline_validation
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from tor.baselines import MRHydraFeatures, _ridge
from tor.cost import limit_threads
from tor.data import load_train
from tor.runlog import read_all
from tor.signal.pilot import HELDOUT_FRAC, _load_split, _validate_data
from tor.splits import support_draw

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUNLOG = ROOT / "runs" / "runlog.jsonl"
FULL_BUDGET = ("fraction", 1.0)
SMALL = ("TwoLeadECG", "GunPoint", "Car")
MEDIUM = ("WormsTwoClass", "SemgHandGenderCh2", "ScreenType")


def prepare(dataset: str, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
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
    tr = pool[support_draw(y[pool], FULL_BUDGET, seed, dataset)]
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
    from sklearn.pipeline import make_pipeline

    pipe = make_pipeline(MRHydraFeatures(threads=threads, random_state=seed), _ridge())
    t0 = time.perf_counter()
    pipe.fit(Xtr, ytr)
    pred = np.asarray(pipe.predict(Xho))
    return pred, time.perf_counter() - t0


def fit_aeon(Xtr, ytr, Xho, seed: int, threads: int):
    from aeon.classification.convolution_based import MultiRocketHydraClassifier

    clf = MultiRocketHydraClassifier(n_jobs=threads, random_state=seed)
    t0 = time.perf_counter()
    clf.fit(Xtr, ytr)
    pred = np.asarray(clf.predict(Xho))
    return pred, time.perf_counter() - t0


def recorded_accuracy(runlog: Path) -> dict[tuple[str, int], dict]:
    """Latest ok pilot mr_hydra cell at the full-data budget, per (dataset, seed)."""
    out: dict[tuple[str, int], dict] = {}
    for rec in read_all(runlog):
        cfg = rec.config or {}
        if rec.kind != "pilot" or cfg.get("arm") != "mr_hydra":
            continue
        if cfg.get("budget") != "fraction_1.0" or cfg.get("model") != "none":
            continue
        key = (cfg["dataset"], int(cfg["seed"]))
        if rec.status != "ok" or rec.extra.get("accuracy") is None:
            continue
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
    if np.allclose(d, 0.0):
        return 1.0, "all paired differences exactly zero"
    try:
        return float(_w(a, b).pvalue), "two-sided signed-rank on paired accuracies"
    except ValueError as exc:  # e.g. all differences zero after dropping ties
        return None, f"not computable: {type(exc).__name__}: {exc}"


def _fmt(x, nd=4):
    return "—" if x is None else f"{x:.{nd}f}"


def summarise(out: Path, rows: list[dict], threads: int, runlog: Path) -> Path:
    """Write summary.md from cells.json (no fitting)."""
    import platform

    import aeon
    import numpy
    import scipy
    import sklearn

    ours = np.array([r["acc"]["ours"] for r in rows], float)
    aeon_acc = np.array([r["acc"]["aeon"] for r in rows], float)
    rec = np.array([np.nan if r["recorded"] is None else r["recorded"] for r in rows], float)
    both_rec = ~np.isnan(rec)
    d_oa = ours - aeon_acc
    d_or = ours[both_rec] - rec[both_rec]
    p_oa, note_oa = wilcoxon(ours, aeon_acc)
    p_or, note_or = wilcoxon(ours[both_rec], rec[both_rec])
    agree = [r for r in rows if r.get("pred_ours") is not None and r.get("pred_aeon") is not None]
    pred_identical = sum(int(r["pred_ours"] == r["pred_aeon"]) for r in agree)
    mad = float(np.abs(d_oa).mean())
    maxd = float(np.abs(d_oa).max())

    lines = [
        "# MR-Hydra baseline validation: our arm vs upstream aeon",
        "",
        f"Generated by `scripts/validation/baseline_check.py` (fit mode) and its `--summary` mode "
        f"from `cells.json`. Read-only w.r.t. `runs/`, `tor/`, `paper/`; "
        "official test splits never loaded (`tor.data.load_train` only).",
        "",
        "## What was compared",
        "",
        "- **ours** — `make_pipeline(MRHydraFeatures(threads, random_state=seed), RidgeClassifierCV("
        "alphas=logspace(-3,3,10)))`, i.e. exactly the arm the paper cells use "
        "(`tor/baselines.py:44-86`, called from `tor/signal/pilot.py:219-227`).",
        "- **aeon** — upstream `aeon.classification.convolution_based.MultiRocketHydraClassifier` "
        f"(aeon {aeon.__version__}) at its default configuration with `random_state=seed`; only "
        f"`n_jobs={threads}` is set (thread count, not a model parameter).",
        "- **recorded** — the accuracy of the already-existing `pilot` `mr_hydra` cell for the same "
        f"dataset/seed/full-data budget in `{runlog.relative_to(ROOT)}` (read only).",
        "",
        "Split and rows: the paper's pilot 70/30 TRAIN split (`splits/pilot/<dataset>.json`) and the "
        "same full-data support draw (`support_draw(y[pool], ('fraction', 1.0), seed, dataset)`, "
        "which returns `np.arange(len(y))`, so the training set is the whole 70 % pool). Accuracy is "
        "on the held-out 30 % of TRAIN. Every cell's `n_heldout` matches the recorded cell "
        f"(`split_mismatch` flags: {sum(1 for r in rows if r.get('split_mismatch'))}).",
        "",
        f"Environment: Python {platform.python_version()}, aeon {aeon.__version__}, "
        f"numpy {numpy.__version__}, scikit-learn {sklearn.__version__}, scipy {scipy.__version__}; "
        f"TOR_MAX_CORES={threads} (`n_jobs={threads}`).",
        "",
        "## Per-cell accuracies",
        "",
        "| dataset | seed | n_train | n_heldout | classes | ours | aeon | recorded | ours−aeon | "
        "ours−recorded |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        d1 = r["acc"]["ours"] - r["acc"]["aeon"]
        d2 = None if r["recorded"] is None else r["acc"]["ours"] - r["recorded"]
        lines.append(
            f"| {r['dataset']} | {r['seed']} | {r['n_train']} | {r['n_heldout']} | "
            f"{r['n_classes']} | {_fmt(r['acc']['ours'])} | {_fmt(r['acc']['aeon'])} | "
            f"{_fmt(r['recorded'])} | {d1:+.4f} | {'—' if d2 is None else f'{d2:+.4f}'} |"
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
        f"| ours − aeon | {len(rows)} | {d_oa.mean():+.6f} | {mad:.6f} | {maxd:.6f} "
        f"| {np.corrcoef(ours, aeon_acc)[0, 1]:.6f} | "
        f"{'n/a' if p_oa is None else f'{p_oa:.4g}'} |",
    ]
    if both_rec.any():
        lines.append(
            f"| ours − recorded | {int(both_rec.sum())} | {d_or.mean():+.6f} "
            f"| {float(np.abs(d_or).mean()):.6f} | {float(np.abs(d_or).max()):.6f} "
            f"| n/a | {'n/a' if p_or is None else f'{p_or:.4g}'} |"
        )
    per_ds_txt = "; ".join(
        f"{k}: mean diff {np.mean(v):+.4f}, max |diff| {np.max(np.abs(v)):.4f}"
        for k, v in per_ds.items()
    )
    verdict = (abs(float(d_oa.mean())) < 0.005 and maxd < 0.005)
    lines += [
        "",
        f"Wilcoxon detail: ours vs aeon — {note_oa}; ours vs recorded — {note_or} "
        "(scipy `wilcoxon`, two-sided, no zero-method correction; all zero differences -> p = 1).",
        "",
        f"Per-dataset mean/max |ours − aeon|: {per_ds_txt}.",
        "",
        f"Identical predicted labels (ours vs aeon) on the held-out rows: "
        f"{pred_identical}/{len(agree)} cells"
        + (" — every cell." if pred_identical == len(agree) == len(rows) else "."),
        "",
        "## Verdict",
        "",
        f"Mean absolute difference between our arm and upstream aeon is {mad:.6f} "
        f"(mean signed difference {float(d_oa.mean()):+.6f}), maximum absolute difference "
        f"{maxd:.6f}, paired Wilcoxon p = "
        f"{'n/a' if p_oa is None else f'{float(p_oa):.4g}'}"
        + (f", and the recorded paper-cell accuracies reproduce to "
           f"{float(np.abs(d_or).max()):.6f} max absolute difference"
           if both_rec.any() else "")
        + "; "
        + ("the two implementations are statistically and practically indistinguishable "
           "(|mean difference| < 0.005)" if verdict else
           "they are NOT indistinguishable at the |mean difference| < 0.005 threshold")
        + ".",
        "",
        "## Official RocketPFN code",
        "",
        "No official RocketPFN package or source release was found: the arXiv abstract page "
        "(https://arxiv.org/abs/2606.21786) carries no code link and the full text "
        "(https://arxiv.org/html/2606.21786v1) contains no GitHub/GitLab/Zenodo/PyPI reference to "
        "the authors' code (only arXiv/LaTeXML boilerplate links). `RocketPFNArm` in "
        "`tor/tabpfn_arms.py` is therefore our own re-implementation of the paper's recipe, not a "
        "wrapped upstream package.",
        "",
    ]
    path = out / "summary.md"
    path.write_text("\n".join(lines))
    (out / "stats.json").write_text(json.dumps(
        {
            "n_cells": len(rows),
            "mad_ours_aeon": mad,
            "max_abs_diff_ours_aeon": maxd,
            "mean_diff_ours_aeon": float(d_oa.mean()),
            "wilcoxon_p_ours_aeon": p_oa,
            "mad_ours_recorded": float(np.abs(d_or).mean()) if both_rec.any() else None,
            "max_abs_diff_ours_recorded": float(np.abs(d_or).max()) if both_rec.any() else None,
            "wilcoxon_p_ours_recorded": p_or,
            "pred_identical_cells": pred_identical,
            "threads": threads,
            "aeon_version": aeon.__version__,
            "verdict_indistinguishable_0p005": verdict,
        },
        indent=1,
    ) + "\n")
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=[*SMALL, *MEDIUM])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "baseline_validation")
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

    rows = []
    for dataset in args.datasets:
        for seed in args.seeds:
            Xtr, ytr, Xho, yho, info = prepare(dataset, seed)
            row = {"dataset": dataset, "seed": seed, **info}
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
            rec = rec_acc.get((dataset, seed))
            row["recorded"] = rec["accuracy"] if rec else None
            row["recorded_run_id"] = rec["run_id"] if rec else None
            if rec and rec["n_heldout"] is not None and rec["n_heldout"] != info["n_heldout"]:
                row["split_mismatch"] = True
            row["acc"] = acc
            row["yho"] = yho.tolist()
            rows.append(row)
            print(json.dumps({k: v for k, v in row.items()
                              if k not in ("pred_ours", "pred_aeon", "yho")}), flush=True)

    (args.out / "cells.json").write_text(json.dumps(rows, indent=1) + "\n")
    print(f"wrote {args.out / 'cells.json'} ({len(rows)} cells)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
