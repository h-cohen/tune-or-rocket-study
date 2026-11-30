"""Signal check: one cell = dataset x budget x arm x seed -> RunRecord kind="signal".

Accuracy is computed on the held-out 30% of the TRAIN split only (frozen in splits/signal/).
Exploratory pilot data. Only the train loader is used here.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from tor.config import get_settings, load_secrets
from tor.cost import limit_threads, measure
from tor.data import load_train
from tor.probes.memtime import DONE_STATUSES, _is_oom, isolated_runner
from tor.runlog import RunRecord, append, config_hash, new_record, read_all
from tor.splits import support_draw
from tor.train import train_epochs

ARMS = ("pretrained", "random", "meanvar", "spectrum", "shuffle", "probe", "rocketpfn", "mr_hydra")
BUDGETS = (("per_class", 5), ("fraction", 1.0))
SEEDS = (0, 1, 2)
EPOCHS = 500  # MantisV2Adapter.default_recipe().epochs
HELDOUT_FRAC = 0.3
FT_MODES = {"pretrained": "full", "random": "scratch", "meanvar": "full", "spectrum": "full",
            "shuffle": "full"}
CPU_ARMS = ("mr_hydra",)
TABPFN_MAX_CLASSES = 10
CLASS_LIMIT_STATUS = "not_run: tabpfn class limit"
SPLIT_DIR = Path(__file__).resolve().parents[2] / "splits" / "signal"
EVAL_BATCH = 256

Runner = Callable[[dict], RunRecord]


def budget_key(budget) -> str:
    return f"{budget[0]}_{budget[1]}"


def signal_config(dataset: str, budget, arm: str, seed: int) -> dict:
    return {"model": "mantisv2", "dataset": dataset, "budget": budget_key(budget), "arm": arm,
            "seed": seed, "epochs": EPOCHS, "heldout_frac": HELDOUT_FRAC}


def _budget_from_key(key: str):
    for b in BUDGETS:
        if budget_key(b) == key:
            return b
    raise ValueError(f"unknown budget {key!r}")


def _make_adapter():
    from tor.models.mantis import MantisV2Adapter
    return MantisV2Adapter()


def _make_pfn_classifier(device: str, threads: int):
    from tor.tabpfn_arms import _make_classifier
    return _make_classifier("rocketpfn", hosted=False, device=device, threads=threads)


def _load_split(dataset: str) -> tuple[np.ndarray, np.ndarray]:
    d = json.loads((SPLIT_DIR / f"{dataset}.json").read_text())
    return np.asarray(d["pool"], dtype=int), np.asarray(d["heldout"], dtype=int)


def _predict(model, Xh: torch.Tensor, dev: torch.device, batch: int = EVAL_BATCH) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.bfloat16,
                                         enabled=dev.type == "cuda"):
        for i in range(0, len(Xh), batch):
            out.append(model(Xh[i:i + batch].to(dev)).float().argmax(dim=1).cpu())
    return torch.cat(out).numpy()


def _embed(adapter, X: torch.Tensor, dev: torch.device, batch: int = EVAL_BATCH) -> np.ndarray:
    bb = getattr(adapter, "_backbone", None)
    if bb is not None:
        bb.to(dev)
    out = []
    for i in range(0, len(X), batch):
        out.append(adapter.embed(X[i:i + batch].to(dev)).float().cpu())
    return torch.cat(out).numpy()


def _fit_predict(cfg, dev, X_tr, y_tr, X_ho, n_classes, extra, progress):
    """Returns predicted class indices for X_ho (raw arrays; FT/probe preprocess inside)."""
    arm, seed = cfg["arm"], cfg["seed"]
    if arm in FT_MODES:
        adapter = _make_adapter()
        if arm != "random":
            adapter.load("pretrained")
        model = adapter.classifier(n_classes, FT_MODES[arm], 1, 512, seed=seed)
        if arm in ("meanvar", "spectrum", "shuffle"):
            from tor.signal.init_control import apply_init_control
            extra["init_control"] = apply_init_control(model.backbone, arm, seed)
        recipe = adapter.default_recipe()
        epoch_cb = None if progress is None else (
            lambda res: progress({"epoch_times_s": list(res.epoch_times_s)}))
        res = train_epochs(model, adapter.preprocess(X_tr), torch.as_tensor(y_tr), recipe,
                           cfg["epochs"], str(dev), on_epoch=epoch_cb, seed=seed)
        extra["losses"] = [float(v) for v in res.losses]
        extra["epoch_times_s"] = [float(v) for v in res.epoch_times_s]
        if res.diverged:
            return None, "diverged"
        return _predict(model, adapter.preprocess(X_ho), dev), "ok"
    if arm == "probe":
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        adapter = _make_adapter()
        adapter.load("pretrained")
        F_tr = _embed(adapter, adapter.preprocess(X_tr), dev)
        F_ho = _embed(adapter, adapter.preprocess(X_ho), dev)
        sc = StandardScaler().fit(F_tr)
        clf = LogisticRegression(max_iter=1000, random_state=seed).fit(sc.transform(F_tr), y_tr)
        extra["probe"] = "StandardScaler + LogisticRegression(max_iter=1000)"
        return clf.predict(sc.transform(F_ho)), "ok"
    threads = torch.get_num_threads()
    if arm == "mr_hydra":
        from sklearn.pipeline import make_pipeline
        from tor.baselines import MRHydraFeatures, _ridge
        pipe = make_pipeline(MRHydraFeatures(threads=threads, random_state=seed), _ridge())
        return pipe.fit(X_tr, y_tr).predict(X_ho), "ok"
    if arm == "rocketpfn":
        from tor import tabpfn_arms
        pfn = tabpfn_arms.RocketPFNArm(lambda: _make_pfn_classifier(str(dev), threads),
                                       threads=threads, seed=seed)
        extra["tabpfn_random_state"] = tabpfn_arms.SEED  # TabPFN's own seed is the module constant
        pfn.fit(X_tr, y_tr)
        return pfn.predict(pfn.transform(X_ho)), "ok"
    raise ValueError(f"unknown arm {arm!r}")


def run_cell(cfg: dict, device: str, gpu_index: int | None = None, progress=None) -> RunRecord:
    """Run one cell in-process. Trains on pool[support_draw(y[pool], budget, draw=seed, dataset)]
    only; scores the held-out rows. All arms of one (dataset, budget, seed) share the same rows.
    The probe arm embeds only those support rows (same labels as the other arms): intended."""
    dataset, arm = cfg["dataset"], cfg["arm"]
    budget = _budget_from_key(cfg["budget"])
    X, y = load_train(dataset)
    pool, held = _load_split(dataset)
    classes = np.unique(y)
    yi = np.searchsorted(classes, y)
    tr = pool[support_draw(y[pool], budget, cfg["seed"], dataset)]
    extra: dict = {"n_train": int(len(tr)), "n_heldout": int(len(held)),
                   "n_classes": int(len(classes)), "device": str(device),
                   "support_draw": cfg["seed"]}
    rid = f"signal-{dataset}-{cfg['budget']}-{arm}-{cfg['seed']}-{int(time.time() * 1000)}"
    if arm == "rocketpfn" and len(classes) > TABPFN_MAX_CLASSES:
        extra["not_run"] = "tabpfn class limit"
        return new_record(rid, "signal", cfg, CLASS_LIMIT_STATUS, extra=extra)
    dev = torch.device(device)
    status = "ok"
    with measure(gpu_index if dev.type == "cuda" else None) as cost:
        try:
            pred, status = _fit_predict(cfg, dev, X[tr], yi[tr], X[held], len(classes), extra,
                                        progress)
            extra["accuracy"] = None if pred is None else float((pred == yi[held]).mean())
        except Exception as e:  # noqa: BLE001 - every failure becomes a record
            status = "oom" if _is_oom(e) else "error"
            extra["error"] = f"{type(e).__name__}: {str(e)[:1000]}"
            if status == "error":
                extra["traceback_tail"] = traceback.format_exc()[-1500:]
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return new_record(rid, "signal", cfg, status, cost=cost.to_dict(), extra=extra)


# ---------------------------------------------------------------- driver

def _done(rec: RunRecord) -> bool:
    return rec.status in DONE_STATUSES or rec.status == CLASS_LIMIT_STATUS


def run_plan(cells: list[dict], runner_for: Callable[[str], Runner], runlog: Path | None = None,
             jobs: int = 1, kind: str = "signal",
             post: Callable[[RunRecord], list[RunRecord]] | None = None,
             on_append: Callable[[RunRecord], None] | None = None,
             force: bool = False) -> list[RunRecord]:
    """Run cells not yet done (ok/oom/diverged/class-limit record of the same hash); timeouts,
    errors and other not_run records are retried. runner_for(arm) picks the runner.

    `kind` scopes resume filtering. `post` can expand a cell into records before they are
    appended; `on_append`, when supplied, runs after each record is written to the run log.
    `force` runs every planned cell even when its config already has a done record (a deliberate
    supersession, e.g. E2c). Defaults preserve the signal driver's behavior.
    """
    jobs = max(1, min(jobs, get_settings().max_gpus))
    runlog = Path(runlog) if runlog is not None else get_settings().runlog_path
    done = {r.config_hash for r in read_all(runlog) if r.kind == kind and _done(r)}
    todo = list(cells) if force else [c for c in cells if config_hash(c) not in done]
    new: list[RunRecord] = []

    def one(cfg):
        rec = runner_for(cfg["arm"])(cfg)
        records = post(rec) if post is not None else [rec]
        for item in records:
            append(item, runlog)
            new.append(item)
            if on_append is not None:
                on_append(item)

    with ThreadPoolExecutor(jobs) as ex:
        list(ex.map(one, todo))
    return new


def all_cells(datasets: list[str], seeds=SEEDS) -> list[dict]:
    return [signal_config(d, b, a, s) for d in datasets for b in BUDGETS for a in ARMS
            for s in seeds]


def main(argv: list[str] | None = None) -> int:
    st = get_settings()
    limit_threads(st.max_cores)
    load_secrets()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true", help="dataset 0, seed 0, every arm, both budgets")
    ap.add_argument("--jobs", type=int, default=1, help="concurrent children (clamped to [1, TOR_MAX_GPUS])")
    ap.add_argument("--timeout", type=float, default=7200, help="per-cell seconds")
    ap.add_argument("--runlog", type=Path, default=None)
    args = ap.parse_args(argv)
    datasets = json.loads((SPLIT_DIR / "datasets.json").read_text())["datasets"]
    cells = all_cells(datasets[:1], (0,)) if args.dry_run else all_cells(datasets)
    jobs = max(1, min(args.jobs, st.max_gpus))
    threads = max(1, st.max_cores // jobs)
    gpu = isolated_runner(args.timeout, threads=threads, run_cfg=run_cell, kind="signal")
    cpu = isolated_runner(args.timeout, device="cpu", threads=threads, run_cfg=run_cell,
                          kind="signal")
    recs = run_plan(cells, lambda arm: cpu if arm in CPU_ARMS else gpu, args.runlog, jobs)
    print(dict(Counter(r.status for r in recs)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
