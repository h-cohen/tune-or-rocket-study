"""One-cell runner for the exploratory phase-one pilot.

Only the frozen held-out portion of each TRAIN split is scored. Official test
splits are never loaded here.
"""
from __future__ import annotations

import gc
import argparse
import fcntl
import json
import os
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from tor.config import get_settings
from tor.cost import limit_threads, measure
from tor.data import load_train
from tor.probes.memtime import _is_oom, isolated_runner
from tor.runlog import RunRecord, new_record, read_all
from tor.signal.recipe import pilot_recipe
from tor.signal.run import (
    BUDGETS,
    CLASS_LIMIT_STATUS,
    EVAL_BATCH,
    SEEDS,
    TABPFN_MAX_CLASSES,
    _budget_from_key,
    _embed,
    _make_pfn_classifier,
    _predict,
    budget_key,
    run_plan,
)
from tor.splits import support_draw
from tor.train import train_epochs

MODELS = ("mantisv2", "moment-base", "chronos-bolt-base")
MODEL_ARMS = ("head", "lora", "full", "scratch", "probe", "ft_tabpfn")
FREE_ARMS = ("rocketpfn", "mr_hydra", "minirocket_ridge")
CPU_ARMS = ("mr_hydra", "minirocket_ridge")
FT_MODES = ("head", "lora", "full", "scratch")
HELDOUT_FRAC = 0.3
# Project-level exp_id for the experiments/results.jsonl lines of one arm (default: the phase-1
# pilot id every other cell uses).  E4 is its own experiment and its own budget line.
EXP_IDS = {"minirocket_ridge": "e4-minirocket-baseline"}
DEFAULT_EXP_ID = "phase1-pilot"
# Phase-1 pilot records: the agents that produced them.
IMPL_MODEL = "opencode-go/gpt-6-luna"
REVIEW_MODEL = "opencode-go/kimi-k3.1-pro"
# E4 is built and reviewed by different agents than phase 1.  Every E4 line must carry these
# slugs; the phase-1 pair above is rejected for E4 cells, because results.jsonl is append-only.
E4_IMPL_MODEL = "opencode-go/deepseek-v4.1-flash#high"
E4_REVIEW_MODEL = "opencode-go/mimo-v2.6-pro"
PILOT_SPLIT_DIR = Path(__file__).resolve().parents[2] / "splits" / "pilot"
RESULTS_PATH = Path(__file__).resolve().parents[2] / "experiments" / "results.jsonl"


def pilot_config(model: str, dataset: str, budget, arm: str, seed: int,
                 grad_ckpt: bool = False) -> dict:
    """Create the stable config shape shared by pilot cell records."""
    if arm not in MODEL_ARMS and arm not in FREE_ARMS:
        raise ValueError(f"unknown pilot arm {arm!r}")
    if arm in FREE_ARMS:
        model = "none"
    elif model not in MODELS:
        raise ValueError(f"unknown pilot model {model!r}")
    if not isinstance(seed, int) or seed not in (0, 1, 2):
        raise ValueError(f"pilot seed must be 0, 1, or 2; got {seed!r}")
    return {
        "model": model,
        "dataset": dataset,
        "budget": budget_key(budget),
        "arm": arm,
        "seed": seed,
        "grad_ckpt": bool(grad_ckpt),
        "heldout_frac": HELDOUT_FRAC,
    }


def make_adapter(model: str):
    """Construct the adapter for one of the pilot FM families."""
    if model == "mantisv2":
        from tor.models.mantis import MantisV2Adapter
        return MantisV2Adapter()
    if model == "moment-base":
        from tor.models.moment import MomentBase
        return MomentBase()
    if model == "chronos-bolt-base":
        from tor.models.chronos import ChronosBoltBase
        return ChronosBoltBase()
    raise ValueError(f"unknown pilot model {model!r}")


def _load_split(dataset: str) -> tuple[np.ndarray, np.ndarray]:
    data = json.loads((PILOT_SPLIT_DIR / f"{dataset}.json").read_text())
    return np.asarray(data["pool"], dtype=int), np.asarray(data["heldout"], dtype=int)


def _validate_data(X, y, pool, held, dataset: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X, y = np.asarray(X), np.asarray(y)
    pool, held = np.asarray(pool, dtype=int), np.asarray(held, dtype=int)
    if X.ndim != 3:
        raise ValueError(f"{dataset}: TRAIN X must have shape (n, channels, length), got {X.shape}")
    if y.ndim != 1 or len(y) != len(X):
        raise ValueError(f"{dataset}: TRAIN y must have shape ({len(X)},), got {y.shape}")
    if len(pool) == 0 or len(held) == 0:
        raise ValueError(f"{dataset}: pool and held-out split must both be nonempty")
    if (pool.min() < 0 or held.min() < 0 or pool.max() >= len(y) or held.max() >= len(y)):
        raise ValueError(f"{dataset}: split index outside TRAIN data")
    combined = np.concatenate((pool, held))
    if len(np.unique(combined)) != len(combined):
        raise ValueError(f"{dataset}: pool and held-out rows overlap or contain duplicates")
    if len(combined) != len(y):
        raise ValueError(f"{dataset}: pool and held-out rows do not partition TRAIN data")
    return X, y, pool, held


def _check_preprocessed(adapter, X, expected_rows: int, dataset: str) -> torch.Tensor:
    value = adapter.preprocess(X)
    if not isinstance(value, torch.Tensor) or value.ndim != 3:
        shape = getattr(value, "shape", None)
        raise ValueError(f"{dataset}: adapter preprocess must return a 3D tensor, got {shape}")
    if value.shape[0] != expected_rows or value.shape[1] != 1 or value.shape[2] <= 0:
        raise ValueError(
            f"{dataset}: expected preprocessed shape ({expected_rows}, 1, L>0), got {tuple(value.shape)}"
        )
    return value


def _run_ft_tabpfn(adapter, model, Xtr, ytr, Xho, yho, n_classes: int,
                   device: torch.device, extra: dict, batch: int = EVAL_BATCH) -> None:
    """Evaluate local TabPFN on the fine-tuned full-arm backbone; never fails the full record."""
    if n_classes > TABPFN_MAX_CLASSES:
        extra["ft_tabpfn"] = {
            "status": CLASS_LIMIT_STATUS,
            "accuracy": None,
            "wall_s": 0.0,
        }
        return
    started = time.perf_counter()
    payload = {"status": "ok", "accuracy": None, "wall_s": 0.0}
    try:
        # The classifiers own the trained copy; route the adapter embedding API to it.
        adapter._backbone = model.backbone
        Ftr = _embed(adapter, Xtr, device, batch=batch)
        Fho = _embed(adapter, Xho, device, batch=batch)
        if (Ftr.ndim != 2 or Fho.ndim != 2 or len(Ftr) != len(ytr)
                or len(Fho) != len(Xho) or Ftr.shape[1] != Fho.shape[1]):
            raise ValueError("fine-tuned adapter embedding returned an invalid feature shape")
        clf = _make_pfn_classifier(str(device), torch.get_num_threads())
        clf.fit(Ftr, ytr)
        pred = np.asarray(clf.predict(Fho))
        if pred.shape != (len(Xho),):
            raise ValueError(f"TabPFN returned predictions with shape {pred.shape}")
        payload["accuracy"] = float((pred == np.asarray(yho)).mean())
    except Exception as e:  # noqa: BLE001 - nested arm failure must not erase the full result
        payload["status"] = "oom" if _is_oom(e) else "error"
        payload["error"] = f"{type(e).__name__}: {str(e)[:1000]}"
    finally:
        payload["wall_s"] = float(time.perf_counter() - started)
        extra["ft_tabpfn"] = payload


def _run_finetune(cfg, adapter, Xtr, ytr, Xho, yho, n_classes, dev, extra, progress):
    arm, seed = cfg["arm"], cfg["seed"]
    if arm != "scratch":
        adapter.load("pretrained")
    Xtr_t = _check_preprocessed(adapter, Xtr, len(ytr), cfg["dataset"])
    Xho_t = _check_preprocessed(adapter, Xho, len(yho), cfg["dataset"])
    if Xtr_t.shape[1:] != Xho_t.shape[1:]:
        raise ValueError(f"{cfg['dataset']}: support/held-out preprocessed shapes differ")
    base = adapter.default_recipe()
    recipe, epochs = pilot_recipe(arm, len(ytr), base.batch_size)
    model = adapter.classifier(
        n_classes, arm, 1, int(Xtr_t.shape[-1]), grad_ckpt=cfg["grad_ckpt"], seed=seed
    )
    epoch_cb = None if progress is None else (
        lambda res: progress({"epoch_times_s": list(res.epoch_times_s)})
    )
    result = train_epochs(
        model, Xtr_t, torch.as_tensor(ytr, dtype=torch.long), recipe, epochs, str(dev),
        on_epoch=epoch_cb, seed=seed,
    )
    extra["recipe"] = {
        "lr": recipe.lr,
        "wd": recipe.weight_decay,
        "warmup": recipe.warmup_frac,
        "schedule": recipe.schedule,
        "batch_size": recipe.batch_size,
        "epochs": epochs,
    }
    extra["losses"] = [float(value) for value in result.losses]
    extra["epoch_times_s"] = [float(value) for value in result.epoch_times_s]
    extra["initial_loss"] = float(result.losses[0]) if result.losses else None
    if result.diverged:
        return None, "diverged"
    pred = _predict(model, Xho_t, dev)
    if np.asarray(pred).shape != (len(yho),):
        raise ValueError(f"{cfg['dataset']}: classifier predictions have invalid shape")
    if arm == "full":
        _run_ft_tabpfn(adapter, model, Xtr_t, ytr, Xho_t, yho, n_classes, dev, extra)
    return pred, "ok"


def _run_probe(cfg, adapter, Xtr, ytr, Xho, dev, extra, batch=EVAL_BATCH):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    adapter.load("pretrained")
    Xtr_t = _check_preprocessed(adapter, Xtr, len(ytr), cfg["dataset"])
    Xho_t = _check_preprocessed(adapter, Xho, len(Xho), cfg["dataset"])
    Ftr = _embed(adapter, Xtr_t, dev, batch=batch)
    Fho = _embed(adapter, Xho_t, dev, batch=batch)
    if (Ftr.ndim != 2 or Fho.ndim != 2 or len(Ftr) != len(ytr)
            or len(Fho) != len(Xho) or Ftr.shape[1] != Fho.shape[1]):
        raise ValueError(f"{cfg['dataset']}: probe embeddings have invalid shapes")
    scaler = StandardScaler().fit(Ftr)
    clf = LogisticRegression(max_iter=1000, random_state=cfg["seed"])
    clf.fit(scaler.transform(Ftr), ytr)
    extra["probe"] = "StandardScaler + LogisticRegression(max_iter=1000)"
    return clf.predict(scaler.transform(Fho)), "ok"


def _run_free(cfg, Xtr, ytr, Xho, dev, extra):
    threads = torch.get_num_threads()
    if cfg["arm"] == "mr_hydra":
        from sklearn.pipeline import make_pipeline
        from tor.baselines import MRHydraFeatures, _ridge
        pipe = make_pipeline(
            MRHydraFeatures(threads=threads, random_state=cfg["seed"]), _ridge()
        )
        return pipe.fit(Xtr, ytr).predict(Xho), "ok"
    if cfg["arm"] == "minirocket_ridge":
        from tor.baselines import minirocket_ridge
        extra["recipe"] = {
            "transform": "aeon MiniRocket(n_kernels=10000, max_dilations_per_kernel=32)",
            "scaler": "StandardScaler(with_mean=False)",
            "classifier": "RidgeClassifierCV(alphas=logspace(-3,3,10))",
            "alpha_selection": "RidgeClassifierCV internal CV on the training rows only",
        }
        pipe = minirocket_ridge(threads=threads, random_state=cfg["seed"])
        return pipe.fit(Xtr, ytr).predict(Xho), "ok"
    if cfg["arm"] == "rocketpfn":
        from tor.tabpfn_arms import RocketPFNArm, SEED as TABPFN_SEED
        pfn = RocketPFNArm(
            lambda: _make_pfn_classifier(str(dev), threads), threads=threads, seed=cfg["seed"]
        )
        extra["tabpfn_random_state"] = TABPFN_SEED
        pfn.fit(Xtr, ytr)
        return pfn.predict(pfn.transform(Xho)), "ok"
    raise ValueError(f"unknown free arm {cfg['arm']!r}")


def run_cell(cfg: dict, device: str, gpu_index: int | None = None, progress=None) -> RunRecord:
    """Run one pilot cell on support rows and score its frozen held-out TRAIN rows."""
    expected = {"model", "dataset", "budget", "arm", "seed", "grad_ckpt", "heldout_frac"}
    if set(cfg) != expected:
        raise ValueError(f"pilot config must have exactly {sorted(expected)}, got {sorted(cfg)}")
    if cfg["heldout_frac"] != HELDOUT_FRAC:
        raise ValueError(f"pilot heldout_frac must be {HELDOUT_FRAC}")
    dataset, arm = cfg["dataset"], cfg["arm"]
    if arm == "ft_tabpfn":
        raise ValueError("ft_tabpfn is emitted only from a successful full cell")
    if arm not in (*FT_MODES, "probe", *FREE_ARMS):
        raise ValueError(f"unknown pilot arm {arm!r}")
    if arm in FREE_ARMS and cfg["model"] != "none":
        raise ValueError("model-free pilot arms require config model='none'")
    if arm not in FREE_ARMS and cfg["model"] not in MODELS:
        raise ValueError(f"unknown pilot model {cfg['model']!r}")
    budget = _budget_from_key(cfg["budget"])

    X, y = load_train(dataset)
    pool, held = _load_split(dataset)
    X, y, pool, held = _validate_data(X, y, pool, held, dataset)
    if X.shape[1] != 1:
        raise ValueError(f"{dataset}: pilot adapters require univariate TRAIN data, got {X.shape[1]} channels")
    if not np.isfinite(X).all():
        raise ValueError(f"{dataset}: TRAIN data contains non-finite values")
    classes = np.unique(y)
    yi = np.searchsorted(classes, y)
    if len(classes) == 0 or not np.array_equal(classes[yi], y):
        raise ValueError(f"{dataset}: labels cannot be mapped to sorted class indices")
    # Keep the signal runner's frozen support draw and global sorted-class mapping.
    tr = pool[support_draw(y[pool], budget, cfg["seed"], dataset)]
    ytr, yho = yi[tr], yi[held]
    extra = {
        "n_train": int(len(tr)),
        "n_heldout": int(len(held)),
        "n_classes": int(len(classes)),
        "device": str(device),
        "support_draw": cfg["seed"],
    }
    run_id = f"pilot-{dataset}-{cfg['budget']}-{arm}-{cfg['seed']}-{int(time.time() * 1000)}"
    if arm == "rocketpfn" and len(classes) > TABPFN_MAX_CLASSES:
        extra["not_run"] = "tabpfn class limit"
        return new_record(run_id, "pilot", cfg, CLASS_LIMIT_STATUS, extra=extra)

    dev = torch.device(device)
    status = "ok"
    Xtr, Xho = X[tr], X[held]
    with measure(gpu_index if dev.type == "cuda" else None) as cost:
        try:
            if arm in FT_MODES:
                adapter = make_adapter(cfg["model"])
                pred, status = _run_finetune(
                    cfg, adapter, Xtr, ytr, Xho, yho, len(classes), dev, extra, progress
                )
            elif arm == "probe":
                adapter = make_adapter(cfg["model"])
                pred, status = _run_probe(cfg, adapter, Xtr, ytr, Xho, dev, extra)
            else:
                pred, status = _run_free(cfg, Xtr, ytr, Xho, dev, extra)
            if pred is not None:
                pred = np.asarray(pred)
                if pred.shape != (len(yho),):
                    raise ValueError(f"{dataset}: arm returned predictions with shape {pred.shape}")
                if not np.issubdtype(pred.dtype, np.integer) or np.any(pred < 0) or np.any(pred >= len(classes)):
                    raise ValueError(f"{dataset}: arm returned invalid class indices")
            extra["accuracy"] = None if pred is None else float((np.asarray(pred) == yho).mean())
        except Exception as e:  # noqa: BLE001 - every failure becomes a record
            status = "oom" if _is_oom(e) else "error"
            extra["error"] = f"{type(e).__name__}: {str(e)[:1000]}"
            if status == "error":
                extra["traceback_tail"] = traceback.format_exc()[-1500:]
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return new_record(run_id, "pilot", cfg, status, cost=cost.to_dict(), extra=extra)


def split_ft_tabpfn(rec: RunRecord, kind: str = "pilot") -> list[RunRecord]:
    """Split a successful full cell's nested fine-tuned TabPFN result into its own record."""
    if rec.config.get("arm") != "full" or rec.status != "ok":
        return [rec]
    result = rec.extra.get("ft_tabpfn")
    if not isinstance(result, dict) or "status" not in result:
        return [rec]
    config = {**rec.config, "arm": "ft_tabpfn"}
    extra = {"from_full_run_id": rec.run_id}
    if result.get("accuracy") is not None:
        extra["accuracy"] = result["accuracy"]
    if result.get("error"):
        extra["error"] = result["error"]
    ft = new_record(
        f"{rec.run_id}-ft_tabpfn",
        kind,
        config,
        result["status"],
        cost={"wall_s": float(result.get("wall_s", 0.0))},
        extra=extra,
    )
    return [rec, ft]


def all_cells(datasets: list[str], models=MODELS, seeds=SEEDS) -> list[dict]:
    """Build the pilot grid; model-free arms occur once per dataset/budget/seed."""
    cells = []
    for dataset in datasets:
        for budget in BUDGETS:
            for seed in seeds:
                cells.extend(
                    pilot_config(model, dataset, budget, arm, seed)
                    for model in models
                    for arm in (*FT_MODES, "probe")
                )
                cells.extend(
                    pilot_config("none", dataset, budget, arm, seed)
                    for arm in FREE_ARMS
                )
    return cells


def _pilot_key(config: dict) -> str:
    key = dict(config)
    key.pop("grad_ckpt", None)
    return json.dumps(key, sort_keys=True, separators=(",", ":"))


def oom_retry_cells(runlog: Path) -> list[dict]:
    """Return one grad-checkpoint retry per eligible cell, never for derived arms."""
    cell_arms = set((*FT_MODES, "probe", *FREE_ARMS))
    latest: dict[str, RunRecord] = {}
    records = [rec for rec in read_all(Path(runlog)) if rec.kind == "pilot"]
    successful_full_with_ft: set[str] = set()
    checkpointed_full: set[str] = set()
    for rec in records:
        arm = rec.config.get("arm")
        if arm == "full":
            full_key = _pilot_key(rec.config)
            if rec.config.get("grad_ckpt", False):
                checkpointed_full.add(full_key)
            ft_result = rec.extra.get("ft_tabpfn")
            if rec.status == "ok" and isinstance(ft_result, dict) and ft_result.get("status") == "ok":
                successful_full_with_ft.add(full_key)
        elif arm == "ft_tabpfn" and rec.status == "ok":
            full_config = {**rec.config, "arm": "full"}
            successful_full_with_ft.add(_pilot_key(full_config))
        latest[_pilot_key(rec.config)] = rec
    retries: dict[str, dict] = {}
    for rec in latest.values():
        arm = rec.config.get("arm")
        if rec.status != "oom" or rec.config.get("grad_ckpt", False):
            continue
        if arm == "ft_tabpfn":
            config = {**rec.config, "arm": "full"}
        elif arm in cell_arms:
            config = dict(rec.config)
        else:
            continue
        config["grad_ckpt"] = True
        full_key = _pilot_key(config)
        if full_key in successful_full_with_ft or full_key in checkpointed_full:
            continue
        retries.setdefault(full_key, config)
    return list(retries.values())


def append_result(rec: RunRecord, path: Path, exp_id: str | None = None,
                  impl_model: str | None = None, review_model: str | None = None) -> None:
    """Append the compact project-level result line, serialized under an exclusive flock.

    The exp_id defaults to the phase-1 pilot id, except for arms that belong to their own
    experiment (E4: `minirocket_ridge`).  The agent slugs default per experiment: E4 lines
    must never record the phase-1 agents.
    """
    status = rec.status if rec.status in ("ok", "oom", "error") else "error"
    notes = f"runlog run_id={rec.run_id}"
    if status != rec.status:
        notes += f"; original_status={rec.status}"
    e4 = rec.config.get("arm") in EXP_IDS
    impl_model = impl_model or (E4_IMPL_MODEL if e4 else IMPL_MODEL)
    review_model = review_model or (E4_REVIEW_MODEL if e4 else REVIEW_MODEL)
    if e4 and (impl_model in (IMPL_MODEL, "") or review_model in (REVIEW_MODEL, "")):
        raise ValueError(f"E4 records require {E4_IMPL_MODEL} / {E4_REVIEW_MODEL}, "
                         f"got {impl_model} / {review_model}")
    gpu = rec.cost.get("gpu_model")
    if gpu is None and rec.extra.get("device") not in (None, "cpu"):
        gpu = rec.extra.get("device")
    line = {
        "run_id": rec.run_id,
        "exp_id": exp_id or EXP_IDS.get(rec.config.get("arm"), DEFAULT_EXP_ID),
        "timestamp": rec.started,
        "gpu": gpu,
        "models": {
            "impl": impl_model,
            "review": review_model,
        },
        "params": rec.config,
        "metrics": {"accuracy": rec.extra.get("accuracy")},
        "duration_sec": rec.cost.get("wall_s"),
        "status": status,
        "notes": notes,
    }
    payload = (json.dumps(line, sort_keys=True, default=str) + "\n").encode("utf-8")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        os.write(fd, payload)
        fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _largest_pool_dataset(datasets: list[str], split_dir: Path) -> str:
    if not datasets:
        raise ValueError("pilot split list contains no datasets")
    sizes = {}
    for dataset in datasets:
        payload = json.loads((split_dir / f"{dataset}.json").read_text())
        sizes[dataset] = len(payload["pool"])
    return max(datasets, key=lambda name: sizes[name])


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    limit_threads(settings.max_cores)
    ap = argparse.ArgumentParser(description=__doc__)
    run_mode = ap.add_mutually_exclusive_group()
    run_mode.add_argument("--dry-run", action="store_true",
                          help="run every planned pilot arm/budget on the largest split, seed 0 "
                               "(narrow with --arms)")
    ap.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    ap.add_argument("--arms", nargs="+", default=None,
                    choices=[*FT_MODES, "probe", *FREE_ARMS],
                    help="restrict the planned cells to these arms (e.g. --arms minirocket_ridge)")
    ap.add_argument("--jobs", type=int, default=1,
                    help="concurrent children (clamped to [1, TOR_MAX_GPUS])")
    ap.add_argument("--timeout", type=float, default=7200, help="per-cell seconds")
    run_mode.add_argument("--oom-retry", action="store_true",
                          help="run one grad_ckpt=True retry for latest uncheckpointed OOM cells")
    ap.add_argument("--runlog", type=Path, default=settings.runlog_path)
    ap.add_argument("--results", type=Path, default=RESULTS_PATH)
    ap.add_argument("--exp-id", default=None,
                    help="exp_id for the experiments/results.jsonl lines (default: by arm)")
    ap.add_argument("--impl-model", default=None,
                    help="implementing agent slug recorded in the results lines (default: the "
                         f"arm's experiment, {E4_IMPL_MODEL} for E4 cells, {IMPL_MODEL} otherwise)")
    ap.add_argument("--review-model", default=None,
                    help="reviewing agent slug recorded in the results lines (default: the "
                         f"arm's experiment, {E4_REVIEW_MODEL} for E4 cells, {REVIEW_MODEL} otherwise)")
    args = ap.parse_args(argv)

    datasets = json.loads((PILOT_SPLIT_DIR / "datasets.json").read_text())["datasets"]
    if args.oom_retry:
        cells = oom_retry_cells(args.runlog)
    elif args.dry_run:
        largest = _largest_pool_dataset(datasets, PILOT_SPLIT_DIR)
        cells = all_cells([largest], models=args.models, seeds=(0,))
    else:
        cells = all_cells(datasets, models=args.models)
    if args.arms:
        cells = [cell for cell in cells if cell["arm"] in args.arms]
        if not cells:
            ap.error(f"--arms {args.arms} selects no planned cell")

    # Attribution: an E4 line must never carry the phase-1 agents (or an empty slug).  Each
    # line defaults to its own experiment's agents; explicit flags apply to every line, so
    # they are only allowed when the plan is a single experiment.
    e4 = any(cell["arm"] in EXP_IDS for cell in cells)
    planned_arms = {cell["arm"] for cell in cells}
    if (args.impl_model or args.review_model) and e4 and planned_arms - set(EXP_IDS):
        ap.error("--impl-model/--review-model apply to every results line; run E4 alone "
                 "(--arms minirocket_ridge) or omit them so each line gets its experiment's agents")
    if e4:
        for flag, value, phase1 in (("--impl-model", args.impl_model, IMPL_MODEL),
                                    ("--review-model", args.review_model, REVIEW_MODEL)):
            if value == phase1:
                ap.error(f"{flag} {value} is the phase-1 agent; E4 cells "
                         f"(minirocket_ridge) require {E4_IMPL_MODEL} / {E4_REVIEW_MODEL}")
    impl_model, review_model = args.impl_model, args.review_model

    jobs = max(1, min(args.jobs, settings.max_gpus))
    threads = max(1, settings.max_cores // jobs)
    if e4:
        # Print the exact detached launch command, with the real slugs, so the reported one
        # cannot drift from what actually runs.
        arms = " ".join(args.arms) if args.arms else "minirocket_ridge"
        print("final launch command (detached, PID in experiments/pids/):")
        print(
            f"cd {Path(__file__).resolve().parents[2]} && "
            f"TOR_CACHE={settings.cache_dir} TOR_MAX_CORES={settings.max_cores} "
            f"TOR_MAX_GPUS={settings.max_gpus} nohup {sys.executable} -m tor.signal.pilot "
            f"--arms {arms} --jobs {jobs} --timeout {int(args.timeout)} "
            f"--impl-model {impl_model or E4_IMPL_MODEL} "
            f"--review-model {review_model or E4_REVIEW_MODEL} "
            f"> experiments/logs/e4-minirocket.log 2>&1 & "
            f"echo $! > experiments/pids/e4-minirocket.pid"
        )
    gpu = isolated_runner(args.timeout, threads=threads, run_cfg=run_cell, kind="pilot")
    cpu = isolated_runner(args.timeout, device="cpu", threads=threads,
                          run_cfg=run_cell, kind="pilot")
    records = run_plan(
        cells,
        lambda arm: cpu if arm in CPU_ARMS else gpu,
        args.runlog,
        jobs=jobs,
        kind="pilot",
        post=split_ft_tabpfn,
        on_append=lambda rec: append_result(rec, args.results, exp_id=args.exp_id,
                                           impl_model=impl_model,
                                           review_model=review_model),
    )
    print(dict(Counter(rec.status for rec in records)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
