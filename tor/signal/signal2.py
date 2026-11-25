"""E1-E3 early-signal experiments (spec: experiments/specs/phase1-signal2.md).

Extends the pilot runner: same pilot datasets and frozen `splits/pilot/` splits, the same
seeded support draws, and the same held-out 30% of TRAIN. Official test splits are never
read here.

Cells:
- E1 grid/tuned: lr in GRID_LRS x epoch_multiplier in (1, 3) with inner 80/20 validation at
  fraction_1.0; the selected config is retrained on the full training portion ("tuned").
- E2 grid/tuned/probe/full for MOMENT-large and UniShape.
- E3 probe_random: frozen random-init probe, seeds 0-2.
Records are kind "signal2"; one compact line per record also goes to experiments/results.jsonl.
"""
from __future__ import annotations

import argparse
import fcntl
import gc
import hashlib
import json
import math
import os
import time
import traceback
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from tor.config import get_settings
from tor.cost import limit_threads, measure
from tor.data import load_train
from tor.models import get_adapter
from tor.models.base import Recipe
from tor.probes.memtime import _is_oom, isolated_runner
from tor.runlog import RunRecord, new_record, now_utc, read_all
from tor.signal.pilot import (
    HELDOUT_FRAC,
    PILOT_SPLIT_DIR,
    _check_preprocessed,
    _largest_pool_dataset,
    _run_probe,
    _validate_data,
)
from tor.signal.recipe import PILOT_WARMUP, PILOT_WD, floor_epochs
from tor.signal.run import (
    EVAL_BATCH,
    _budget_from_key,
    _predict,
    budget_key,
    run_plan,
)
from tor.splits import support_draw
from tor.train import _freeze_eval, train_epochs

KIND = "signal2"
EXPERIMENTS = ("E1", "E2", "E3")
MODELS_E1 = ("mantisv2", "moment-base")
MODELS_E2 = ("moment-large", "unishape")
MODELS_E3 = ("mantisv2", "moment-base", "chronos-bolt-base")
GRID_LRS = (3e-5, 1e-4, 3e-4)
GRID_MULTIPLIERS = (1, 3)
INNER_VAL_FRAC = 0.2
FULL_LR = 1e-4  # pilot `full` recipe learning rate
E3_SEEDS = (0, 1, 2)
S2_SEEDS = (0,)
ARMS = ("grid", "tuned", "probe", "full", "probe_random")
PROBE_TEXT = "StandardScaler + LogisticRegression(max_iter=1000)"
BASE_KEYS = frozenset({
    "model", "dataset", "budget", "arm", "seed", "grad_ckpt", "heldout_frac", "experiment",
})
RES_IMPL = "opencode-go/deepseek-v4.1-flash"
RES_REVIEW = "opencode-go/mimo-v2.6-pro"
RESULTS_PATH = Path(__file__).resolve().parents[2] / "experiments" / "results.jsonl"
STATUS_PATH = Path(__file__).resolve().parents[2] / "reports" / "signal2" / "model_status.json"


# ---------------------------------------------------------------- seeds / splits

def derive_seed(*parts) -> int:
    """Seed in the `tor/splits.py` format: sha256 of '|'.join(parts), first 8 bytes, big-endian."""
    text = "|".join(str(part) for part in parts)
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


def inner_seed(dataset: str, frac: float = INNER_VAL_FRAC) -> int:
    """Seed of the inner 80/20 split of one dataset's training portion (format of tor/splits.py)."""
    return derive_seed(dataset, "signal2-inner-val", frac)


def random_init_seed(cell_seed: int) -> int:
    """Seed of the E3 random re-initialisation, derived from the cell seed only."""
    return derive_seed("signal2-probe-random", cell_seed)


def inner_split(y, dataset: str, frac: float = INNER_VAL_FRAC) -> tuple[np.ndarray, np.ndarray]:
    """Sorted (fit_idx, val_idx): stratified per class over the training portion only.

    Val size per class is max(1, round(frac * n)) capped at n - 1 so every class keeps a
    fitting row. The draw uses one `numpy.random.default_rng` per dataset, classes in sorted
    label order (the ordering convention of `tor/splits.py`).
    """
    y = np.asarray(y)
    if not 0.0 < frac < 1.0:
        raise ValueError(f"inner validation fraction must be in (0, 1), got {frac!r}")
    rng = np.random.default_rng(inner_seed(dataset, frac))
    fit_parts, val_parts = [], []
    for label in sorted(np.unique(y).tolist()):
        members = np.flatnonzero(y == label)
        n = len(members)
        if n < 2:
            raise ValueError(f"{dataset}: class {label!r} has {n} row(s), need >= 2 for inner split")
        n_val = min(n - 1, max(1, round(frac * n)))
        val = rng.choice(members, size=n_val, replace=False)
        val_parts.append(val)
        fit_parts.append(np.setdiff1d(members, val))
    fit = np.sort(np.concatenate(fit_parts))
    val = np.sort(np.concatenate(val_parts))
    if len(np.intersect1d(fit, val)) or len(fit) + len(val) != len(y):
        raise ValueError(f"{dataset}: inner split is not a disjoint partition of the training portion")
    return fit, val


# ---------------------------------------------------------------- configs

def signal2_config(model: str, dataset: str, budget, arm: str, seed: int, experiment: str,
                   *, grad_ckpt: bool = False, lr: float | None = None,
                   epoch_multiplier: int | None = None, selected_lr: float | None = None,
                   selected_epochs: int | None = None) -> dict:
    """Stable config shape of one signal2 cell (the config hash is the resume key)."""
    if experiment not in EXPERIMENTS:
        raise ValueError(f"unknown experiment {experiment!r}")
    if arm not in ARMS:
        raise ValueError(f"unknown signal2 arm {arm!r}")
    if experiment == "E1" and (arm not in ("grid", "tuned") or model not in MODELS_E1):
        raise ValueError(f"E1 supports grid/tuned on {MODELS_E1}, got {arm!r} on {model!r}")
    if experiment == "E2" and (arm not in ("grid", "tuned", "probe", "full")
                               or model not in MODELS_E2):
        raise ValueError(f"E2 supports grid/tuned/probe/full on {MODELS_E2}, got {arm!r} on {model!r}")
    if experiment == "E3" and (arm != "probe_random" or model not in (*MODELS_E3, *MODELS_E2)):
        raise ValueError(f"E3 supports probe_random on {MODELS_E3 + MODELS_E2}, "
                         f"got {arm!r} on {model!r}")
    seeds = E3_SEEDS if experiment == "E3" else S2_SEEDS
    if seed not in seeds:
        raise ValueError(f"{experiment} seed must be one of {seeds}, got {seed!r}")
    cfg = {
        "model": model,
        "dataset": dataset,
        "budget": budget_key(budget),
        "arm": arm,
        "seed": seed,
        "grad_ckpt": bool(grad_ckpt),
        "heldout_frac": HELDOUT_FRAC,
        "experiment": experiment,
    }
    if arm == "grid":
        if lr is None or epoch_multiplier is None:
            raise ValueError("grid cells need lr and epoch_multiplier")
        cfg["lr"] = float(lr)
        cfg["epoch_multiplier"] = int(epoch_multiplier)
    elif arm == "tuned":
        if selected_lr is None or selected_epochs is None:
            raise ValueError("tuned cells need selected_lr and selected_epochs")
        cfg["selected_lr"] = float(selected_lr)
        cfg["selected_epochs"] = int(selected_epochs)
    return cfg


def grid_cells(models, datasets, budget, experiment: str) -> list[dict]:
    """The 6-config E1-style grid (3 lrs x 2 epoch multiples) per model and dataset."""
    return [
        signal2_config(model, dataset, budget, "grid", 0, experiment,
                       lr=lr, epoch_multiplier=multiplier)
        for model in models
        for dataset in datasets
        for lr in GRID_LRS
        for multiplier in GRID_MULTIPLIERS
    ]


def select_config(candidates: list[dict]) -> dict:
    """Highest best-epoch inner-val accuracy; ties: smaller lr, then fewer epochs."""
    usable = []
    for candidate in candidates:
        try:
            acc = float(candidate["best_inner_val_accuracy"])
            lr = float(candidate["lr"])
            epochs = int(candidate["epochs"])
            best_epoch = int(candidate["best_epoch"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (math.isfinite(acc) and math.isfinite(lr) and epochs > 0 and best_epoch > 0):
            continue
        usable.append({"lr": lr, "epochs": epochs, "best_epoch": best_epoch,
                       "best_inner_val_accuracy": acc})
    if not usable:
        raise ValueError("no usable grid candidate for selection")
    return min(usable, key=lambda c: (-c["best_inner_val_accuracy"], c["lr"], c["epochs"]))


def selection_from_records(records: list[RunRecord], model: str, dataset: str,
                           experiment: str) -> dict | None:
    """Selected config of one (model, dataset) from its 6 ok fraction_1.0 grid records."""
    candidates: dict[tuple, dict] = {}
    for rec in records:
        cfg = rec.config or {}
        if rec.kind != KIND or rec.status != "ok" or cfg.get("arm") != "grid":
            continue
        if cfg.get("experiment") != experiment or cfg.get("model") != model:
            continue
        if cfg.get("dataset") != dataset or cfg.get("budget") != "fraction_1.0":
            continue
        try:
            lr = float(cfg["lr"])
            multiplier = int(cfg["epoch_multiplier"])
            epochs = int(rec.extra["epochs"])
            best_epoch = int(rec.extra["best_epoch"])
            acc = float(rec.extra["best_inner_val_accuracy"])
        except (KeyError, TypeError, ValueError):
            continue
        if lr not in GRID_LRS or multiplier not in GRID_MULTIPLIERS:
            continue
        if not all(math.isfinite(v) for v in (acc, lr)):
            continue
        candidates[(lr, multiplier)] = {"lr": lr, "epochs": epochs, "best_epoch": best_epoch,
                                        "best_inner_val_accuracy": acc}
    if set(candidates) != {(lr, m) for lr in GRID_LRS for m in GRID_MULTIPLIERS}:
        return None  # the full 6-config grid is not recorded yet
    return select_config(list(candidates.values()))


def tuned_cells(models, datasets, experiment: str, records: list[RunRecord]) -> list[dict]:
    """Retrain cells for both budgets; per_class_5 reuses the fraction_1.0 selection."""
    cells = []
    for model in models:
        for dataset in datasets:
            selection = selection_from_records(records, model, dataset, experiment)
            if selection is None:
                continue
            for budget in (("fraction", 1.0), ("per_class", 5)):
                cells.append(signal2_config(
                    model, dataset, budget, "tuned", 0, experiment,
                    selected_lr=selection["lr"], selected_epochs=selection["best_epoch"],
                ))
    return cells


# ---------------------------------------------------------------- model adapters

def make_adapter(model: str):
    """Adapter for one signal2 model (registry names match the pilot names)."""
    return get_adapter(model)()


def e2_status() -> dict[str, dict]:
    """Availability of the E2 models, as (available, reason) dicts."""
    status = {}
    for model in MODELS_E2:
        try:
            ok, reason = get_adapter(model).is_available()
        except Exception as e:  # noqa: BLE001 - unregistered adapter is a missing model
            ok, reason = False, f"adapter unavailable: {type(e).__name__}: {e}"
        status[model] = {"available": bool(ok), "reason": "" if ok else str(reason)}
    return status


def write_model_status(status: dict[str, dict], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"checked_at": now_utc(), "models": status}
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def loaded_e2_models(status: dict[str, dict]) -> tuple[str, ...]:
    return tuple(model for model in MODELS_E2 if status.get(model, {}).get("available"))


def e3_models(status: dict[str, dict]) -> tuple[str, ...]:
    """E3 base models plus the E2 models that can actually be loaded."""
    return MODELS_E3 + loaded_e2_models(status)


# ---------------------------------------------------------------- cell execution

def _load_split(dataset: str) -> tuple[np.ndarray, np.ndarray]:
    data = json.loads((PILOT_SPLIT_DIR / f"{dataset}.json").read_text())
    return np.asarray(data["pool"], dtype=int), np.asarray(data["heldout"], dtype=int)


def _expected_keys(arm: str) -> frozenset:
    if arm == "grid":
        return BASE_KEYS | {"lr", "epoch_multiplier"}
    if arm == "tuned":
        return BASE_KEYS | {"selected_lr", "selected_epochs"}
    return BASE_KEYS


def _validate_cfg(cfg: dict) -> None:
    arm = cfg.get("arm")
    if arm not in ARMS:
        raise ValueError(f"unknown signal2 arm {arm!r}")
    expected = _expected_keys(arm)
    if set(cfg) != expected:
        raise ValueError(f"signal2 config for arm {arm!r} must have exactly {sorted(expected)}, "
                         f"got {sorted(cfg)}")
    if cfg["heldout_frac"] != HELDOUT_FRAC:
        raise ValueError(f"signal2 heldout_frac must be {HELDOUT_FRAC}")
    signal2_config(
        cfg["model"], cfg["dataset"], _budget_from_key(cfg["budget"]), arm, cfg["seed"],
        cfg["experiment"], grad_ckpt=cfg["grad_ckpt"],
        lr=cfg.get("lr"), epoch_multiplier=cfg.get("epoch_multiplier"),
        selected_lr=cfg.get("selected_lr"), selected_epochs=cfg.get("selected_epochs"),
    )


def _restore_train(model) -> None:
    """Undo the eval() of an inner-validation pass (frozen submodules stay in eval)."""
    model.train()
    _freeze_eval(model)


def _inner_accuracy(model, X, y, dev) -> float:
    pred = np.asarray(_predict(model, X, dev))
    return float((pred == y.detach().cpu().numpy()).mean())


def _embed_checked(adapter, X: torch.Tensor, dev, dataset: str) -> np.ndarray:
    """Embedding with the E3 sanity checks: finite and non-constant, per batch."""
    backbone = getattr(adapter, "_backbone", None)
    if backbone is not None:
        backbone.to(dev)
    chunks = []
    for i in range(0, len(X), EVAL_BATCH):
        batch = X[i:i + EVAL_BATCH]
        feats = adapter.embed(batch.to(dev)).float()
        if feats.ndim != 2 or len(feats) != len(batch):
            raise ValueError(f"{dataset}: random-init embedding has shape {tuple(feats.shape)}, "
                             f"expected ({len(batch)}, d)")
        if not torch.isfinite(feats).all():
            raise ValueError(f"{dataset}: random-init embedding contains non-finite values")
        if (feats.std(dim=1, unbiased=False) <= 0).any():
            raise ValueError(f"{dataset}: random-init embedding is constant")
        chunks.append(feats.cpu())
    return torch.cat(chunks).numpy()


def _train_and_score(cfg, adapter, Xtr, ytr, Xho, yho, n_classes, dev, extra, progress, *,
                     lr: float, epochs: int, val_rows=None):
    """Full fine-tune (pilot recipe shape) then score the held-out 30%.

    With `val_rows=(fit_idx, val_idx)` the model trains on the inner 80% and its inner-val
    accuracy is recorded every epoch; otherwise it trains on every support row.
    """
    dataset = cfg["dataset"]
    adapter.load("pretrained")
    Xtr_t = _check_preprocessed(adapter, Xtr, len(ytr), dataset)
    Xho_t = _check_preprocessed(adapter, Xho, len(yho), dataset)
    if Xtr_t.shape[1:] != Xho_t.shape[1:]:
        raise ValueError(f"{dataset}: support/held-out preprocessed shapes differ")
    batch_size = int(adapter.default_recipe().batch_size)
    epochs = int(epochs)
    if epochs <= 0:
        raise ValueError(f"{dataset}: epochs must be positive, got {epochs}")
    recipe = Recipe(lr=float(lr), weight_decay=PILOT_WD, epochs=epochs, batch_size=batch_size,
                    warmup_frac=PILOT_WARMUP, schedule="warmup_cosine")
    model = adapter.classifier(n_classes, "full", 1, int(Xtr_t.shape[-1]),
                               grad_ckpt=cfg["grad_ckpt"], seed=cfg["seed"])
    inner: list[float] = []
    callback = None
    if val_rows is not None:
        fit_idx, val_idx = val_rows
        Xval = Xtr_t[val_idx].to(dev)
        yval = torch.as_tensor(ytr[val_idx], dtype=torch.long)
        Xfit = Xtr_t[fit_idx]
        yfit = ytr[fit_idx]

        def callback(res):
            inner.append(_inner_accuracy(model, Xval, yval, dev))
            _restore_train(model)
            if progress is not None:
                progress({"epoch_times_s": list(res.epoch_times_s),
                          "inner_val_accuracy": list(inner)})
    else:
        Xfit, yfit = Xtr_t, ytr
    result = train_epochs(model, Xfit, torch.as_tensor(yfit, dtype=torch.long), recipe, epochs,
                          str(dev), on_epoch=callback, seed=cfg["seed"])
    extra["recipe"] = {"lr": recipe.lr, "wd": recipe.weight_decay, "warmup": recipe.warmup_frac,
                       "schedule": recipe.schedule, "batch_size": batch_size, "epochs": epochs}
    extra["epochs"] = epochs
    extra["losses"] = [float(value) for value in result.losses]
    extra["epoch_times_s"] = [float(value) for value in result.epoch_times_s]
    extra["initial_loss"] = float(result.losses[0]) if result.losses else None
    # The last epoch's callback fires before diverged is recorded: keep completed epochs only.
    if result.diverged:
        inner = inner[: max(0, len(result.losses) - 1)]
    if result.diverged:
        return None, "diverged", inner, result
    pred = _predict(model, Xho_t, dev)
    if np.asarray(pred).shape != (len(yho),):
        raise ValueError(f"{dataset}: classifier predictions have invalid shape")
    return pred, "ok", inner, result


def _run_grid(cfg, adapter, Xtr, ytr, Xho, yho, n_classes, dev, extra, progress):
    batch_size = int(adapter.default_recipe().batch_size)
    epochs = int(cfg["epoch_multiplier"]) * floor_epochs(len(ytr), batch_size)
    val_rows = None
    if cfg["budget"] == "fraction_1.0":
        fit_idx, val_idx = inner_split(ytr, cfg["dataset"])
        val_rows = (fit_idx, val_idx)
        extra["inner_val"] = {"frac": INNER_VAL_FRAC, "seed": inner_seed(cfg["dataset"]),
                              "n_train": int(len(fit_idx)), "n_val": int(len(val_idx))}
    pred, status, inner, _result = _train_and_score(
        cfg, adapter, Xtr, ytr, Xho, yho, n_classes, dev, extra, progress,
        lr=cfg["lr"], epochs=epochs, val_rows=val_rows,
    )
    if inner:
        extra["inner_val_accuracy"] = [float(value) for value in inner]
        best = int(np.argmax(inner))
        extra["best_inner_val_accuracy"] = float(inner[best])
        extra["best_epoch"] = best + 1
    return pred, status


def _run_tuned(cfg, adapter, Xtr, ytr, Xho, yho, n_classes, dev, extra, progress):
    extra["selection"] = {"lr": float(cfg["selected_lr"]),
                          "epochs": int(cfg["selected_epochs"]),
                          "source_budget": "fraction_1.0"}
    pred, status, _inner, _result = _train_and_score(
        cfg, adapter, Xtr, ytr, Xho, yho, n_classes, dev, extra, progress,
        lr=cfg["selected_lr"], epochs=cfg["selected_epochs"],
    )
    return pred, status


def _run_full(cfg, adapter, Xtr, ytr, Xho, yho, n_classes, dev, extra, progress):
    batch_size = int(adapter.default_recipe().batch_size)
    epochs = floor_epochs(len(ytr), batch_size)
    pred, status, _inner, _result = _train_and_score(
        cfg, adapter, Xtr, ytr, Xho, yho, n_classes, dev, extra, progress,
        lr=FULL_LR, epochs=epochs,
    )
    return pred, status


def _run_probe_random(cfg, adapter, Xtr, ytr, Xho, yho, dev, extra):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    seed = random_init_seed(cfg["seed"])
    adapter.load(("random", seed))
    extra["random_init_seed"] = seed
    Xtr_t = _check_preprocessed(adapter, Xtr, len(ytr), cfg["dataset"])
    Xho_t = _check_preprocessed(adapter, Xho, len(yho), cfg["dataset"])
    Ftr = _embed_checked(adapter, Xtr_t, dev, cfg["dataset"])
    Fho = _embed_checked(adapter, Xho_t, dev, cfg["dataset"])
    if (Ftr.ndim != 2 or Fho.ndim != 2 or len(Ftr) != len(ytr)
            or len(Fho) != len(yho) or Ftr.shape[1] != Fho.shape[1]):
        raise ValueError(f"{cfg['dataset']}: random-init probe embeddings have invalid shapes")
    scaler = StandardScaler().fit(Ftr)
    clf = LogisticRegression(max_iter=1000, random_state=cfg["seed"])
    clf.fit(scaler.transform(Ftr), ytr)
    extra["probe"] = PROBE_TEXT
    return clf.predict(scaler.transform(Fho)), "ok"


def _run_id(cfg: dict) -> str:
    tag = cfg["arm"]
    if tag == "grid":
        tag = f"grid-lr{cfg['lr']:g}-x{cfg['epoch_multiplier']}"
    elif tag == "tuned":
        tag = f"tuned-lr{cfg['selected_lr']:g}-e{cfg['selected_epochs']}"
    return (f"signal2-{cfg['dataset']}-{cfg['budget']}-{tag}-{cfg['seed']}-"
            f"{int(time.time() * 1000)}")


def run_cell(cfg: dict, device: str, gpu_index: int | None = None, progress=None) -> RunRecord:
    """Run one signal2 cell on its frozen support rows and score its held-out TRAIN rows."""
    _validate_cfg(cfg)
    dataset, arm = cfg["dataset"], cfg["arm"]
    budget = _budget_from_key(cfg["budget"])

    X, y = load_train(dataset)
    pool, held = _load_split(dataset)
    X, y, pool, held = _validate_data(X, y, pool, held, dataset)
    if X.shape[1] != 1:
        raise ValueError(f"{dataset}: signal2 adapters require univariate TRAIN data, "
                         f"got {X.shape[1]} channels")
    if not np.isfinite(X).all():
        raise ValueError(f"{dataset}: TRAIN data contains non-finite values")
    classes = np.unique(y)
    yi = np.searchsorted(classes, y)
    if len(classes) == 0 or not np.array_equal(classes[yi], y):
        raise ValueError(f"{dataset}: labels cannot be mapped to sorted class indices")
    tr = pool[support_draw(y[pool], budget, cfg["seed"], dataset)]
    ytr, yho = yi[tr], yi[held]
    extra = {
        "n_train": int(len(tr)),
        "n_heldout": int(len(held)),
        "n_classes": int(len(classes)),
        "device": str(device),
        "support_draw": cfg["seed"],
    }
    dev = torch.device(device)
    status = "ok"
    with measure(gpu_index if dev.type == "cuda" else None) as cost:
        try:
            adapter = make_adapter(cfg["model"])
            if arm in ("grid", "tuned", "full"):
                runner = {"grid": _run_grid, "tuned": _run_tuned, "full": _run_full}[arm]
                pred, status = runner(cfg, adapter, X[tr], ytr, X[held], yho, len(classes),
                                      dev, extra, progress)
            elif arm == "probe":
                pred, status = _run_probe(cfg, adapter, X[tr], ytr, X[held], dev, extra)
            else:
                pred, status = _run_probe_random(cfg, adapter, X[tr], ytr, X[held], yho, dev, extra)
            if pred is not None:
                pred = np.asarray(pred)
                if pred.shape != (len(yho),):
                    raise ValueError(f"{dataset}: arm returned predictions with shape {pred.shape}")
                if (not np.issubdtype(pred.dtype, np.integer) or np.any(pred < 0)
                        or np.any(pred >= len(classes))):
                    raise ValueError(f"{dataset}: arm returned invalid class indices")
            extra["accuracy"] = None if pred is None else float((pred == yho).mean())
        except Exception as e:  # noqa: BLE001 - every failure becomes a record
            status = "oom" if _is_oom(e) else "error"
            extra["error"] = f"{type(e).__name__}: {str(e)[:1000]}"
            if status == "error":
                extra["traceback_tail"] = traceback.format_exc()[-1500:]
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return new_record(_run_id(cfg), KIND, cfg, status, cost=cost.to_dict(), extra=extra)


# ---------------------------------------------------------------- driver

def _config_key(config: dict) -> str:
    return json.dumps({k: v for k, v in config.items() if k != "grad_ckpt"},
                      sort_keys=True, separators=(",", ":"))


def oom_retry_cells(runlog: Path) -> list[dict]:
    """One grad-checkpoint retry per latest uncheckpointed OOM signal2 cell."""
    latest: dict[str, RunRecord] = {}
    for rec in read_all(Path(runlog)):
        if rec.kind != KIND:
            continue
        latest[_config_key(rec.config)] = rec
    retries = []
    for rec in latest.values():
        if rec.status != "oom" or rec.config.get("grad_ckpt", False):
            continue
        retries.append({**rec.config, "grad_ckpt": True})
    return retries


def append_result(rec: RunRecord, path: Path) -> None:
    """Append the compact project-level result line, serialized under an exclusive flock."""
    status = rec.status if rec.status in ("ok", "oom", "error") else "error"
    notes = f"runlog run_id={rec.run_id}"
    if status != rec.status:
        notes += f"; original_status={rec.status}"
    gpu = rec.cost.get("gpu_model")
    if gpu is None and rec.extra.get("device") not in (None, "cpu"):
        gpu = rec.extra.get("device")
    line = {
        "run_id": rec.run_id,
        "exp_id": "phase1-signal2",
        "timestamp": rec.started,
        "gpu": gpu,
        "models": {"impl": RES_IMPL, "review": RES_REVIEW},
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


def first_pass_cells(datasets: list[str], only, status: dict) -> list[dict]:
    """Grid cells: E1/E2 fraction_1.0 (selection) and E1 per_class_5 (scored, no inner val)."""
    cells: list[dict] = []
    if "E1" in only:
        cells += grid_cells(MODELS_E1, datasets, ("fraction", 1.0), "E1")
        cells += grid_cells(MODELS_E1, datasets, ("per_class", 5), "E1")
    if "E2" in only:
        cells += grid_cells(loaded_e2_models(status), datasets, ("fraction", 1.0), "E2")
    return cells


def dependent_cells(datasets: list[str], only, runlog: Path, status: dict) -> list[dict]:
    """Cells built after the grid pass: tuned retrains and E2 probe/full arms."""
    records = [rec for rec in read_all(Path(runlog)) if rec.kind == KIND]
    cells: list[dict] = []
    if "E1" in only:
        cells += tuned_cells(MODELS_E1, datasets, "E1", records)
    if "E2" in only:
        models = loaded_e2_models(status)
        for model in models:
            for dataset in datasets:
                for budget in (("fraction", 1.0), ("per_class", 5)):
                    cells.append(signal2_config(model, dataset, budget, "probe", 0, "E2"))
                    cells.append(signal2_config(model, dataset, budget, "full", 0, "E2"))
        cells += tuned_cells(models, datasets, "E2", records)
    return cells


def probe_random_cells(datasets: list[str], only, status: dict,
                       seeds=E3_SEEDS) -> list[dict]:
    if "E3" not in only:
        return []
    return [
        signal2_config(model, dataset, budget, "probe_random", seed, "E3")
        for model in e3_models(status)
        for dataset in datasets
        for budget in (("fraction", 1.0), ("per_class", 5))
        for seed in seeds
    ]


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    limit_threads(settings.max_cores)
    ap = argparse.ArgumentParser(description=__doc__)
    run_mode = ap.add_mutually_exclusive_group()
    run_mode.add_argument("--dry-run", action="store_true",
                          help="largest-pool dataset, seed 0, every E1-E3 cell incl. selection/retrain")
    run_mode.add_argument("--oom-retry", action="store_true",
                          help="one grad_ckpt=True retry per latest uncheckpointed OOM cell")
    ap.add_argument("--only", action="append", choices=EXPERIMENTS, default=None,
                    help="repeatable experiment filter; default all of E1, E2, E3")
    ap.add_argument("--jobs", type=int, default=1,
                    help="concurrent children (clamped to [1, TOR_MAX_GPUS])")
    ap.add_argument("--timeout", type=float, default=7200, help="per-cell seconds")
    ap.add_argument("--runlog", type=Path, default=settings.runlog_path)
    ap.add_argument("--results", type=Path, default=RESULTS_PATH)
    ap.add_argument("--status", type=Path, default=STATUS_PATH)
    args = ap.parse_args(argv)
    only = tuple(args.only or EXPERIMENTS)

    datasets = json.loads((PILOT_SPLIT_DIR / "datasets.json").read_text())["datasets"]
    status = e2_status()
    write_model_status(status, args.status)

    jobs = max(1, min(args.jobs, settings.max_gpus))
    threads = max(1, settings.max_cores // jobs)
    gpu = isolated_runner(args.timeout, threads=threads, run_cfg=run_cell, kind=KIND)

    def run(cells: list[dict]) -> list[RunRecord]:
        return run_plan(
            cells, lambda _arm: gpu, args.runlog, jobs=jobs, kind=KIND,
            on_append=lambda rec: append_result(rec, args.results),
        )

    records: list[RunRecord] = []
    if args.oom_retry:
        records += run(oom_retry_cells(args.runlog))
    elif args.dry_run:
        dataset = _largest_pool_dataset(list(datasets), PILOT_SPLIT_DIR)
        dry = [dataset]
        records += run(first_pass_cells(dry, only, status))
        records += run(dependent_cells(dry, only, args.runlog, status))
        records += run(probe_random_cells(dry, only, status, seeds=(0,)))
    else:
        records += run(first_pass_cells(list(datasets), only, status))
        records += run(dependent_cells(list(datasets), only, args.runlog, status))
        records += run(probe_random_cells(list(datasets), only, status))
    print(dict(Counter(rec.status for rec in records)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
