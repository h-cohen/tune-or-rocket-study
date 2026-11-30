"""E1-E3 early-signal experiments (spec: experiments/specs/phase1-signal2.md).

Extends the pilot runner: same pilot datasets and frozen `splits/pilot/` splits, the same
seeded support draws, and the same held-out 30% of TRAIN. Official test splits are never
read here.

Cells:
- E1 grid/tuned: lr in GRID_LRS x epoch_multiplier in (1, 3) with inner 80/20 validation at
  fraction_1.0; the selected config is retrained on the full training portion ("tuned").
- E2 grid/tuned/probe/full for MOMENT-large and UniShape.
- E3 probe_random: frozen random-init probe, seeds 0-2.
- E1b grid-only completion of the tuning sweep (spec addendum 2026-11-26): chronos-bolt-base at
  both budgets, moment-large and unishape at per_class_5 (their fraction_1.0 grid cells are E2
  records and are reused, not rerun). No inner-validation selection and no retrain.
- E1c full-data grid (spec addendum 2026-11-27): mantisv2, moment-base, moment-large and unishape
  grid at fraction_1.0 trained on 100% of the training pool (no inner split), so the paper's
  full-data oracle is not limited by the inner-80% E1/E2 cells. No selection and no retrain.
- E2b (spec addendum 2026-11-27): pilot arms (head, LoRA, full) for moment-large and unishape at
  seeds 0-2 and the probe at seeds 1-2, both budgets. Seed-0 probe/full cells already exist as E2
  records with the same recipe and are reused, never rerun. `full` also emits the derived
  fine-tuned TabPFN arm as its own record, exactly as the pilot does.
- E2c (spec addendum 2026-11-30): the E2 models' `full` seed-0 cells (both budgets, 20 datasets)
  rerun with the identical E2b cell, so the derived `ft_tabpfn` seed-0 cells exist. The cells keep
  the E2 config, so the new record supersedes the older E2 record by the latest-record rule
  instead of adding a second cell identity; the pass therefore force-reruns all of them.
- `--retry-failed` (modifier): the latest `error`/`oom` cell of each selected experiment rerun with
  the second-stage accumulation ladder on its original config. Needed because a cell whose latest
  record is `error` is unreachable otherwise: the plain plan skips it (its config hash has an
  earlier `oom` record, which counts as done) and `--oom-retry-accum` targets latest-`oom` cells.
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
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch

from tor.config import get_settings
from tor.cost import limit_threads, measure
from tor.data import load_train
from tor.models import get_adapter
from tor.models.base import Recipe
from tor.probes.memtime import _is_oom, isolated_runner
from tor.runlog import RunRecord, append, new_record, now_utc, read_all
from tor.signal.pilot import (
    HELDOUT_FRAC,
    PILOT_SPLIT_DIR,
    _check_preprocessed,
    _largest_pool_dataset,
    _run_ft_tabpfn,
    _run_probe,
    _validate_data,
    split_ft_tabpfn,
)
from tor.signal.recipe import PILOT_WARMUP, PILOT_WD, floor_epochs, pilot_recipe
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
E1B = "E1b"
E1C = "E1c"
E2B = "E2b"
E2C = "E2c"
ALL_EXPERIMENTS = (*EXPERIMENTS, E1B, E1C, E2B, E2C)
MODELS_E1 = ("mantisv2", "moment-base")
MODELS_E2 = ("moment-large", "unishape")
MODELS_E2B = MODELS_E2
MODELS_E3 = ("mantisv2", "moment-base", "chronos-bolt-base")
MODELS_E1B = ("chronos-bolt-base", *MODELS_E2)
# E1c: full-data fraction_1.0 grid for the models whose E1/E2 grid used the inner 80%.
MODELS_E1C = (*MODELS_E1, *MODELS_E2)
# E1b budgets per model: the fraction_1.0 grid of the E2 models already exists (E2 records).
E1B_BUDGETS = {
    "chronos-bolt-base": ("fraction_1.0", "per_class_5"),
    "moment-large": ("per_class_5",),
    "unishape": ("per_class_5",),
}
GRID_LRS = (3e-5, 1e-4, 3e-4)
GRID_MULTIPLIERS = (1, 3)
INNER_VAL_FRAC = 0.2
E3_SEEDS = (0, 1, 2)
S2_SEEDS = (0,)
# E2b: the pilot arms (head, LoRA, full) for three seeds and the probe for seeds 1-2; the
# seed-0 probe and full cells already exist as E2 records and are reused, never rerun.
E2B_SEEDS = (0, 1, 2)
E2B_PROBE_SEEDS = (1, 2)
E2B_FT_ARMS = ("head", "lora", "full")
# E2c: the E2 models' `full` seed-0 cells rerun with the E2b cell semantics so the derived
# `ft_tabpfn` seed-0 arm exists. The cells keep the E2 config (experiment "E2"): the rerun
# supersedes the older E2 record under the latest-record rule instead of adding a new identity.
E2C_SEEDS = (0,)
E2C_ARM = "full"
E2C_CONFIG_EXPERIMENT = "E2"
# `--retry-failed`: latest records that a rerun can still resolve (a `diverged` cell is a result,
# not a failure, and already counts as done).
RETRY_STATUSES = ("error", "oom")
ARMS = ("grid", "tuned", "probe", "head", "lora", "full", "probe_random")
# Micro-batch divisors tried by the second OOM recovery, in order. Measured on
# unishape/HandOutlines fraction_1.0 (512-row logical batch, 677+1 tokens, RTX 2080 Ti
# 10.57 GiB usable, probe 2026-11-27, experiments/reviews/phase1-signal2_fix4.md): the
# retained activations of the split step are k-independent (token-embedding chunks
# ~2.95 GiB + full-batch pre-transformer stage ~2.13 GiB), so only the chunked
# transformer's per-micro-batch attention transient (~14 MiB/row) shrinks with k. k=8
# (micro 64) still OOMs on the 898 MiB attention softmax; k=16 peaks at 8921 MiB,
# k=32 at 8195 MiB, k=64 at 7651 MiB. The ladder therefore extends to 64.
ACCUM_KS = (2, 4, 8, 16, 32, 64)
PROBE_TEXT = "StandardScaler + LogisticRegression(max_iter=1000)"
# Provenance of the second OOM recovery: training runs the model's exact stage split at k
# micro-batches per logical batch (batch-coupled stages and the head stay full-batch; one
# optimizer step per logical batch).
OOM_ACCUM_METHOD = "stage_split"
OOM_ACCUM_NOTE = ("micro-batched per-row stages; full-batch BatchNorm head; "
                  "chunked stages redraw dropout masks")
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
    if experiment not in ALL_EXPERIMENTS:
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
    if experiment == E1B:
        if arm != "grid" or model not in E1B_BUDGETS:
            raise ValueError(f"E1b supports grid only on {MODELS_E1B}, got {arm!r} on {model!r}")
        if budget_key(budget) not in E1B_BUDGETS[model]:
            raise ValueError(f"E1b {model} supports budgets {E1B_BUDGETS[model]}, "
                             f"got {budget_key(budget)!r}")
    if experiment == E1C:
        if arm != "grid" or model not in MODELS_E1C:
            raise ValueError(f"E1c supports grid only on {MODELS_E1C}, got {arm!r} on {model!r}")
        if budget_key(budget) != "fraction_1.0":
            raise ValueError(f"E1c supports fraction_1.0 only, got {budget_key(budget)!r}")
    if experiment == E2B:
        if arm not in (*E2B_FT_ARMS, "probe") or model not in MODELS_E2B:
            raise ValueError(f"E2b supports head/lora/full/probe on {MODELS_E2B}, "
                             f"got {arm!r} on {model!r}")
    if experiment == "E3":
        seeds = E3_SEEDS
    elif experiment == E2B:
        seeds = E2B_PROBE_SEEDS if arm == "probe" else E2B_SEEDS
    else:
        seeds = S2_SEEDS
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


def _accum_batches(oom_accum: dict | None, batch_size: int,
                   total_batch: int = EVAL_BATCH) -> tuple[int, int | None, int]:
    """(k, micro-batch, eval batch) of a second-stage OOM recovery; (1, None, EVAL_BATCH) off."""
    if oom_accum is None:
        return 1, None, total_batch
    k = int(oom_accum["k"])
    if k < 2:
        raise ValueError(f"oom accumulation factor must be >= 2, got {k!r}")
    return k, max(1, int(batch_size) // k), max(1, int(total_batch) // k)


def _inner_accuracy(model, X, y, dev, batch: int = EVAL_BATCH) -> float:
    pred = np.asarray(_predict(model, X, dev, batch=batch))
    return float((pred == y.detach().cpu().numpy()).mean())


def _embed_checked(adapter, X: torch.Tensor, dev, dataset: str,
                   batch: int = EVAL_BATCH) -> np.ndarray:
    """Embedding with the E3 sanity checks: finite and non-constant, per batch."""
    backbone = getattr(adapter, "_backbone", None)
    if backbone is not None:
        backbone.to(dev)
    chunks = []
    for i in range(0, len(X), batch):
        one = X[i:i + batch]
        feats = adapter.embed(one.to(dev)).float()
        if feats.ndim != 2 or len(feats) != len(one):
            raise ValueError(f"{dataset}: random-init embedding has shape {tuple(feats.shape)}, "
                             f"expected ({len(one)}, d)")
        if not torch.isfinite(feats).all():
            raise ValueError(f"{dataset}: random-init embedding contains non-finite values")
        if (feats.std(dim=1, unbiased=False) <= 0).any():
            raise ValueError(f"{dataset}: random-init embedding is constant")
        chunks.append(feats.cpu())
    return torch.cat(chunks).numpy()


def _train_and_score(cfg, adapter, Xtr, ytr, Xho, yho, n_classes, dev, extra, progress, *,
                     lr: float, epochs: int, val_rows=None, oom_accum=None,
                     mode: str = "full", derive_ft: bool = False):
    """Full fine-tune (pilot recipe shape) then score the held-out 30%.

    With `val_rows=(fit_idx, val_idx)` the model trains on the inner 80% and its inner-val
    accuracy is recorded every epoch; otherwise it trains on every support row.
    `oom_accum` (second OOM recovery) keeps the logical batch and schedule but runs the
    model's exact `accum_stages()` split in `k` micro-batches (batch-coupled stages and
    the head stay full-batch; one optimizer step per logical batch), switches the
    adapter's gradient checkpointing on when it supports it (chunking only otherwise),
    and shrinks the eval/embedding batch as well.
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
    k, micro_batch, eval_batch = _accum_batches(oom_accum, batch_size)
    # Runtime override only: the recovery never changes the cell's config. Checkpointing is
    # switched on when the adapter supports it; models without support recover by chunking.
    ckpt = bool(cfg["grad_ckpt"]) or (oom_accum is not None
                                      and bool(getattr(adapter, "supports_grad_ckpt", False)))
    if oom_accum is not None:
        # Recorded before training so a repeated OOM escalates k instead of restarting at 2.
        extra["oom_accum"] = {"k": k, "batch_size": batch_size, "micro_batch": micro_batch,
                              "eval_batch": eval_batch, "grad_ckpt": ckpt,
                              "method": OOM_ACCUM_METHOD, "note": OOM_ACCUM_NOTE}
    recipe = Recipe(lr=float(lr), weight_decay=PILOT_WD, epochs=epochs, batch_size=batch_size,
                    warmup_frac=PILOT_WARMUP, schedule="warmup_cosine")
    model = adapter.classifier(n_classes, mode, 1, int(Xtr_t.shape[-1]),
                               grad_ckpt=ckpt, seed=cfg["seed"])
    inner: list[float] = []
    callback = None
    if val_rows is not None:
        fit_idx, val_idx = val_rows
        Xval = Xtr_t[val_idx].to(dev)
        yval = torch.as_tensor(ytr[val_idx], dtype=torch.long)
        Xfit = Xtr_t[fit_idx]
        yfit = ytr[fit_idx]

        def callback(res):
            inner.append(_inner_accuracy(model, Xval, yval, dev, batch=eval_batch))
            _restore_train(model)
            if progress is not None:
                progress({"epoch_times_s": list(res.epoch_times_s),
                          "inner_val_accuracy": list(inner)})
    else:
        Xfit, yfit = Xtr_t, ytr
    result = train_epochs(model, Xfit, torch.as_tensor(yfit, dtype=torch.long), recipe, epochs,
                          str(dev), on_epoch=callback, seed=cfg["seed"], accum_steps=k,
                          micro_batch=micro_batch)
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
    pred = _predict(model, Xho_t, dev, batch=eval_batch)
    if np.asarray(pred).shape != (len(yho),):
        raise ValueError(f"{dataset}: classifier predictions have invalid shape")
    if derive_ft:
        # Same nested arm as the pilot `full` cell; a TabPFN failure never erases the full result.
        _run_ft_tabpfn(adapter, model, Xtr_t, ytr, Xho_t, yho, n_classes, dev, extra,
                       batch=eval_batch)
    return pred, "ok", inner, result


def _run_grid(cfg, adapter, Xtr, ytr, Xho, yho, n_classes, dev, extra, progress, oom_accum=None):
    batch_size = int(adapter.default_recipe().batch_size)
    epochs = int(cfg["epoch_multiplier"]) * floor_epochs(len(ytr), batch_size)
    val_rows = None
    # E1b/E1c are grid-only (no selection): they never hold out an inner validation split.
    if cfg["budget"] == "fraction_1.0" and cfg["experiment"] not in (E1B, E1C):
        fit_idx, val_idx = inner_split(ytr, cfg["dataset"])
        val_rows = (fit_idx, val_idx)
        extra["inner_val"] = {"frac": INNER_VAL_FRAC, "seed": inner_seed(cfg["dataset"]),
                              "n_train": int(len(fit_idx)), "n_val": int(len(val_idx))}
    pred, status, inner, _result = _train_and_score(
        cfg, adapter, Xtr, ytr, Xho, yho, n_classes, dev, extra, progress,
        lr=cfg["lr"], epochs=epochs, val_rows=val_rows, oom_accum=oom_accum,
    )
    if inner:
        extra["inner_val_accuracy"] = [float(value) for value in inner]
        best = int(np.argmax(inner))
        extra["best_inner_val_accuracy"] = float(inner[best])
        extra["best_epoch"] = best + 1
    return pred, status


def _run_tuned(cfg, adapter, Xtr, ytr, Xho, yho, n_classes, dev, extra, progress, oom_accum=None):
    extra["selection"] = {"lr": float(cfg["selected_lr"]),
                          "epochs": int(cfg["selected_epochs"]),
                          "source_budget": "fraction_1.0"}
    pred, status, _inner, _result = _train_and_score(
        cfg, adapter, Xtr, ytr, Xho, yho, n_classes, dev, extra, progress,
        lr=cfg["selected_lr"], epochs=cfg["selected_epochs"], oom_accum=oom_accum,
    )
    return pred, status


def _run_full(cfg, adapter, Xtr, ytr, Xho, yho, n_classes, dev, extra, progress, oom_accum=None):
    """E2 `full` cells (and so E2c): exactly the E2b `full` cell, including the derived arm.

    Identical to `_run_e2b` for arm `full` — the pilot `full` recipe and its nested fine-tuned
    TabPFN evaluation, which the split hook turns into the derived `ft_tabpfn` record. E2c
    deliberately runs the same cell as E2b so the derived seed-0 arm matches seeds 1-2.
    """
    return _run_e2b(cfg, adapter, Xtr, ytr, Xho, yho, n_classes, dev, extra, progress,
                    oom_accum=oom_accum)


def _run_e2b(cfg, adapter, Xtr, ytr, Xho, yho, n_classes, dev, extra, progress, oom_accum=None):
    """E2b pilot semantics: the arm's own pilot learning rate and the pilot epoch floor.

    Identical to `tor/signal/pilot.py` `_run_finetune` for head/LoRA/full (including the nested
    fine-tuned TabPFN arm of `full`), plus the second OOM recovery.
    """
    arm = cfg["arm"]
    batch_size = int(adapter.default_recipe().batch_size)
    recipe, epochs = pilot_recipe(arm, len(ytr), batch_size)
    pred, status, _inner, _result = _train_and_score(
        cfg, adapter, Xtr, ytr, Xho, yho, n_classes, dev, extra, progress,
        lr=recipe.lr, epochs=epochs, oom_accum=oom_accum, mode=arm,
        derive_ft=(arm == "full"),
    )
    return pred, status


def _run_probe_random(cfg, adapter, Xtr, ytr, Xho, yho, dev, extra, oom_accum=None):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    seed = random_init_seed(cfg["seed"])
    adapter.load(("random", seed))
    extra["random_init_seed"] = seed
    _, _, eval_batch = _accum_batches(oom_accum, EVAL_BATCH)
    if oom_accum is not None:
        # This arm builds no classifier, so nothing is checkpointed; only the embedding
        # batch shrinks. Written before the embeddings so a repeated OOM escalates k.
        extra["oom_accum"] = {"k": int(oom_accum["k"]), "eval_batch": eval_batch,
                              "grad_ckpt": False}
    Xtr_t = _check_preprocessed(adapter, Xtr, len(ytr), cfg["dataset"])
    Xho_t = _check_preprocessed(adapter, Xho, len(yho), cfg["dataset"])
    Ftr = _embed_checked(adapter, Xtr_t, dev, cfg["dataset"], batch=eval_batch)
    Fho = _embed_checked(adapter, Xho_t, dev, cfg["dataset"], batch=eval_batch)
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


def run_cell(cfg: dict, device: str, gpu_index: int | None = None, progress=None,
             oom_accum: dict | None = None) -> RunRecord:
    """Run one signal2 cell on its frozen support rows and score its held-out TRAIN rows.

    `oom_accum={"k": k}` is the second OOM recovery: same config (same hash/key) and the
    same effective recipe — training runs the model's exact `accum_stages()` split at `k`
    micro-batches per logical batch (batch-coupled stages and the head stay full-batch;
    one optimizer step per logical batch), with the adapter's gradient checkpointing on
    when it supports it.
    """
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
    if oom_accum is not None:
        k = int(oom_accum["k"])
        if k < 2:
            raise ValueError(f"oom accumulation factor must be >= 2, got {k!r}")
        # Recorded before training so a repeated OOM escalates k instead of restarting at 2.
        # Claims only what is known here: each arm overwrites it with its accurate fields
        # (training arms in _train_and_score, probe arms below), so no arm records
        # checkpointing it did not build.
        extra["oom_accum"] = {"k": k}
    dev = torch.device(device)
    status = "ok"
    with measure(gpu_index if dev.type == "cuda" else None) as cost:
        try:
            adapter = make_adapter(cfg["model"])
            if cfg["experiment"] == E2B:
                if arm == "probe":
                    _, _, eval_batch = _accum_batches(oom_accum, EVAL_BATCH)
                    if oom_accum is not None:
                        # This arm builds no module, so nothing is checkpointed.
                        extra["oom_accum"] = {"k": int(oom_accum["k"]),
                                              "eval_batch": eval_batch, "grad_ckpt": False}
                    pred, status = _run_probe(cfg, adapter, X[tr], ytr, X[held], dev, extra,
                                              batch=eval_batch)
                else:
                    pred, status = _run_e2b(cfg, adapter, X[tr], ytr, X[held], yho, len(classes),
                                            dev, extra, progress, oom_accum=oom_accum)
            elif arm in ("grid", "tuned", "full"):
                runner = {"grid": _run_grid, "tuned": _run_tuned, "full": _run_full}[arm]
                pred, status = runner(cfg, adapter, X[tr], ytr, X[held], yho, len(classes),
                                      dev, extra, progress, oom_accum=oom_accum)
            elif arm == "probe":
                _, _, eval_batch = _accum_batches(oom_accum, EVAL_BATCH)
                if oom_accum is not None:
                    # This arm builds no module, so nothing is checkpointed.
                    extra["oom_accum"] = {"k": int(oom_accum["k"]), "eval_batch": eval_batch,
                                          "grad_ckpt": False}
                pred, status = _run_probe(cfg, adapter, X[tr], ytr, X[held], dev, extra,
                                          batch=eval_batch)
            else:
                pred, status = _run_probe_random(cfg, adapter, X[tr], ytr, X[held], yho, dev,
                                                 extra, oom_accum=oom_accum)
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
        if rec.config.get("arm") not in ARMS:  # derived ft_tabpfn is not a cell of its own
            continue
        retries.append({**rec.config, "grad_ckpt": True})
    return retries


def oom_accum_retry_cells(runlog: Path) -> list[dict]:
    """Second OOM recovery: latest-OOM cells with the accumulation factors still to try.

    Returns `{"config": <the cell's ORIGINAL config>, "ks": [k, ...]}` per cell. The
    original is the earliest record of the cell that ran without checkpointing (the
    planned first-pass config; a lone checkpointed record is used if no plain one
    exists), so the recovery record's `config_hash` equals the original cell's hash and
    its result supersedes the OOM record in the report's per-config dedup instead of
    adding a second cell. Factors already attempted (recorded in `extra.oom_accum.k`)
    are not repeated.
    """
    latest, original = _original_configs(runlog)
    tasks = []
    for key, rec in latest.items():
        if rec.status != "oom":
            continue
        if rec.config.get("arm") not in ARMS:  # derived ft_tabpfn is not a cell of its own
            continue
        info = rec.extra.get("oom_accum")
        tried = int(info.get("k", 0)) if isinstance(info, dict) else 0
        ks = [k for k in ACCUM_KS if k > tried]
        if not ks:
            continue
        tasks.append({"config": dict(original[key].config), "ks": ks})
    return tasks


def _original_configs(runlog: Path) -> tuple[dict[str, RunRecord], dict[str, RunRecord]]:
    """Per config key (grad checkpointing ignored): the latest record and the original one.

    The original is the earliest record that ran without gradient checkpointing (the planned
    first-pass config); a lone checkpointed record is used when no plain one exists.
    """
    latest: dict[str, RunRecord] = {}
    original: dict[str, RunRecord] = {}
    for rec in read_all(Path(runlog)):
        if rec.kind != KIND:
            continue
        key = _config_key(rec.config)
        latest[key] = rec
        seen = original.get(key)
        if seen is None or (seen.config.get("grad_ckpt", False)
                            and not rec.config.get("grad_ckpt", False)):
            original[key] = rec
    return latest, original


def retry_failed_tasks(runlog: Path, only) -> list[dict]:
    """`--retry-failed`: latest `error`/`oom` cell of each selected experiment, original config.

    Same task shape as `oom_accum_retry_cells` (the second-stage accumulation recovery: the
    exact chain-stage-2 recipe with gradient checkpointing where supported), but a cell whose
    latest record is `error` is retried from the ladder's first factor with the cell's ORIGINAL
    config. Such a cell is otherwise unreachable: a plain plan skips it when an earlier `oom`
    record of the same config exists (an `oom` record counts as done) and
    `--oom-retry-accum` only targets latest-`oom` cells. The earlier records are left in the
    runlog untouched; the recovery record has the same `config_hash`, so the report's per-config
    dedup uses it and the cell stops being missing.
    """
    only = tuple(only)
    latest, original = _original_configs(runlog)
    tasks = []
    for key, rec in latest.items():
        cfg = rec.config or {}
        if rec.status not in RETRY_STATUSES:
            continue
        if cfg.get("arm") not in ARMS:  # derived ft_tabpfn is not a cell of its own
            continue
        if cfg.get("experiment") not in only:
            continue
        info = rec.extra.get("oom_accum")
        tried = int(info.get("k", 0)) if isinstance(info, dict) else 0
        # An `oom` latest record escalates past the factor that failed; an `error` restarts.
        ks = [k for k in ACCUM_KS if k > tried] if rec.status == "oom" else list(ACCUM_KS)
        if not ks:
            continue
        tasks.append({"config": dict(original[key].config), "ks": ks})
    return tasks


def run_oom_accum(tasks: list[dict], runner_for_k, runlog: Path, jobs: int = 1,
                  kind: str = KIND, post=None, on_append=None) -> list[RunRecord]:
    """Run each task's cell with its ks (ascending k ladder) until a non-OOM record; append every attempt.

    `post` expands a recovered record into sibling records before they are appended, exactly as
    `run_plan` does, so an accumulation-recovered `full` cell still yields its derived
    `arm: "ft_tabpfn"` record.
    """
    jobs = max(1, min(jobs, get_settings().max_gpus))
    runlog = Path(runlog)
    new: list[RunRecord] = []

    def one(task):
        for k in task["ks"]:
            rec = runner_for_k(k)(task["config"])
            records = post(rec) if post is not None else [rec]
            for item in records:
                append(item, runlog)
                new.append(item)
                if on_append is not None:
                    on_append(item)
            if rec.status != "oom":
                break

    with ThreadPoolExecutor(jobs) as ex:
        list(ex.map(one, tasks))
    return new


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
    if E1B in only:
        cells += e1b_cells(datasets, status)
    if E1C in only:
        cells += e1c_cells(datasets, status)
    return cells


def e1b_cells(datasets: list[str], status: dict) -> list[dict]:
    """E1b grid-only sweep: chronos-bolt-base at both budgets, loaded E2 models at per_class_5.

    The E2 models' fraction_1.0 grid already exists as E2 records and is reused, never rerun,
    so no E1b cell duplicates an E1/E2 config key. Seed 0, same 6-config grid as E1.
    """
    cells = grid_cells(("chronos-bolt-base",), datasets, ("fraction", 1.0), E1B)
    cells += grid_cells(("chronos-bolt-base",), datasets, ("per_class", 5), E1B)
    for model in loaded_e2_models(status):
        cells += grid_cells((model,), datasets, ("per_class", 5), E1B)
    keys = {_config_key(cell) for cell in cells}
    if len(keys) != len(cells):
        raise ValueError("E1b plan contains duplicate config keys")
    return cells


def e1c_cells(datasets: list[str], status: dict) -> list[dict]:
    """E1c full-data grid: the 6-config grid at fraction_1.0 with no inner split.

    Covers the two E1 models plus the E2 models that can actually be loaded (an unavailable
    adapter cannot yield a cell, exactly as in E1b/E2). Chronos-bolt-base full-data grid cells
    already exist as E1b records. The `experiment` field keeps every key distinct from the
    inner-80% E1/E2 grid cells, which share model, dataset, budget, arm, seed and lr.
    """
    models = (*MODELS_E1, *loaded_e2_models(status))
    cells = grid_cells(models, datasets, ("fraction", 1.0), E1C)
    keys = {_config_key(cell) for cell in cells}
    if len(keys) != len(cells):
        raise ValueError("E1c plan contains duplicate config keys")
    return cells


# ---------------------------------------------------------------- E2b (pilot arms / seeds)

def _cell_identity(config: dict) -> tuple:
    """Scientific identity of a cell, ignoring the experiment label and gradient checkpointing."""
    return (config["model"], config["dataset"], config["budget"], config["arm"],
            int(config["seed"]), config["heldout_frac"])


def reused_cell_identities(records: list[RunRecord]) -> set[tuple]:
    """Identities of existing ok signal2 probe/full cells (E2 seed 0), reused by E2b."""
    reused = set()
    for rec in records:
        cfg = rec.config or {}
        if rec.kind != KIND or rec.status != "ok":
            continue
        if cfg.get("arm") not in ("probe", "full"):
            continue
        try:
            reused.add(_cell_identity(cfg))
        except KeyError:
            continue
    return reused


def e2b_cells(datasets: list[str], status: dict, records: list[RunRecord]) -> list[dict]:
    """E2b: pilot arms for MOMENT-large and UniShape, reusing every identical ok cell.

    head/LoRA/full for seeds 0-2 and probe for seeds 1-2, both budgets. Seed-0 probe/full
    cells already exist as E2 records with the same model, dataset, budget, arm, seed and
    held-out fraction (the pilot recipe is identical), so they are skipped here and only a
    missing or failed seed-0 cell is planned. `experiment="E2b"` keeps every key distinct
    from the E2 records, which are never rewritten.
    """
    reused = reused_cell_identities(records)
    cells: list[dict] = []
    for model in loaded_e2_models(status):
        for dataset in datasets:
            for budget in (("fraction", 1.0), ("per_class", 5)):
                for arm in (*E2B_FT_ARMS, "probe"):
                    seeds = E2B_PROBE_SEEDS if arm == "probe" else E2B_SEEDS
                    for seed in seeds:
                        cfg = signal2_config(model, dataset, budget, arm, seed, E2B)
                        if _cell_identity(cfg) in reused:
                            continue
                        cells.append(cfg)
    keys = [_config_key(cell) for cell in cells]
    if len(set(keys)) != len(keys):
        raise ValueError("E2b plan contains duplicate config keys")
    return cells


def e2c_cells(datasets: list[str], status: dict) -> list[dict]:
    """E2c: the E2 models' `full` seed-0 cells, rerun with the identical E2b cell.

    Both budgets, every dataset, seed 0, for the E2 models that can be loaded. The config is
    exactly the E2 `full` seed-0 config (`experiment="E2"`, `grad_ckpt=False`), i.e. the same
    cell identity E2b reused for seeds 0 — never a new one — so the rerun's record supersedes
    the older E2 record under the latest-record rule and no cell is counted twice. Because
    every identity already has a record (an `ok` one, or an `oom` recovered by a checkpointed
    sibling), the plan is run with `force=True`; the caller must not rely on the resume filter.
    """
    cells = [
        signal2_config(model, dataset, budget, E2C_ARM, seed, E2C_CONFIG_EXPERIMENT)
        for model in loaded_e2_models(status)
        for dataset in datasets
        for budget in (("fraction", 1.0), ("per_class", 5))
        for seed in E2C_SEEDS
    ]
    keys = [_config_key(cell) for cell in cells]
    if len(set(keys)) != len(keys):
        raise ValueError("E2c plan contains duplicate config keys")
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
    if E2B in only:
        cells += e2b_cells(datasets, status, records)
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


def print_plan(cells: list[dict], label: str, derived: int = 0) -> None:
    """Print a plan without running it (the `--dry-run` form of E2c and `--retry-failed`)."""
    print(f"plan ({label}): {len(cells)} primary cell(s), "
          f"{derived} derived ft_tabpfn record(s)")
    for cell in sorted(cells, key=lambda one: json.dumps(one, sort_keys=True)):
        print(f"  {json.dumps(cell, sort_keys=True)}")


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    limit_threads(settings.max_cores)
    ap = argparse.ArgumentParser(description=__doc__)
    run_mode = ap.add_mutually_exclusive_group()
    run_mode.add_argument("--dry-run", action="store_true",
                          help="largest-pool dataset, seed 0, every E1-E3 cell incl. selection/retrain; "
                               "with --only E2c or --retry-failed: print the plan only, run nothing")
    run_mode.add_argument("--oom-retry", action="store_true",
                          help="one grad_ckpt=True retry per latest uncheckpointed OOM cell")
    run_mode.add_argument("--oom-retry-accum", action="store_true",
                          help="second OOM recovery: latest-OOM cells rerun with exact "
                               "stage-split micro-batching (k=2,4,8,16,32,64) plus grad_ckpt "
                               "where supported, same config")
    ap.add_argument("--retry-failed", action="store_true",
                    help="rerun the latest error/OOM cell of each --only experiment with the "
                         "second-stage accumulation recovery on its original config (an "
                         "accumulation factor already tried is not repeated for an OOM cell; "
                         "an `error` cell restarts the ladder at k=2)")
    ap.add_argument("--only", action="append", choices=ALL_EXPERIMENTS, default=None,
                    help="repeatable experiment filter; default all of E1, E2, E3 (E1b/E1c/E2b/"
                         "E2c opt-in)")
    ap.add_argument("--jobs", type=int, default=1,
                    help="concurrent children (clamped to [1, TOR_MAX_GPUS])")
    ap.add_argument("--timeout", type=float, default=7200, help="per-cell seconds")
    ap.add_argument("--runlog", type=Path, default=settings.runlog_path)
    ap.add_argument("--results", type=Path, default=RESULTS_PATH)
    ap.add_argument("--status", type=Path, default=STATUS_PATH)
    args = ap.parse_args(argv)
    only = tuple(args.only or EXPERIMENTS)
    if args.retry_failed and (args.oom_retry or args.oom_retry_accum):
        ap.error("--retry-failed is a modifier; it cannot be combined with --oom-retry or "
                 "--oom-retry-accum")

    datasets = json.loads((PILOT_SPLIT_DIR / "datasets.json").read_text())["datasets"]
    status = e2_status()
    write_model_status(status, args.status)

    jobs = max(1, min(args.jobs, settings.max_gpus))
    threads = max(1, settings.max_cores // jobs)
    gpu = isolated_runner(args.timeout, threads=threads, run_cfg=run_cell, kind=KIND)
    post = partial(split_ft_tabpfn, kind=KIND) if (E2B in only or E2C in only) else None

    def run(cells: list[dict], *, force: bool = False) -> list[RunRecord]:
        return run_plan(
            cells, lambda _arm: gpu, args.runlog, jobs=jobs, kind=KIND,
            post=post, force=force,
            on_append=lambda rec: append_result(rec, args.results),
        )

    def run_tasks(tasks: list[dict]) -> list[RunRecord]:
        runners = {
            k: isolated_runner(args.timeout, threads=threads,
                               run_cfg=partial(run_cell, oom_accum={"k": k}), kind=KIND)
            for k in ACCUM_KS
        }
        return run_oom_accum(
            tasks, lambda k: runners[k], args.runlog, jobs=jobs, kind=KIND,
            post=post,
            on_append=lambda rec: append_result(rec, args.results),
        )

    records: list[RunRecord] = []
    if args.dry_run and args.retry_failed:
        tasks = retry_failed_tasks(args.runlog, only)
        print_plan([task["config"] for task in tasks], "retry-failed",
                   derived=sum(1 for task in tasks if task["config"]["arm"] == "full"))
        for task in tasks:
            print(f"  ladder k={task['ks']} for {json.dumps(task['config'], sort_keys=True)}")
        return 0
    if args.dry_run and E2C in only:
        # Plan only: E2c force-reruns existing ok cells, so executing a "dry" pass here would
        # spend the very GPU cells the plan exists to reproduce.
        cells = e2c_cells(list(datasets), status)
        existing = set()
        for rec in read_all(Path(args.runlog)):
            if rec.kind != KIND or rec.status != "ok":
                continue
            try:
                existing.add(_cell_identity(rec.config))
            except KeyError:
                continue
        superseded = sum(1 for cell in cells if _cell_identity(cell) in existing)
        print(f"superseded: {superseded} of {len(cells)} planned cell(s) have an existing ok "
              f"record; the rerun's record is the one the report uses")
        print_plan(cells, "E2c", derived=len(cells))
        return 0
    if args.retry_failed:
        records += run_tasks(retry_failed_tasks(args.runlog, only))
    elif args.oom_retry:
        records += run(oom_retry_cells(args.runlog))
    elif args.oom_retry_accum:
        records += run_tasks(oom_accum_retry_cells(args.runlog))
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
        if E2C in only:
            # Deliberate supersession: every identity already has a record, so this pass forces
            # the rerun. A repeated --only E2c invocation reruns all of them again.
            records += run(e2c_cells(list(datasets), status), force=True)
    print(dict(Counter(rec.status for rec in records)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
