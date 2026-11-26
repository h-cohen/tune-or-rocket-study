"""Training loop (AdamW, cross-entropy). Deliberately has no evaluation code."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import torch

from tor.models.base import Recipe


@dataclass
class TrainResult:
    losses: list[float]
    epoch_times_s: list[float]
    diverged: bool
    lrs: list[float] = field(default_factory=list)


def count_params(module: torch.nn.Module) -> tuple[int, int]:
    """Return (total, trainable) parameter counts."""
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return total, trainable


def _freeze_eval(m: torch.nn.Module) -> None:
    """Put fully frozen submodules in eval() (no dropout, no BN stat updates)."""
    ps = list(m.parameters())
    if ps and not any(p.requires_grad for p in ps):
        m.eval()
        return
    for c in m.children():
        _freeze_eval(c)


def _stage_list(model) -> list[tuple]:
    """Validated `accum_stages()` split of `model`: a non-empty list of (callable, chunkable).

    `chunkable=True` marks stages whose computation is per-row (running them on `micro`
    rows and concatenating reproduces the full-batch output exactly); `chunkable=False`
    marks batch-coupled stages (BatchNorm statistics, dropout heads) that must always see
    the whole logical batch. Models that expose no split cannot be recovered exactly and
    are rejected instead of being trained with a silently changed recipe.
    """
    getter = getattr(model, "accum_stages", None)
    if not callable(getter):
        raise ValueError(
            f"{type(model).__name__} exposes no accum_stages() split, so micro-batch "
            "accumulation cannot reproduce its full-batch training step; refusing to "
            "run it with a silently changed recipe")
    stages = getter()
    if (not isinstance(stages, (list, tuple)) or not stages
            or any(not callable(fn) or not isinstance(flag, bool) for fn, flag in stages)):
        raise ValueError(f"{type(model).__name__}.accum_stages() must return a non-empty "
                         "list of (callable, chunkable: bool) pairs")
    return list(stages)


def _split_backward(model, X, y, loss_fn, micro: int) -> tuple[float, bool]:
    """One exact micro-batched training step of a logical batch `X` (see train_epochs).

    Chunkable stages run per `micro` rows and their outputs are concatenated into one
    full-batch tensor, so only the per-row computation is split; batch-coupled stages
    and the loss always see the WHOLE logical batch, and a single backward follows. The
    step's gradient and every batch statistic (BatchNorm mean/var and its one
    running-stat update) therefore equal the un-chunked recipe's up to float round-off.
    Returns (mean loss, finite). Gradients are left in `.grad`.
    """
    t = X
    for fn, chunkable in _stage_list(model):
        if not chunkable or micro >= len(t):
            t = fn(t)
            continue
        parts = []
        for start in range(0, len(t), micro):
            rows = min(micro, len(t) - start)
            one = fn(t[start:start + rows])
            if not isinstance(one, torch.Tensor) or one.shape[0] != rows:
                raise ValueError(f"{type(model).__name__}: a chunked stage returned shape "
                                  f"{tuple(getattr(one, 'shape', None))}, expected {rows} rows")
            parts.append(one)
        t = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
    logits = t
    if logits.ndim != 2 or logits.shape[0] != len(X) or len(X) != len(y):
        raise ValueError(f"{type(model).__name__}: the accumulated step produced logits of "
                         f"shape {tuple(logits.shape)} for {len(X)} rows")
    loss = loss_fn(logits.float(), y)
    if not torch.isfinite(loss):
        return 0.0, False
    loss.backward()
    return loss.item(), True


def _batch_backward(model, X, y, loss_fn, micro: int) -> tuple[float, bool]:
    """Backward one logical batch, returning (mean loss, finite). Gradients in `.grad`.

    `micro >= len(X)` is the historical single-shot path: one `model(X)` forward and one
    backward, bit-identical to the trainer before accumulation existed.

    `micro < len(X)` (OOM recovery only) runs `_split_backward` instead: the model's
    `accum_stages()` split is applied `micro` rows at a time, with batch-coupled stages
    (BatchNorm layers, dropout heads) and the loss on the full logical batch, so the
    recovered step's gradient and batch statistics equal the full-batch recipe's up to
    float round-off. Dropout masks inside chunked stages are redrawn per chunk (same
    sites and rates; a different stochastic realization).
    """
    if micro >= len(X):
        loss = loss_fn(model(X).float(), y)
        if not torch.isfinite(loss):
            return 0.0, False
        loss.backward()
        return loss.item(), True
    return _split_backward(model, X, y, loss_fn, micro)


def train_epochs(model, X, y, recipe: Recipe, epochs: int, device: str, amp: bool = True,
                 on_epoch=None, seed: int | None = None, accum_steps: int = 1,
                 micro_batch: int | None = None) -> TrainResult:
    """Train for up to `epochs`. bf16 autocast only if `amp` and device is CUDA (ignored on CPU).

    `on_epoch(result)` (optional) is called after each epoch's time is recorded.
    `seed` (optional): calls torch.manual_seed(seed) and draws each epoch's permutation from a
    CPU torch.Generator seeded with `seed` (indices moved to the device); None = unseeded.
    Stops at the first non-finite loss: that epoch's loss is recorded as nan, diverged=True.

    `accum_steps`/`micro_batch` (OOM recovery only): keep the logical batch `recipe.batch_size`
    (same optimizer steps and lr schedule) but backward each logical batch through the
    model's `accum_stages()` split, `micro` rows at a time: chunkable (per-row) stages run
    per micro-batch and their outputs are concatenated, while batch-coupled stages —
    BatchNorm layers, dropout heads — and the loss see the whole logical batch once, and
    a single backward follows. The recovered step's gradient and batch statistics (e.g.
    BatchNorm mean/var and its running-stat update) therefore equal the full-batch
    recipe's up to float round-off; dropout masks inside chunked stages are redrawn per
    chunk (same sites and rates; a different stochastic realization). Models without an
    `accum_stages()` split are rejected rather than trained with a changed recipe.
    Defaults (1, None) reproduce the historical path exactly.
    """
    if int(accum_steps) < 1:
        raise ValueError(f"accum_steps must be >= 1, got {accum_steps!r}")
    micro = int(micro_batch) if micro_batch is not None else max(
        1, recipe.batch_size // int(accum_steps))
    if micro < 1:
        raise ValueError(f"micro_batch must be >= 1, got {micro_batch!r}")
    dev = torch.device(device)
    gen = None
    if seed is not None:
        torch.manual_seed(seed)
        gen = torch.Generator().manual_seed(seed)
    use_amp = amp and dev.type == "cuda"
    model.to(dev).train()
    _freeze_eval(model)
    X, y = X.to(dev), y.to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=recipe.lr, weight_decay=recipe.weight_decay)
    n = len(X)
    steps_per_epoch = max(1, -(-n // recipe.batch_size))
    if recipe.schedule == "constant":
        # Keep the historical constant-schedule path unchanged.
        warmup = int(recipe.warmup_frac * epochs * steps_per_epoch)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / warmup) if warmup > 0 else 1.0
        )
    elif recipe.schedule == "warmup_cosine":
        total_steps = epochs * steps_per_epoch
        warmup = max(1, int(recipe.warmup_frac * total_steps))

        def lr_factor(step):
            # LambdaLR evaluates step 0 during initialization. Map that to the
            # first optimizer update (t=1), so warmup covers exactly W updates.
            t = step + 1
            if t <= warmup:
                return t / warmup
            if total_steps <= warmup:
                return 0.0
            progress = min(1.0, max(0.0, (t - warmup) / (total_steps - warmup)))
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    else:
        raise ValueError(f"unknown learning-rate schedule: {recipe.schedule!r}")
    loss_fn = torch.nn.CrossEntropyLoss()
    res = TrainResult([], [], False)
    for _ in range(epochs):
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        if gen is None:
            perm = torch.randperm(n, device=dev)
        else:
            perm = torch.randperm(n, generator=gen).to(dev)
        total, bad = 0.0, False
        for i in range(0, n, recipe.batch_size):
            idx = perm[i : i + recipe.batch_size]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
                batch_total, ok = _batch_backward(model, X[idx], y[idx], loss_fn, micro)
            if not ok:
                bad = True
                break
            opt.step()
            res.lrs.append(opt.param_groups[0]["lr"])
            sched.step()
            total += batch_total * len(idx)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        res.epoch_times_s.append(time.perf_counter() - t0)
        if on_epoch is not None:
            on_epoch(res)
        if bad:
            res.losses.append(float("nan"))
            res.diverged = True
            break
        res.losses.append(total / n)
    return res
