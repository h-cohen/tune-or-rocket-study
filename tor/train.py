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


def _batch_backward(model, X, y, loss_fn, micro: int) -> tuple[float, bool]:
    """Backward one logical batch split into chunks of `micro` rows.

    Chunk losses are weighted by chunk_size / batch_size, so the gradient accumulated over the
    chunks equals the gradient of the full-batch mean loss (up to float round-off).
    Returns (sample-weighted loss sum, finite). Gradients are left in `.grad`.
    """
    n = len(X)
    total, ok = 0.0, True
    for start in range(0, n, micro):
        size = min(micro, n - start)
        stop = start + size
        loss = loss_fn(model(X[start:stop]).float(), y[start:stop])
        if not torch.isfinite(loss):
            return total, False
        weight = size / n
        if weight == 1.0:
            loss.backward()
        else:
            (loss * weight).backward()
        total += loss.item() * size
    return total, ok


def train_epochs(model, X, y, recipe: Recipe, epochs: int, device: str, amp: bool = True,
                 on_epoch=None, seed: int | None = None, accum_steps: int = 1,
                 micro_batch: int | None = None) -> TrainResult:
    """Train for up to `epochs`. bf16 autocast only if `amp` and device is CUDA (ignored on CPU).

    `on_epoch(result)` (optional) is called after each epoch's time is recorded.
    `seed` (optional): calls torch.manual_seed(seed) and draws each epoch's permutation from a
    CPU torch.Generator seeded with `seed` (indices moved to the device); None = unseeded.
    Stops at the first non-finite loss: that epoch's loss is recorded as nan, diverged=True.

    `accum_steps`/`micro_batch` (OOM recovery only): keep the logical batch `recipe.batch_size`
    (same optimizer steps and lr schedule) but backward it in chunks of `micro_batch` rows,
    stepping once per logical batch. Defaults (1, None) reproduce the historical path exactly.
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
            total += batch_total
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
