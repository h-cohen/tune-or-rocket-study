"""GPU picker: idle check, flock leases, and a cap on how many GPUs we hold."""
from __future__ import annotations

import fcntl
import os
import re
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

from tor.config import get_settings


class NoGpuAvailable(Exception):
    pass


@dataclass
class GpuState:
    index: int
    mem_used_mib: int
    util_pct: int
    other_pids: list[int] = field(default_factory=list)
    uuid: str = ""


def _smi_run(args: tuple[str, ...]) -> str:
    return subprocess.run(
        ["nvidia-smi", *args, "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    ).stdout


def _healthy_indices() -> list[int]:
    """Indices that `nvidia-smi -L` lists (its exit code is ignored: it is 255 when one GPU is broken)."""
    out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout
    return [int(m.group(1)) for m in re.finditer(r"^GPU (\d+): ", out, re.MULTILINE)]


def _smi(*args: str) -> list[list[str]]:
    try:
        out = _smi_run(args)
    except subprocess.CalledProcessError as e:
        # A broken GPU makes every query exit non-zero; retry on the GPUs `-L` still lists.
        healthy = _healthy_indices()
        if not healthy:
            raise e
        out = _smi_run(("-i", ",".join(map(str, healthy)), *args))
    return [[c.strip() for c in line.split(",")] for line in out.splitlines() if line.strip()]


def query_gpus() -> list[GpuState]:
    uuid_to_idx = {u: int(i) for i, u in _smi("--query-gpu=index,uuid")}
    idx_to_uuid = {i: u for u, i in uuid_to_idx.items()}
    pids: dict[int, list[int]] = {i: [] for i in uuid_to_idx.values()}
    for uuid, pid in _smi("--query-compute-apps=gpu_uuid,pid"):
        if uuid in uuid_to_idx:
            pids[uuid_to_idx[uuid]].append(int(pid))
    return [
        GpuState(int(i), int(mem), int(util), pids.get(int(i), []), idx_to_uuid.get(int(i), ""))
        for i, mem, util in _smi("--query-gpu=index,memory.used,utilization.gpu")
    ]


def is_idle(g: GpuState) -> bool:
    return g.mem_used_mib < 1024 and g.util_pct == 0


def _lock_dir() -> Path:
    d = get_settings().cache_dir / "locks"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _try_lock(path: Path):
    """Return an open file holding LOCK_EX, or None if someone else holds it."""
    f = open(path, "a+")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        return None
    return f


def _count_held(d: Path) -> int:
    n = 0
    for p in d.glob("gpu*.lock"):
        f = _try_lock(p)
        if f is None:
            n += 1
        else:
            f.close()  # closing releases the probe lock
    return n


class GpuLease:
    """Lease of one physical GPU. CUDA_VISIBLE_DEVICES is set to its UUID (an integer is shifted
    by torch when a GPU is broken and not enumerated); TOR_GPU_INDEX carries the physical index."""

    _VARS = ("CUDA_VISIBLE_DEVICES", "TOR_GPU_INDEX")

    def __init__(self, index: int, fh, uuid: str = ""):
        self.index = index
        self.uuid = uuid
        self._fh = fh
        self._prev = {v: os.environ.get(v) for v in self._VARS}
        os.environ["CUDA_VISIBLE_DEVICES"] = uuid or str(index)
        os.environ["TOR_GPU_INDEX"] = str(index)

    def release(self) -> None:
        if self._fh is None:
            return
        for v, prev in self._prev.items():
            if prev is None:
                os.environ.pop(v, None)
            else:
                os.environ[v] = prev
        self._fh.close()  # releases the flock
        self._fh = None

    def __enter__(self) -> "GpuLease":
        return self

    def __exit__(self, *exc) -> None:
        self.release()


def _attempt(d: Path, max_ours: int) -> GpuLease | None:
    # Serialise count+acquire across our processes so the cap cannot be raced.
    with open(d / "pick.mutex", "a+") as m:
        fcntl.flock(m, fcntl.LOCK_EX)
        if _count_held(d) >= max_ours:
            return None
        for g in query_gpus():
            if not is_idle(g):
                continue
            fh = _try_lock(d / f"gpu{g.index}.lock")
            if fh is not None:
                return GpuLease(g.index, fh, g.uuid)
    return None


def acquire_gpu(timeout_s: float = 3600, poll_s: float = 30, max_ours: int | None = None) -> GpuLease:
    """Block until an idle, unlocked GPU is leased (cap: max_ours of our leases)."""
    if max_ours is None:
        max_ours = get_settings().max_gpus
    d = _lock_dir()
    deadline = time.monotonic() + timeout_s
    while True:
        lease = _attempt(d, max_ours)
        if lease is not None:
            return lease
        if time.monotonic() >= deadline:
            raise NoGpuAvailable(f"no idle GPU within {timeout_s}s (cap {max_ours})")
        time.sleep(min(poll_s, max(0.0, deadline - time.monotonic())))


def node_gpu_model() -> str | None:
    """GPU model of this node (nvidia-smi name of the healthy GPUs), or None if unknown/mixed."""
    try:
        names = {row[0] for row in _smi("--query-gpu=name") if row}
    except (OSError, subprocess.CalledProcessError):
        return None
    return names.pop() if len(names) == 1 else None
