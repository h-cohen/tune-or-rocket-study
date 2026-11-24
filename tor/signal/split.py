"""Signal check: dataset choice and 70/30 held-out split of TRAIN splits only."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from tor.data import load_metadata, load_train

MIN_POOL_PER_CLASS = 8
RULE_TEXT = (
    "UCR univariate (channels==1), equal length, no missing values, length >= 16, "
    "2-10 classes, ShapeletSim excluded. Order by sha256(f'{{name}}|signal-check|v1') ascending; "
    "accept a name if every class has >= 8 members in the 70% pool; stop at {n}."
)
OUT_DIR = Path(__file__).resolve().parents[2] / "splits" / "signal"


def _seed(dataset: str, frac: float) -> int:
    s = f"{dataset}|signal-holdout|{frac}"
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], "big")


def holdout_split(y: np.ndarray, dataset: str, frac: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    """Sorted (pool_idx, heldout_idx), stratified per class in sorted label order."""
    y = np.asarray(y)
    rng = np.random.default_rng(_seed(dataset, frac))
    held: list[np.ndarray] = []
    for label in sorted(np.unique(y).tolist()):
        members = np.flatnonzero(y == label)
        n = len(members)
        if n < 2:
            raise ValueError(f"{dataset}: class {label!r} has {n} member(s), need >= 2")
        n_held = max(1, round(frac * n))
        held.append(rng.choice(members, size=n_held, replace=False))
    heldout = np.sort(np.concatenate(held))
    pool = np.setdiff1d(np.arange(len(y)), heldout)
    return pool, heldout


def eligible(meta) -> list[str]:
    def is_(col, val):
        return meta[col].astype("object").map(lambda v: (not _na(v)) and v == val)

    def num(col):
        import pandas as pd
        return pd.to_numeric(meta[col], errors="coerce")

    mask = (
        (meta["archive"] == "UCR")
        & (num("channels") == 1)
        & is_("equal_length", True)
        & is_("missing", False)
        & (num("length") >= 16)
        & (num("classes") >= 2)
        & (num("classes") <= 10)
        & (meta["name"] != "ShapeletSim")
    )
    return sorted(meta.loc[mask, "name"].tolist())


def _na(v) -> bool:
    import pandas as pd
    return bool(pd.isna(v))


def _order_key(name: str) -> str:
    return hashlib.sha256(f"{name}|signal-check|v1".encode()).hexdigest()


def choose_datasets(meta, n: int = 6, loader=load_train, rejected: list | None = None) -> list[str]:
    chosen: list[str] = []
    for name in sorted(eligible(meta), key=_order_key):
        if len(chosen) >= n:
            break
        _, y = loader(name)
        try:
            pool, _ = holdout_split(y, name)
        except ValueError as e:
            if rejected is not None:
                rejected.append({"name": name, "reason": str(e)})
            continue
        _, counts = np.unique(np.asarray(y)[pool], return_counts=True)
        if counts.min() < MIN_POOL_PER_CLASS:
            if rejected is not None:
                rejected.append({"name": name, "reason": f"pool class min {int(counts.min())} < {MIN_POOL_PER_CLASS}"})
            continue
        chosen.append(name)
    return chosen


def write_all(out_dir: Path = OUT_DIR, n: int = 6) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = load_metadata()
    rejected: list[dict] = []
    names = choose_datasets(meta, n, loader=load_train, rejected=rejected)
    (out_dir / "datasets.json").write_text(
        json.dumps({"datasets": names, "rule": RULE_TEXT.format(n=n), "rejected": rejected}, indent=2) + "\n")
    for name in names:
        _, y = load_train(name)
        pool, held = holdout_split(y, name)
        labels, counts = np.unique(y, return_counts=True)
        (out_dir / f"{name}.json").write_text(json.dumps({
            "dataset": name, "frac": 0.3, "n_train": int(len(y)),
            "class_counts": {str(l): int(c) for l, c in zip(labels, counts)},
            "pool": pool.tolist(), "heldout": held.tolist(),
        }) + "\n")
    return names


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    a = ap.parse_args()
    if not a.write:
        ap.error("--write required")
    print(write_all(a.out, n=a.n))


if __name__ == "__main__":
    main()
