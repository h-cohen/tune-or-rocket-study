import json

import numpy as np
import pandas as pd
import pytest

from tor.signal import split
from tor.signal.split import choose_datasets, eligible, holdout_split


def _y():
    return np.array(["a"] * 20 + ["b"] * 10 + ["c"] * 5)


def test_holdout_stratified_and_disjoint():
    y = _y()
    pool, held = holdout_split(y, "X")
    assert sorted(pool.tolist() + held.tolist()) == list(range(len(y)))
    assert not set(pool) & set(held)
    assert list(pool) == sorted(pool) and list(held) == sorted(held)
    for c in "abc":
        assert (y[held] == c).sum() >= 1
    assert (y[held] == "a").sum() == 6 and (y[held] == "c").sum() == 2


def test_holdout_deterministic():
    y = _y()
    a = holdout_split(y, "X")
    b = holdout_split(y, "X")
    assert all(np.array_equal(p, q) for p, q in zip(a, b))
    c = holdout_split(y, "Y")
    assert not np.array_equal(a[1], c[1])


def test_holdout_rejects_singleton_class():
    with pytest.raises(ValueError):
        holdout_split(np.array(["a", "a", "a", "b"]), "X")


def _row(name, **kw):
    r = dict(name=name, archive="UCR", n_train=100, n_test=100, length=100, channels=1,
             classes=3, equal_length=True, missing=False)
    r.update(kw)
    return r


def test_eligible_rules():
    meta = pd.DataFrame([
        _row("Good"), _row("Zgood"),
        _row("ShapeletSim"),
        _row("Unequal", equal_length=False),
        _row("Missing", missing=True),
        _row("Short", length=15),
        _row("OneClass", classes=1),
        _row("ManyClasses", classes=11),
        _row("Multi", channels=3),
        _row("Other", archive="UEA"),
    ])
    assert eligible(meta) == ["Good", "Zgood"]


def test_choose_skips_small_pool():
    meta = pd.DataFrame([_row(n) for n in "ABCD"])
    import hashlib
    order = sorted("ABCD", key=lambda n: hashlib.sha256(f"{n}|signal-check|v1".encode()).hexdigest())
    first = order[0]

    def loader(name):
        if name == first:
            y = np.array(["a"] * 30 + ["b"] * 10)  # b: 7 pool members
        else:
            y = np.array(["a"] * 40 + ["b"] * 40)
        return np.zeros((len(y), 1, 20)), y

    got = choose_datasets(meta, n=2, loader=loader)
    assert got == order[1:3]


def test_write_all_supports_prefix_and_preserves_existing_files(tmp_path, monkeypatch):
    meta = pd.DataFrame([_row(f"Dataset{i:02d}") for i in range(25)])
    y = np.array(["a"] * 40 + ["b"] * 40)

    monkeypatch.setattr(split, "load_metadata", lambda: meta)
    monkeypatch.setattr(split, "load_train", lambda name: (np.zeros((len(y), 1, 20)), y))

    first_twenty = split.write_all(tmp_path / "twenty", n=20)
    first_six = split.write_all(tmp_path / "six", n=6)

    assert first_twenty == choose_datasets(meta, 20, loader=split.load_train)
    assert first_twenty[:6] == first_six
    assert json.loads((tmp_path / "twenty" / "datasets.json").read_text())["rule"].endswith("stop at 20.")
    assert json.loads((tmp_path / "six" / "datasets.json").read_text())["rule"].endswith("stop at 6.")
    for name in first_six:
        assert (tmp_path / "twenty" / f"{name}.json").read_bytes() == (
            tmp_path / "six" / f"{name}.json"
        ).read_bytes()


def test_write_all_defaults_to_six(tmp_path, monkeypatch):
    meta = pd.DataFrame([_row(f"Dataset{i:02d}") for i in range(10)])
    y = np.array(["a"] * 40 + ["b"] * 40)

    monkeypatch.setattr(split, "load_metadata", lambda: meta)
    monkeypatch.setattr(split, "load_train", lambda name: (np.zeros((len(y), 1, 20)), y))

    names = split.write_all(tmp_path)

    assert len(names) == 6
    written = json.loads((tmp_path / "datasets.json").read_text())
    assert written["datasets"] == names
    signal_rule = json.loads((split.OUT_DIR / "datasets.json").read_text())["rule"]
    assert written["rule"] == signal_rule == split.RULE_TEXT.format(n=6)
