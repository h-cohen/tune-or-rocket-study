import re

from tor.runlog import RunRecord, config_hash
from tor.signal.run import budget_key
from tor.signal.verdict import render, verdict

B = budget_key(("per_class", 5))


def rec(ds, arm, seed, acc, budget=B, status="ok", extra=None):
    cfg = {"model": "mantisv2", "dataset": ds, "budget": budget, "arm": arm, "seed": seed,
           "epochs": 500, "heldout_frac": 0.3}
    ex = {"accuracy": acc, "n_train": 10, "n_heldout": 20, "n_classes": 2, "support_draw": seed}
    ex.update(extra or {})
    return RunRecord(f"r-{ds}-{arm}-{seed}-{budget}", "signal", cfg, config_hash(cfg), status,
                     extra=ex)


def arm_recs(ds, arm, mean, sd, budget=B, seeds=(0, 1, 2)):
    offs = {0: -sd, 1: 0.0, 2: sd}
    return [rec(ds, arm, s, mean + offs[s], budget) for s in seeds]


def build(gap, sd, wins, n=6, controls=None):
    out = []
    for i in range(n):
        ds = f"d{i}"
        out += arm_recs(ds, "pretrained", 0.5 + (gap if i < wins else -gap), sd)
        out += arm_recs(ds, "random", 0.5, sd)
        for c in ("meanvar", "spectrum", "shuffle"):
            out += arm_recs(ds, c, (controls or {}).get(c, 0.5), sd)
    return out


def test_s1_holds():
    v = verdict(build(0.10, 0.01, 5))
    assert v["S1"]["holds"] is True
    assert v["S1"]["per_budget"][B]["wins"] == 5
    assert v["S1"]["n_datasets"] == 6


def test_s1_fails_on_noise():
    v = verdict(build(0.01, 0.05, 6))
    assert v["S1"]["holds"] is False


def test_s2_degenerate():
    # controls sit between the ends within noise
    v = verdict(build(0.10, 0.03, 6, controls={"meanvar": 0.55, "spectrum": 0.55, "shuffle": 0.55}))
    assert v["S1"]["holds"] is True
    assert v["S2"]["holds"] is False


def test_s2_holds_when_control_far_from_ends():
    v = verdict(build(0.10, 0.01, 6, controls={"meanvar": 0.9}))
    assert v["S2"]["holds"] is True


def test_missing_seed_excluded_with_denominator():
    recs = build(0.10, 0.01, 6)
    recs = [r for r in recs if not (r.config["dataset"] == "d5" and r.config["arm"] == "random"
                                    and r.config["seed"] != 0)]
    recs.append(rec("d5", "random", 1, None, status="diverged"))
    v = verdict(recs)
    assert v["S1"]["n_datasets"] == 5
    md = render(recs)
    assert "of 5 eligible datasets (of 6 seen)" in md
    assert "thresholds fixed: S1 needs 4 wins, S2 needs 3" in md
    # 2 d5 random seeds missing are absent records; only the diverged one is excluded
    assert "excluded records: 1" in md
    assert "- diverged: 1" in md


def test_pairs_and_s3():
    v = verdict(build(0.10, 0.01, 6))
    p = v["pairs"][("d0", B, "pretrained")]
    assert p["n_seeds"] == 3 and abs(p["mean"] - 0.6) < 1e-9 and abs(p["sd"] - 0.01) < 1e-9
    s3 = v["S3"][("pretrained", "random", B)]
    assert abs(s3 - 10.0) < 1e-6


def test_report_numbers_from_records():
    recs = build(0.10, 0.01, 5, controls={"meanvar": 0.9})
    recs.append(rec("d0", "rocketpfn", 0, 0.5, extra={"tabpfn_random_state": 0}))
    md = render(recs)
    v = verdict(recs)
    assert "tabpfn_random_state" in md and "support draw index equals the seed" in md
    table = md.split("## Per-dataset table")[1].split("##")[0]
    got = set(re.findall(r"\d+\.\d+", table))
    allowed = set()
    for (ds, b, arm), p in v["pairs"].items():
        allowed |= {f"{p['mean']:.4f}"} | ({f"{p['sd']:.4f}"} if p["sd"] is not None else set())
    assert got and got <= allowed
    assert "0.6000" in table and "0.9000" in table
    for b, x in v["S1"]["per_budget"].items():
        assert f"- {b}: wins {x['wins']} of {x['n_datasets']} eligible" in md
        assert f"holds {x['holds']}" in md
    assert ("S1 and S2 hold" in md) == (v["S1"]["holds"] and v["S2"]["holds"])
    assert "max over budgets" in md


def custom(diffs, sd=0.01, base=0.5, ctrl=None):
    """diffs[i] = pretrained - random on dataset i; ctrl[i] = control mean (all controls)."""
    out = []
    for i, d in enumerate(diffs):
        ds = f"d{i}"
        out += arm_recs(ds, "pretrained", base + d, sd)
        out += arm_recs(ds, "random", base, sd)
        for c in CONTROLS:
            out += arm_recs(ds, c, base if ctrl is None else ctrl[i], sd)
    return out


CONTROLS = ("meanvar", "spectrum", "shuffle")


def test_s1_wins_boundary():
    big = 0.4
    three = verdict(custom([big, big, big, 0.0, 0.0, 0.0]))
    assert three["S1"]["per_budget"][B]["wins"] == 3
    assert three["S1"]["per_budget"][B]["gap"] > 2 * three["S1"]["per_budget"][B]["spread"]
    assert three["S1"]["holds"] is False
    four = verdict(custom([big, big, big, big, 0.0, 0.0]))
    assert four["S1"]["per_budget"][B]["wins"] == 4
    assert four["S1"]["holds"] is True


def test_s1_gap_equal_two_spread_does_not_hold():
    v = verdict(custom([0.25] * 6, sd=0.125, base=0.5))
    x = v["S1"]["per_budget"][B]
    assert x["wins"] == 6 and x["gap"] == 2 * x["spread"]
    assert v["S1"]["holds"] is False


def test_s2_count_boundary():
    two = verdict(custom([0.0] * 6, ctrl=[0.9, 0.9, 0.5, 0.5, 0.5, 0.5]))
    assert max(c["count"] for c in two["S2"]["per_budget"][B]["counts"].values()) == 2
    assert two["S2"]["holds"] is False
    three = verdict(custom([0.0] * 6, ctrl=[0.9, 0.9, 0.9, 0.5, 0.5, 0.5]))
    assert max(c["count"] for c in three["S2"]["per_budget"][B]["counts"].values()) == 3
    assert three["S2"]["holds"] is True


def test_duplicate_ok_last_wins_and_counted():
    recs = custom([0.1] * 6)
    old = rec("d0", "pretrained", 0, 0.1)
    new = rec("d0", "pretrained", 0, 0.7)
    recs = [old] + [r for r in recs if not (r.config["dataset"] == "d0"
            and r.config["arm"] == "pretrained" and r.config["seed"] == 0)] + [new]
    v = verdict(recs)
    assert v["pairs"][("d0", B, "pretrained")]["n_seeds"] == 3
    assert abs(v["pairs"][("d0", B, "pretrained")]["mean"] - (0.7 + 0.6 + 0.61) / 3) < 1e-9
    assert v["duplicates"] == 1
    assert "duplicate ok records (last in file order wins): 1" in render(recs)


def test_failed_record_superseded_by_ok_not_excluded():
    recs = custom([0.1] * 6)
    recs.insert(0, rec("d0", "random", 0, None, status="error"))   # retried, ok exists
    recs.append(rec("d9", "random", 0, None, status="diverged"))   # no ok anywhere
    v = verdict(recs)
    assert v["excluded"] == {"diverged": 1}
    assert v["superseded"] == {"error": 1}
    md = render(recs)
    assert "excluded records: 1" in md
    assert "superseded failures: 1" in md
