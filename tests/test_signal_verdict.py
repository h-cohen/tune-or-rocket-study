import re

from tor.runlog import RunRecord, config_hash
from tor.signal.verdict import render, verdict

B = "per_class=5"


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
    recs.append(rec("d4", "random", 0, None, status="diverged"))
    v = verdict(recs)
    assert v["S1"]["n_datasets"] == 5
    md = render(recs)
    assert "of 5 eligible datasets (of 6 seen)" in md
    assert "thresholds fixed: S1 needs 4 wins, S2 needs 3" in md
    assert "excluded records: 1" in md or "excluded records: 2" in md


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
