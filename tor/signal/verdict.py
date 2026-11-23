"""Signal check verdict: S1/S2/S3 from kind="signal" run records (exploratory pilot data).

Rules are the committed decision rules of docs/superpowers/specs/2026-11-23-signal-check-design.md.
Every number in the report is read from the records or computed from them.
"""
from __future__ import annotations

import argparse
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from tor.runlog import read_all

CONTROLS = ("meanvar", "spectrum", "shuffle")
ENDS = ("pretrained", "random")
S2_MIN_COUNT = 3
S1_MIN_WINS = 4
Z = 2.0

RULES = """\
- Seed spread of a pair of arms, per dataset and budget: pooled SD over seeds,
  `pooled_sd = sqrt((var_a + var_b) / 2)`, ddof=1.
- S1, per budget: `wins` = number of datasets with mean(pretrained) > mean(random);
  `gap` = mean over datasets of (mean(pretrained) - mean(random));
  `spread` = mean over datasets of pooled_sd(pretrained, random).
  S1 holds if any budget has `wins >= 4` and `gap > 2 * spread`.
- S2: for each control in (meanvar, spectrum, shuffle) and each end in (pretrained, random), count
  datasets where `|mean(control) - mean(end)| > 2 * pooled_sd(control, end)`.
  S2 holds if any count >= 3 at any budget.
- S3: effect / seed spread for each pair and budget (mean gap over datasets divided by mean pooled
  SD over datasets); no threshold.
- The thresholds 4 (S1 wins) and 3 (S2 count) are fixed. A dataset missing either arm of a pair
  (fewer than 2 seeds, or not run) is excluded from that pair and the denominator is printed.
- Verdict: S1 and S2 hold: send the plan. S1 holds, S2 fails: the decomposition is degenerate;
  rethink the control before sending. S1 fails: the decomposition angle is dead; rethink before
  sending."""


def pooled_sd(a, b) -> float:
    return math.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2)


def _usable(r) -> bool:
    return r.kind == "signal" and r.status == "ok" and r.extra.get("accuracy") is not None


def _collect(records):
    """Rule: the last ok record (with an accuracy) per (dataset, budget, arm, seed) in file order
    wins; earlier ok records for the same key are counted as duplicates. A failed record
    (error/diverged/timeout/not_run/accuracy None) is excluded only if no ok record exists for
    its key; otherwise it is counted as a superseded failure.
    Returns accs[(dataset, budget, arm)] = {seed: accuracy}, excluded, superseded, n_dup, datasets."""
    accs = defaultdict(dict)
    ok_keys = set()
    failed = []
    n_dup = 0
    datasets = set()
    for r in records:
        if r.kind != "signal":
            continue
        c = r.config
        datasets.add(c["dataset"])
        key = (c["dataset"], c["budget"], c["arm"], c["seed"])
        if _usable(r):
            if key in ok_keys:
                n_dup += 1
            ok_keys.add(key)
            accs[key[:3]][c["seed"]] = float(r.extra["accuracy"])
        else:
            failed.append((key, r.status))
    excluded = Counter(st for k, st in failed if k not in ok_keys)
    superseded = Counter(st for k, st in failed if k in ok_keys)
    return accs, excluded, superseded, n_dup, datasets


def _pair_stats(accs, datasets, budget, a, b):
    """Per eligible dataset: (mean_a - mean_b, pooled_sd). Eligible = both arms have >= 2 seeds."""
    out = []
    for d in sorted(datasets):
        xa = list(accs.get((d, budget, a), {}).values())
        xb = list(accs.get((d, budget, b), {}).values())
        if len(xa) >= 2 and len(xb) >= 2:
            out.append((d, float(np.mean(xa) - np.mean(xb)), pooled_sd(xa, xb)))
    return out


def verdict(records) -> dict:
    accs, excluded, superseded, n_dup, datasets = _collect(records)
    budgets = sorted({k[1] for k in accs})
    pairs = {}
    for (d, b, arm), s in accs.items():
        v = list(s.values())
        pairs[(d, b, arm)] = {"mean": float(np.mean(v)),
                              "sd": float(np.std(v, ddof=1)) if len(v) > 1 else None,
                              "n_seeds": len(v)}
    s1_pb, s1_n = {}, 0
    for b in budgets:
        st = _pair_stats(accs, datasets, b, "pretrained", "random")
        if not st:
            s1_pb[b] = {"wins": 0, "gap": None, "spread": None, "n_datasets": 0, "holds": False}
            continue
        wins = sum(1 for _, g, _ in st if g > 0)
        gap = float(np.mean([g for _, g, _ in st]))
        spread = float(np.mean([s for _, _, s in st]))
        s1_pb[b] = {"wins": wins, "gap": gap, "spread": spread, "n_datasets": len(st),
                    "holds": wins >= S1_MIN_WINS and gap > Z * spread}
        s1_n = max(s1_n, len(st))
    s2_pb, s2_n = {}, 0
    for b in budgets:
        counts = {}
        for c in CONTROLS:
            for e in ENDS:
                st = _pair_stats(accs, datasets, b, c, e)
                counts[(c, e)] = {"count": sum(1 for _, g, s in st if abs(g) > Z * s),
                                  "n_datasets": len(st)}
                s2_n = max(s2_n, len(st))
        s2_pb[b] = {"counts": counts, "holds": any(v["count"] >= S2_MIN_COUNT for v in counts.values())}
    s3 = {}
    for b in budgets:
        for a, o in [("pretrained", "random")] + [(c, e) for c in CONTROLS for e in ENDS]:
            st = _pair_stats(accs, datasets, b, a, o)
            if st:
                spread = float(np.mean([s for _, _, s in st]))
                gap = float(np.mean([g for _, g, _ in st]))
                s3[(a, o, b)] = gap / spread if spread > 0 else None
    return {"S1": {"holds": any(v["holds"] for v in s1_pb.values()), "per_budget": s1_pb,
                   "n_datasets": s1_n},
            "S2": {"holds": any(v["holds"] for v in s2_pb.values()), "per_budget": s2_pb,
                   "n_datasets": s2_n},
            "S3": s3, "pairs": pairs, "excluded": dict(excluded), "superseded": dict(superseded),
            "duplicates": n_dup, "n_datasets_total": len(datasets),
            "budgets": budgets}


def _f(x, nd=4):
    return "n/a" if x is None else f"{x:.{nd}f}"


def render(records) -> str:
    v = verdict(records)
    records = [r for r in records if r.kind == "signal"]
    total = v["n_datasets_total"]
    L = ["# Signal check verdict", "",
         "Exploratory pilot data. Accuracy on a held-out part of the TRAIN split only.", "",
         "## Rules", "", RULES, "", "## Disclosures", "",
         "- TabPFN's own random_state is fixed (extra.tabpfn_random_state), so RocketPFN's seed "
         "spread covers Rocket kernels and support draws only.",
         "- The per-class support draw index equals the seed (extra.support_draw).", ""]
    tabpfn_rs = sorted({r.extra["tabpfn_random_state"] for r in records
                        if "tabpfn_random_state" in r.extra})
    if tabpfn_rs:
        L += [f"- Recorded tabpfn_random_state values: {tabpfn_rs}", ""]
    n_ex = sum(v["excluded"].values())
    n_sup = sum(v["superseded"].values())
    n_ok = len(records) - n_ex - n_sup - v["duplicates"]
    L += ["## Counts", "", "Rule: the last ok record per (dataset, budget, arm, seed) in file order "
          "wins. A failed record is excluded only if no ok record exists for its key.", "",
          f"- signal records read: {len(records)}",
          f"- usable ok cells (after de-duplication): {n_ok}",
          f"- duplicate ok records (last in file order wins): {v['duplicates']}",
          f"- excluded records: {n_ex}"]
    for k, n in sorted(v["excluded"].items()):
        L.append(f"  - {k}: {n}")
    L.append(f"- superseded failures: {n_sup}")
    for k, n in sorted(v["superseded"].items()):
        L.append(f"  - {k}: {n}")
    L += [f"- datasets seen: {total}",
          f"- S1 n_datasets (max over budgets): {v['S1']['n_datasets']}",
          f"- S2 n_datasets (max over budgets and pairs): {v['S2']['n_datasets']}", ""]
    L += ["## S1", ""]
    for b, s in v["S1"]["per_budget"].items():
        L.append(f"- {b}: wins {s['wins']} of {s['n_datasets']} eligible datasets (of {total} seen); "
                 f"gap {_f(s['gap'])}; spread {_f(s['spread'])}; holds {s['holds']}")
    short = any(s["n_datasets"] < 6 for s in v["S1"]["per_budget"].values()) or any(
        c["n_datasets"] < 6 for s in v["S2"]["per_budget"].values() for c in s["counts"].values())
    if short:
        L.append(f"- fewer than 6 datasets eligible: thresholds fixed: S1 needs {S1_MIN_WINS} wins, "
                 f"S2 needs {S2_MIN_COUNT} datasets, against the reduced denominators above")
    L += ["", "## S2", ""]
    for b, s in v["S2"]["per_budget"].items():
        for (c, e), x in s["counts"].items():
            L.append(f"- {b}: {c} vs {e}: {x['count']} of {x['n_datasets']} datasets beyond 2x spread")
        L.append(f"- {b}: holds {s['holds']}")
    L += ["", "## S3 (effect / seed spread, no threshold)", ""]
    for (a, o, b), x in v["S3"].items():
        L.append(f"- {b}: {a} - {o}: {_f(x, 3)}")
    L += ["", "## Per-dataset table", "",
          "| dataset | budget | arm | mean | sd | n_seeds |", "|---|---|---|---|---|---|"]
    for (d, b, a), p in sorted(v["pairs"].items()):
        L.append(f"| {d} | {b} | {a} | {_f(p['mean'])} | {_f(p['sd'])} | {p['n_seeds']} |")
    s1, s2 = v["S1"]["holds"], v["S2"]["holds"]
    if s1 and s2:
        line = "S1 and S2 hold: send the plan."
    elif s1:
        line = "S1 holds, S2 fails: the decomposition is degenerate; rethink the control before sending."
    else:
        line = "S1 fails: the decomposition angle is dead; rethink before sending."
    L += ["", "## Verdict", "", line, ""]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("reports/signal/verdict.md"))
    ap.add_argument("--runlog", type=Path, default=None)
    a = ap.parse_args(argv)
    md = render(read_all(a.runlog))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(md, encoding="utf-8")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
