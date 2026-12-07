#!/usr/bin/env python
"""Exploratory equivalence (TOST) and power analysis for the paper's parity claims.

Answers one question only: with the 20 datasets available, could an equivalence claim with a
margin of 1, 2 or 3 accuracy points have been established at all -- and if not, what is the
smallest difference the design can detect?  Everything here is exploratory: the accuracies are
means over seeds of held-out-30%-of-TRAIN evaluations (kinds ``pilot`` and ``signal2`` only),
never the official test split, and the oracle arms are not used.

Accuracies come from the same loader and aggregation as ``scripts/paper/make_assets.py`` (it is
imported, not re-implemented): ``load_cells`` for record de-duplication, ``best_fm_cells`` for the
per-dataset best-FM-minus-best-baseline delta, ``arm_reference_deltas`` for one arm against one
reference, ``probe_gain_series`` for the pretrained-minus-random probe gain.  Each side is
averaged over its own seeds first, then paired by dataset, then datasets are the unit of
resampling -- one value per dataset, 20 datasets.

Comparisons (families, Holm applied inside each family at each margin):

    parity       best FM arm minus best training-free baseline, both budgets
    mantis_full  MantisV2 full fine-tune minus RocketPFN, and minus MR-Hydra, full data
    probe_gain   MantisV2 and UniShape pretrained probe minus random probe, full data
    ladder       ROCKET ladder (E4): MiniRocket + ridge minus MR-Hydra and minus RocketPFN,
                 MR-Hydra minus RocketPFN, both budgets (present once those cells exist)
    fm_minirocket each model's full fine-tune minus MiniRocket + ridge, both budgets (E4;
                 present once the MiniRocket arm has cells)

For every comparison and every margin delta in {0.01, 0.02, 0.03} two paired TOST versions are
reported:

    bootstrap   90% percentile CI of the mean difference over datasets (10000 resamples, fixed
                seed); equivalent when the whole CI lies inside [-delta, +delta].  The matching
                one-sided bootstrap p-values are P*(mean <= -delta) and P*(mean >= delta), and
                the TOST p-value is their maximum.
    signed-rank two one-sided Wilcoxon signed-rank tests, on d + delta (alternative greater) and
                on d - delta (alternative less); TOST p-value is their maximum.

Verdicts: ``equivalent`` when the Holm-adjusted TOST p-value is below 0.05; ``not equivalent``
when the 90% bootstrap CI lies entirely outside [-delta, +delta] (the difference is at least the
margin, in one direction); ``inconclusive`` otherwise.  The CI is the same object in both rows, so
the outside-the-margin branch is shared.

Power: the minimum detectable effect (MDE) at 80% power, alpha 0.05, n=20, from the observed SD
of the paired differences, (t_{0.975,19} + t_{0.80,19}) * SD / sqrt(20) for the paired t-test, and
a shift-model simulation for the signed-rank test (bootstrap resamples of the observed
differences, shifted by a constant, asymptotic two-sided p, 20000 draws, fixed seed).

Outputs (written to --out, default ``reports/equivalence``): ``equivalence.md`` and
``equivalence.csv``.  Determinism: no timestamps; every bootstrap and simulation uses its own
``numpy.random.default_rng(seed)``; iteration order is fixed by module constants.
Run: ``python scripts/paper/equivalence.py``.
"""
from __future__ import annotations

import argparse
import functools
import importlib.util
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata, t as student_t, wilcoxon

DELTAS = (0.01, 0.02, 0.03)
ALPHA = 0.05
POWER = 0.80
BOOTSTRAP_RESAMPLES = 10000
SIM_RESAMPLES = 20000
SEED = 0
SIM_BISECTION = 25
SIM_MAX_EFFECT = 0.5
VERDICT_EQUIVALENT = "equivalent"
VERDICT_NOT = "not equivalent"
VERDICT_INCONCLUSIVE = "inconclusive"

DEFAULT_RUNLOG = Path("runs/runlog.jsonl")
DEFAULT_OUT = Path("reports/equivalence")

FULL = "fraction_1.0"

FAMILIES = ("parity", "mantis_full", "probe_gain", "ladder", "fm_minirocket")

CSV_COLUMNS = [
    "family", "comparison", "key", "budget", "n_datasets",
    "mean_diff", "sd_diff", "median_diff", "ci90_low", "ci90_high",
    "delta", "boot_p_low", "boot_p_high", "boot_p_raw", "boot_p_holm",
    "boot_verdict", "wilcoxon_p_low", "wilcoxon_p_high", "wilcoxon_p_raw",
    "wilcoxon_p_holm", "wilcoxon_verdict", "direction",
    "mde_t", "mde_signed_rank",
]

_FMT = {
    "diff": "{:+.3f}",
    "ci": "[{:+.3f}, {:+.3f}]",
    "p": "{:.3f}",
}


# ---------------------------------------------------------------- loading

@functools.lru_cache(maxsize=1)
def _make_assets():
    """Import scripts/paper/make_assets.py (same directory) as a module, once."""
    path = Path(__file__).with_name("make_assets.py")
    spec = importlib.util.spec_from_file_location("paper_make_assets", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _finite(values) -> np.ndarray:
    array = np.asarray(list(values), dtype=float)
    return array[np.isfinite(array)]


def comparison_rows(cells: pd.DataFrame) -> list[dict]:
    """One entry per comparison: family, label, budget and the per-dataset differences."""
    ma = _make_assets()
    rows: list[dict] = []

    best = ma.best_fm_cells(cells)
    for budget in ma.BUDGETS:
        sub = best[best["budget"] == budget]
        rows.append({
            "family": "parity",
            "key": f"parity_{budget}",
            "budget": budget,
            "label": f"Best FM $-$ best baseline ({ma.BUDGET_LABEL[budget]})",
            "series": sub.set_index("dataset")["delta"].sort_index(),
        })

    for ref in ma.REF_ARMS:
        rows.append({
            "family": "mantis_full",
            "key": f"mantis_full_{ref}",
            "budget": FULL,
            "label": f"MantisV2 full $-$ {ma.REF_LABEL[ref]} (full data)",
            "series": ma.arm_reference_deltas(cells, "full", "mantisv2", FULL, ref).sort_index(),
        })

    for model in ("mantisv2", "unishape"):
        rows.append({
            "family": "probe_gain",
            "key": f"probe_gain_{model}",
            "budget": FULL,
            "label": f"{ma.MODEL_LABEL[model]} probe $-$ probe-random (full data)",
            "series": ma.probe_gain_series(cells, model, FULL).sort_index(),
        })

    # ROCKET ladder (E4).  The family joins the report only once the MiniRocket + ridge arm has
    # cells: a run log without E4 leaves every existing comparison exactly as it was, and the
    # ladder is reported as one block afterwards (three pairs x two budgets).
    has_minirocket = "arm" in cells.columns and bool((cells["arm"] == "minirocket_ridge").any())
    if has_minirocket:
        for left, right in ma.LADDER_PAIRS:
            for budget in ma.BUDGETS:
                series = ma.arm_reference_deltas(cells, left, None, budget, right).sort_index()
                if series.empty:
                    continue
                rows.append({
                    "family": "ladder",
                    "key": f"ladder_{left}_{right}_{budget}",
                    "budget": budget,
                    "label": (f"{ma.REF_LABEL[left]} $-$ {ma.REF_LABEL[right]} "
                              f"({ma.BUDGET_LABEL[budget]})"),
                    "series": series,
                })
    # FM full fine-tune vs MiniRocket + ridge (E4): five models x two budgets, the same
    # seed-mean pairing as the ladder pairs.  Joins with the ladder, only once E4 has cells.
    if has_minirocket:
        for model in ma.ALL_MODELS:
            for budget in ma.BUDGETS:
                series = ma.arm_reference_deltas(cells, "full", model, budget,
                                                 "minirocket_ridge").sort_index()
                if series.empty:
                    continue
                rows.append({
                    "family": "fm_minirocket",
                    "key": f"fm_minirocket_{model}_{budget}",
                    "budget": budget,
                    "label": (f"{ma.MODEL_LABEL[model]} full $-$ MiniRocket "
                              f"({ma.BUDGET_LABEL[budget]})"),
                    "series": series,
                })
    return rows


# ---------------------------------------------------------------- TOST

def bootstrap_draws(values, resamples: int = BOOTSTRAP_RESAMPLES, seed: int = SEED):
    """Resampled means over datasets (one independent default_rng(seed) per call)."""
    array = _finite(values)
    if array.size == 0:
        return np.empty(0)
    rng = np.random.default_rng(seed)
    return array[rng.integers(0, array.size, size=(resamples, array.size))].mean(axis=1)


def bootstrap_tost_from_draws(draws, delta: float, alpha: float = ALPHA) -> dict:
    """Percentile-bootstrap TOST read off a fixed set of resampled means."""
    draws = np.asarray(draws, dtype=float)
    if draws.size == 0:
        return {"ci_low": None, "ci_high": None, "p_low": None, "p_high": None, "p": None}
    low, high = np.percentile(draws, [100.0 * alpha, 100.0 * (1.0 - alpha)])
    total = float(draws.size) + 1.0
    p_low = (float(np.count_nonzero(draws <= -delta)) + 1.0) / total
    p_high = (float(np.count_nonzero(draws >= delta)) + 1.0) / total
    return {"ci_low": float(low), "ci_high": float(high),
            "p_low": p_low, "p_high": p_high, "p": max(p_low, p_high)}


def bootstrap_tost(values, delta: float, resamples: int = BOOTSTRAP_RESAMPLES,
                   seed: int = SEED, alpha: float = ALPHA) -> dict:
    """Percentile-bootstrap TOST: (1 - 2*alpha) CI of the mean, and both one-sided p-values.

    ``p_low`` tests H0: mean <= -delta (rejected when the resampled means sit above -delta);
    ``p_high`` tests H0: mean >= +delta.  The TOST p-value is the larger of the two, so the
    equivalence decision (p < alpha) and "the (1 - 2*alpha) CI is inside [-delta, +delta]" agree.
    """
    array = _finite(values)
    draws = bootstrap_draws(array, resamples=resamples, seed=seed)
    entry = bootstrap_tost_from_draws(draws, delta, alpha=alpha)
    entry["mean"] = float(array.mean()) if array.size else None
    return entry


def wilcoxon_tost(values, delta: float) -> dict:
    """Two one-sided signed-rank tests around the margin: on d+delta and on d-delta."""
    array = _finite(values)
    if array.size == 0:
        return {"p_low": None, "p_high": None, "p": None}
    if np.allclose(array, 0.0):
        return {"p_low": 1.0, "p_high": 1.0, "p": 1.0}
    try:
        p_low = float(wilcoxon(array + delta, alternative="greater").pvalue)
        p_high = float(wilcoxon(array - delta, alternative="less").pvalue)
    except ValueError:
        return {"p_low": None, "p_high": None, "p": None}
    if not (math.isfinite(p_low) and math.isfinite(p_high)):
        return {"p_low": None, "p_high": None, "p": None}
    return {"p_low": p_low, "p_high": p_high, "p": max(p_low, p_high)}


def tost_verdict(p_adjusted: float | None, ci_low: float | None, ci_high: float | None,
                 delta: float, alpha: float = ALPHA) -> str:
    """equivalent / not equivalent / inconclusive, from the adjusted TOST p and the 90% CI."""
    if p_adjusted is not None and p_adjusted < alpha:
        return VERDICT_EQUIVALENT
    if ci_low is not None and ci_high is not None:
        if ci_low > delta or ci_high < -delta:
            return VERDICT_NOT
    return VERDICT_INCONCLUSIVE


def effect_direction(ci_low: float | None, ci_high: float | None, delta: float) -> str:
    """Which side is ahead when the CI lies entirely outside the margin (empty otherwise)."""
    if ci_low is None or ci_high is None:
        return ""
    if ci_low > delta:
        return "FM/gain above the margin"
    if ci_high < -delta:
        return "FM/gain below the margin"
    return ""


# ---------------------------------------------------------------- power

def mde(sd: float, n: int, alpha: float = ALPHA, power: float = POWER) -> float:
    """Minimum detectable effect of the two-sided paired t-test: (t_a + t_b) * SD / sqrt(n)."""
    if not math.isfinite(sd) or n < 2:
        return float("nan")
    quantiles = student_t.ppf(1.0 - alpha / 2.0, n - 1) + student_t.ppf(power, n - 1)
    return float(quantiles * sd / math.sqrt(n))


def signed_rank_p_two_sided(samples) -> np.ndarray:
    """Row-wise two-sided signed-rank p-values, normal approximation without continuity correction.

    Matches ``scipy.stats.wilcoxon(..., method="asymptotic", correction=False)`` to machine
    precision (asserted in tests/test_equivalence.py); ties in |d| enter the ranks as average
    ranks and their correction enters the variance.  Vectorised so the power simulation below can
    draw tens of thousands of samples.
    """
    array = np.atleast_2d(np.asarray(samples, dtype=float))
    rows, n = array.shape
    if n < 1:
        return np.ones(rows)
    absolute = np.abs(array)
    ranks = rankdata(absolute, axis=1)
    statistic = np.where(array > 0, ranks, 0.0).sum(axis=1)
    centre = n * (n + 1) / 4.0
    ordered = np.sort(absolute, axis=1)
    first = np.ones_like(ordered, dtype=bool)
    first[:, 1:] = ordered[:, 1:] != ordered[:, :-1]
    group = np.cumsum(first, axis=1) - 1
    sizes = np.zeros((rows, n))
    np.add.at(sizes, (np.repeat(np.arange(rows), n), group.ravel()), 1.0)
    tie_correction = (sizes ** 3 - sizes).sum(axis=1)
    variance = (n * (n + 1) * (2 * n + 1) - tie_correction / 2.0) / 24.0
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (statistic - centre) / np.sqrt(variance)
    pvalue = 2.0 * norm.sf(np.abs(z))
    return np.clip(np.nan_to_num(pvalue, nan=1.0), 0.0, 1.0)


def mde_signed_rank(values, power: float = POWER, alpha: float = ALPHA,
                    resamples: int = SIM_RESAMPLES, seed: int = SEED,
                    bisection: int = SIM_BISECTION) -> float:
    """Simulation MDE of the two-sided signed-rank test under a shift model.

    Bootstrap resamples of the observed differences (also drawn once, with a fixed seed) are
    shifted by a constant effect; power at that effect is the fraction of resamples whose
    two-sided asymptotic signed-rank p-value is below alpha.  Bisection on the effect finds the
    smallest one reaching the target power.
    """
    array = _finite(values)
    if array.size < 2:
        return float("nan")
    rng = np.random.default_rng(seed)
    base = array[rng.integers(0, array.size, size=(resamples, array.size))]

    def achieved(effect: float) -> float:
        return float(np.mean(signed_rank_p_two_sided(base + effect) < alpha))

    low, high = 0.0, SIM_MAX_EFFECT
    if achieved(low) >= power:
        return 0.0
    if achieved(high) < power:
        return float("nan")
    for _ in range(bisection):
        middle = 0.5 * (low + high)
        if achieved(middle) >= power:
            high = middle
        else:
            low = middle
    return float(high)


# ---------------------------------------------------------------- report

def _holm(pvalues: list[float | None]) -> list[float | None]:
    ma = _make_assets()
    adjusted = ma.holm_adjust({index: pvalue for index, pvalue in enumerate(pvalues)})
    return [adjusted[index] for index in range(len(pvalues))]


def analyse(rows: list[dict]) -> pd.DataFrame:
    """One row per (comparison, margin): descriptive statistics, both TOST versions, the MDEs."""
    records = []
    for row in rows:
        values = _finite(row["series"].to_numpy(dtype=float))
        n = int(values.size)
        sd = float(values.std(ddof=1)) if n > 1 else float("nan")
        # The percentile interval does not depend on the margin: draw once per comparison.
        draws = bootstrap_draws(values)
        interval = bootstrap_tost_from_draws(draws, 0.0)
        records.append({
            "family": row["family"], "comparison": row["label"], "key": row["key"],
            "budget": row["budget"], "n_datasets": n,
            "mean_diff": float(values.mean()) if n else None,
            "sd_diff": sd, "median_diff": float(np.median(values)) if n else None,
            "ci90_low": interval["ci_low"], "ci90_high": interval["ci_high"],
            "mde_t": mde(sd, n), "mde_signed_rank": mde_signed_rank(values),
            "values": values, "draws": draws,
        })

    output = []
    for family in FAMILIES:
        members = [record for record in records if record["family"] == family]
        for delta in DELTAS:
            boot = [bootstrap_tost_from_draws(record["draws"], delta) for record in members]
            signed = [wilcoxon_tost(record["values"], delta) for record in members]
            boot_holm = _holm([entry["p"] for entry in boot])
            signed_holm = _holm([entry["p"] for entry in signed])
            for position, record in enumerate(members):
                ci_low, ci_high = boot[position]["ci_low"], boot[position]["ci_high"]
                output.append({
                    "family": family, "comparison": record["comparison"],
                    "key": record["key"], "budget": record["budget"],
                    "n_datasets": record["n_datasets"],
                    "mean_diff": record["mean_diff"], "sd_diff": record["sd_diff"],
                    "median_diff": record["median_diff"],
                    "ci90_low": ci_low, "ci90_high": ci_high, "delta": delta,
                    "boot_p_low": boot[position]["p_low"],
                    "boot_p_high": boot[position]["p_high"],
                    "boot_p_raw": boot[position]["p"], "boot_p_holm": boot_holm[position],
                    "boot_verdict": tost_verdict(boot_holm[position], ci_low, ci_high, delta),
                    "wilcoxon_p_low": signed[position]["p_low"],
                    "wilcoxon_p_high": signed[position]["p_high"],
                    "wilcoxon_p_raw": signed[position]["p"],
                    "wilcoxon_p_holm": signed_holm[position],
                    "wilcoxon_verdict": tost_verdict(signed_holm[position], ci_low, ci_high,
                                                     delta),
                    "direction": effect_direction(ci_low, ci_high, delta),
                    "mde_t": record["mde_t"], "mde_signed_rank": record["mde_signed_rank"],
                })
    frame = pd.DataFrame(output)[CSV_COLUMNS]
    frame["family"] = pd.Categorical(frame["family"], categories=list(FAMILIES), ordered=True)
    return frame.sort_values(["family", "key", "delta"]).reset_index(drop=True)


def _fmt_p(value: float | None) -> str:
    if value is None or not math.isfinite(float(value)):
        return "--"
    return "<0.001" if value < 0.001 else _FMT["p"].format(value)


def _fmt_diff(value: float | None) -> str:
    if value is None or not math.isfinite(float(value)):
        return "--"
    if abs(value) < 0.0005:
        return "0.000"
    return _FMT["diff"].format(value)


def _fmt_ci(low: float | None, high: float | None) -> str:
    if low is None or high is None:
        return "--"
    return _FMT["ci"].format(low, high)


def render_markdown(frame: pd.DataFrame, counts: dict) -> str:
    """The report: provenance, description table, TOST table, plain reading, definitions."""
    lines = [
        "# Exploratory equivalence (TOST) and power analysis",
        "",
        "Generated by `scripts/paper/equivalence.py` from `runs/runlog.jsonl` "
        f"(kinds pilot, signal2; {counts['records']} records, {counts['cells']} de-duplicated "
        "cells). Accuracy is the mean over seeds of the held-out 30% of the TRAIN split; the "
        "official test split is never read and no oracle arm is used. Every value below is "
        "exploratory.",
        "",
        "Scope: this answers the review item that the paper's parity claims need a TOST and a "
        "power statement (`experiments/reviews/paper_r4.md`); it adds no new experiment and no "
        "new accuracy.",
        "",
        "## Comparisons",
        "",
        "Per-dataset differences (seeds averaged first, then paired by dataset, 20 datasets). "
        f"The 90% CI is the percentile bootstrap over datasets ({BOOTSTRAP_RESAMPLES:,} "
        f"resamples, seed {SEED}); MDE is the minimum detectable effect at "
        f"{int(round(POWER * 100))}% power, alpha {ALPHA}, n=20, from the observed SD of the "
        "paired differences.",
        "",
        "| Comparison | n | Mean diff. | SD | Median | 90% CI | MDE (t-test) | "
        "MDE (signed-rank) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    first = frame.drop_duplicates("key")
    for _, row in first.iterrows():
        lines.append("| " + " | ".join([
            row["comparison"], str(int(row["n_datasets"])), _fmt_diff(row["mean_diff"]),
            f"{row['sd_diff']:.3f}", _fmt_diff(row["median_diff"]),
            _fmt_ci(row["ci90_low"], row["ci90_high"]),
            f"{row['mde_t']:.3f}", f"{row['mde_signed_rank']:.3f}",
        ]) + " |")

    family_sizes = (frame.drop_duplicates("key").groupby("family", observed=True).size()
                    if not frame.empty else pd.Series(dtype=int))
    family_text = (", ".join(f"{family} {count}" for family, count in family_sizes.items())
                   or "no family")
    lines += [
        "",
        "## TOST at three margins",
        "",
        "`equivalent` = Holm-adjusted TOST p < 0.05; `not equivalent` = the 90% CI lies entirely "
        "outside [-delta, +delta]; `inconclusive` = neither. Holm is applied across the "
        "comparisons of one family at each margin, separately for each test version (family "
        f"sizes: {family_text}). The outside-"
        "the-margin check uses the same bootstrap 90% CI in both rows, so the two versions can "
        "only differ in the `equivalent` verdict.",
        "",
        "| Comparison | delta | Mean diff. [90% CI] | Median | bootstrap p (Holm) | verdict | "
        "signed-rank p (Holm) | verdict |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join([
            row["comparison"], f"{row['delta']:.2f}",
            f"{_fmt_diff(row['mean_diff'])} {_fmt_ci(row['ci90_low'], row['ci90_high'])}",
            _fmt_diff(row["median_diff"]),
            _fmt_p(row["boot_p_holm"]), row["boot_verdict"],
            _fmt_p(row["wilcoxon_p_holm"]), row["wilcoxon_verdict"],
        ]) + " |")

    two = frame[np.isclose(frame["delta"], 0.02)]
    wide = frame.drop_duplicates("key")
    equivalent_boot = int((two["boot_verdict"] == VERDICT_EQUIVALENT).sum())
    equivalent_signed = int((two["wilcoxon_verdict"] == VERDICT_EQUIVALENT).sum())
    flagged = int(((frame["boot_verdict"] == VERDICT_NOT)
                   | (frame["wilcoxon_verdict"] == VERDICT_NOT)).sum())
    smallest_mde = float(wide["mde_t"].min())
    largest_mde = float(wide["mde_t"].max())
    below_two = int((wide["mde_t"] > 0.02).sum())
    ties = two[two["boot_verdict"] != two["wilcoxon_verdict"]]
    has_ladder = bool((frame["family"] == "ladder").any())
    has_fm_pairs = bool((frame["family"] == "fm_minirocket").any())
    keyed = frame.drop_duplicates("key").set_index("key")
    skew_text = ""
    if "mantis_full_rocketpfn" in keyed.index:
        skew = keyed.loc["mantis_full_rocketpfn"]
        skew_text = (f" (MantisV2 full minus RocketPFN has mean {skew['mean_diff']:+.3f} and "
                     f"median {skew['median_diff']:+.3f})")
    if flagged == 0:
        flagged_text = (f"none of the {len(frame)} comparison-margin cells is declared "
                        "not equivalent")
    elif flagged == 1:
        flagged_text = (f"1 of the {len(frame)} comparison-margin cells is declared "
                        "not equivalent")
    else:
        flagged_text = (f"{flagged} of the {len(frame)} comparison-margin cells are declared "
                        "not equivalent")
    reading = [
        "",
        "## Plain reading",
        "",
        (f"At a two-point margin the bootstrap TOST calls {equivalent_boot} of the {len(two)} "
         f"comparisons equivalent and the signed-rank TOST calls {equivalent_signed}, the "
         f"remaining verdicts are inconclusive, and {flagged_text}. "
         f"With 20 datasets the smallest difference detectable at "
         f"{int(round(POWER * 100))}% power "
         f"runs from {smallest_mde:.3f} accuracy for the tightest comparison to "
         f"{largest_mde:.3f} for the widest, so the MDE exceeds a 0.02 margin in {below_two} of "
         f"the {len(wide)} comparisons. "
         + (f"The two versions disagree in {len(ties)} of the {len(two)} comparisons at this "
            "margin because the bootstrap TOST is about the mean difference and the signed-rank "
            "TOST about the median shift, which separate where the per-dataset differences are "
            "skewed." if len(ties) else
            "The two versions agree at this margin because the per-dataset differences are close "
            "to symmetric.")),
        "",
        "## Definitions and caveats",
        "",
        "- Differences are per dataset (one value per dataset after averaging seeds), never "
        "per seed; datasets are the resampling unit, so the intervals describe variation across "
        "datasets, not across seeds.",
        "- The bootstrap TOST uses the 90% percentile interval (= two one-sided tests at 0.05) "
        "and the matching one-sided tail fractions as p-values; it is a test about the mean of "
        "the per-dataset differences. The signed-rank TOST uses `scipy.stats.wilcoxon` on "
        "d + delta (alternative greater) and d - delta (alternative less), with its default "
        "exact handling for n <= 25 and no ties; it is a test about the median shift of those "
        "differences. The two can disagree where mean and median differ" + skew_text + ".",
        "- Holm adjustment is inside one comparison family (parity: two budgets; MantisV2 full: "
        "two references; probe gain: two models"
        + ("; ladder: three pairs x two budgets" if has_ladder else "")
        + ("; FM vs MiniRocket: five models x two budgets" if has_fm_pairs else "")
        + ") at one margin. Margins are not corrected "
        "against each other: they are three separate sensitivity analyses of the same data, so "
        "the verdict at 0.03 is not evidence for the verdict at 0.01.",
        "- MDE (t-test) is (t_{0.975,19} + t_{0.80,19}) * SD / sqrt(20), the standard "
        "two-sided formula. MDE (signed-rank) is a shift-model simulation: bootstrap resamples "
        f"of the observed differences ({SIM_RESAMPLES:,} draws, seed {SEED}) are shifted by a "
        "constant and the fraction with two-sided asymptotic signed-rank p < alpha is the power; "
        "bisection finds the smallest shift reaching the target power.",
        "- These are equivalence tests of a mean or median difference, not of every dataset: an "
        "interval inside the margin says the centre of the effect is small, not that no dataset "
        "differs by more.",
        "- Nothing here is a confirmatory result; margins, dataset set and stopping rule for a "
        "confirmatory study are unsettled.",
    ]
    return "\n".join(lines + reading) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runlog", type=Path, default=DEFAULT_RUNLOG)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    ma = _make_assets()
    cells, summary = ma.load_cells(args.runlog)
    rows = comparison_rows(cells)
    frame = analyse(rows)

    args.out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out / "equivalence.csv", index=False)
    counts = {"records": int(summary.get("records_raw", 0)), "cells": int(len(cells))}
    (args.out / "equivalence.md").write_text(render_markdown(frame, counts), encoding="utf-8")

    print(f"wrote {args.out / 'equivalence.csv'} and {args.out / 'equivalence.md'}")
    for _, row in frame[np.isclose(frame["delta"], 0.02)].iterrows():
        print(f"{row['comparison']:<48} bootstrap={row['boot_verdict']:<15} "
              f"signed-rank={row['wilcoxon_verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
