"""Tests for scripts/paper/equivalence.py on synthetic data.

The report's verdicts depend on three pieces of machinery, so each is pinned here on data whose
answer is known: the two TOST versions (bootstrap on the mean, signed-rank on the median), the
three-way verdict rule, and the minimum detectable effect.  The vectorised signed-rank p-value
used by the power simulation is checked against `scipy.stats.wilcoxon`'s asymptotic branch.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "paper" / "equivalence.py"

spec = importlib.util.spec_from_file_location("equivalence", SCRIPT)
equivalence = importlib.util.module_from_spec(spec)
spec.loader.exec_module(equivalence)


def diffs(mean, sd, n=20, seed=0):
    return np.random.default_rng(seed).normal(mean, sd, n)


# ---------------------------------------------------------------- TOST

def test_bootstrap_tost_equivalent_when_interval_inside_margin():
    # mean 0.000, sd 0.004: the 90% interval is about +-0.002, well inside +-0.02.
    values = diffs(0.0, 0.004)
    entry = equivalence.bootstrap_tost(values, 0.02)
    assert entry["ci_low"] > -0.02 and entry["ci_high"] < 0.02
    assert entry["p"] < 0.05
    assert equivalence.tost_verdict(entry["p"], entry["ci_low"], entry["ci_high"], 0.02) \
        == equivalence.VERDICT_EQUIVALENT


def test_bootstrap_tost_not_equivalent_when_interval_outside_margin():
    # A clear 0.10 effect with small noise: both margins are rejected in the wrong direction.
    values = diffs(0.10, 0.01)
    entry = equivalence.bootstrap_tost(values, 0.02)
    assert entry["ci_low"] > 0.02
    assert entry["p"] > 0.05
    assert equivalence.tost_verdict(entry["p"], entry["ci_low"], entry["ci_high"], 0.02) \
        == equivalence.VERDICT_NOT
    assert equivalence.effect_direction(entry["ci_low"], entry["ci_high"], 0.02).startswith(
        "FM/gain above")


def test_bootstrap_tost_inconclusive_when_interval_straddles_margin():
    # Mean 0 but spread far outside the margin (ten -0.08 and ten +0.08): the interval is about
    # +-0.031, so it straddles both edges of +-0.02.
    values = np.concatenate([np.full(10, -0.08), np.full(10, 0.08)])
    entry = equivalence.bootstrap_tost(values, 0.02)
    assert entry["ci_low"] < -0.02 < 0.02 < entry["ci_high"]
    assert entry["p"] > 0.05
    assert equivalence.tost_verdict(entry["p"], entry["ci_low"], entry["ci_high"], 0.02) \
        == equivalence.VERDICT_INCONCLUSIVE


def test_bootstrap_tost_p_values_are_the_two_tails():
    values = diffs(0.0, 0.02, n=30, seed=3)
    entry = equivalence.bootstrap_tost(values, 0.01, resamples=2000)
    assert entry["p_low"] <= entry["p"]
    assert entry["p_high"] <= entry["p"]
    assert entry["p"] == max(entry["p_low"], entry["p_high"])
    # A margin far outside the data rejects both null hypotheses: TOST p is small.
    assert equivalence.bootstrap_tost(values, 0.20, resamples=2000)["p"] < 0.001


def test_bootstrap_tost_is_deterministic():
    values = diffs(0.01, 0.03, seed=11)
    first = equivalence.bootstrap_tost(values, 0.02)
    second = equivalence.bootstrap_tost(values, 0.02)
    assert first == second


def test_wilcoxon_tost_equivalent_and_not_equivalent():
    # All 20 differences sit inside a +-0.02 margin: both one-sided tests reject.
    values = np.linspace(-0.010, 0.010, 20)
    entry = equivalence.wilcoxon_tost(values, 0.02)
    assert entry["p"] < 0.05
    assert equivalence.tost_verdict(entry["p"], -0.02, 0.02, 0.02) \
        == equivalence.VERDICT_EQUIVALENT

    # All 20 differences are 0.05-0.07, above a 0.02 margin: "median >= +delta" survives.
    shifted = np.linspace(0.05, 0.07, 20)
    entry = equivalence.wilcoxon_tost(shifted, 0.02)
    assert entry["p_high"] > 0.99
    assert entry["p"] > 0.05


def test_wilcoxon_tost_handles_all_zero_differences():
    entry = equivalence.wilcoxon_tost(np.zeros(20), 0.02)
    assert entry["p"] == 1.0


def test_holm_is_step_down_over_the_family():
    # 0.01 and 0.04 in a family of two: 0.02 survives, 0.04 stays below 1.0 unadjusted.
    adjusted = equivalence._holm([0.01, 0.04])
    assert adjusted == pytest.approx([0.02, 0.04])
    assert equivalence._holm([None, 0.01]) == [None, 0.01]


# ---------------------------------------------------------------- power

def test_mde_scales_with_sd_and_n():
    assert equivalence.mde(0.05, 20) == pytest.approx(2.9535 * 0.05 / np.sqrt(20), rel=1e-3)
    assert equivalence.mde(0.10, 20) == pytest.approx(2 * equivalence.mde(0.05, 20))
    assert equivalence.mde(0.05, 80) < equivalence.mde(0.05, 20)
    assert np.isnan(equivalence.mde(float("nan"), 20))


def test_signed_rank_p_matches_scipy_asymptotic():
    rng = np.random.default_rng(7)
    samples = rng.normal(0.02, 0.05, (40, 20))
    ours = equivalence.signed_rank_p_two_sided(samples)
    reference = np.array([wilcoxon(row, method="asymptotic").pvalue for row in samples])
    assert np.allclose(ours, reference, atol=1e-12, rtol=0)


def test_signed_rank_p_handles_ties_like_scipy():
    rng = np.random.default_rng(5)
    samples = np.array([rng.normal(0.01, 0.05, 20)[rng.integers(0, 20, 20)] for _ in range(25)])
    ours = equivalence.signed_rank_p_two_sided(samples)
    reference = np.array([wilcoxon(row, method="asymptotic").pvalue for row in samples])
    assert np.allclose(ours, reference, atol=1e-12, rtol=0)


def test_signed_rank_mde_grows_with_noise():
    small = equivalence.mde_signed_rank(diffs(0.0, 0.02), resamples=2000, seed=0)
    large = equivalence.mde_signed_rank(diffs(0.0, 0.06), resamples=2000, seed=0)
    assert 0.0 < small < large
    # Close to the analytic t-test MDE for a normal shift model (same order of magnitude).
    assert small == pytest.approx(equivalence.mde(0.02, 20), abs=0.01)
