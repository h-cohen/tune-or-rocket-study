# paper_r9 — final pre-arXiv fact-check and reviewer pass (paper v12)

Scope: demanding reviewer + fact-checker over `paper/main.tex` v12 (`77675f5f`), the first check of
v11/v12 since the full check `experiments/reviews/paper_r8.md` (run on v10). Repo untouched except
this file; build tree `/tmp/opencode/paperbuild_r9` (outside the repo); nothing committed; no
sub-agents, no GPU, no secrets. Evidence base per prompt: `paper/generated/*.tex`,
`paper/generated/provenance.md`, `reports/equivalence/`, `reports/baseline_validation/summary.md`;
plus, for special-attention items, `experiments/reviews/citation_check_r4.md` and read-only access to
`runs/runlog.jsonl` (r8 precedent), and direct fetches of the two repository URLs.

## BUILD

Recipe `experiments/reviews/paper-assets_fix3.md` §3, faithfully (nothing installed): fresh copies of
`paper/main.tex`, `paper/refs.bib`, `paper/generated/` in `/tmp/opencode/paperbuild_r9`; `sty/` =
real `booktabs.sty` + hyperref dep chain (`pdftexcmds.sty`, `infwarerr.sty`) from the cached tectonic
bundle, system hyperref kept, no-op `xcolor.sty` stub (the `\todo` macro is defined but never used in
v12, so the stub affects nothing); `pdflatex -> bibtex -> pdflatex x2` with `TEXINPUTS="./sty:"`
(`latexmk` absent on the host, as in fix3 §3 and r8).

- **Pages:** 8 total (letter). Body pages 1–5 (Limitations p.5 top, Reproducibility p.5); References
  p.5–6; Appendix A (All arms) p.7; Appendix B (Equivalence and power) p.8; Appendix C (Setup
  details) p.8. No page limit (arXiv).
- **Errors / undefined:** 0 (`^!` = 0). Undefined references/citations/macros: 0; all 67 `\num...`
  macros used are defined (368 registered, 0 `--`); no `??` in the PDF text; bibtex clean.
- **Overfull boxes:** 0 (so none > 5 pt). Underfull 0, missing characters 0.
- **Float order:** Table 1 (`tab:stats-full`, p.2) < Figure 1 (`fig:delta`, p.3) < Table 2
  (`tab:oracle`, p.4) < Table 3 (`tab:pretrain`, p.4) < Table 4 (`tab:main`, p.7) < Table 5
  (`tab:equiv`, p.8). Numbering = page order; no float inversion.

## R8 STATUS (2 wrong facts + R1–R9)

1. **Wrong 1 (related-work direction clause) — PARTLY.** The "consistent in direction ... but not for
   MOMENT" error is gone, but the replacement is still inaccurate (FACTS wrong 1): "The first finds
   pretraining gains of 1.4--5.2 points (2.6 on average, with only one model significant after
   correction), comparable to ours for MantisV2 and UniShape and below our gains for MOMENT-large and
   Chronos-Bolt". r8's second sub-issue (isiacik et al. did not test UniShape) is not addressed: the
   clause again pairs their study with our UniShape numbers.
2. **Wrong 2 (mis-signed −0.124) — FIXED.** Now: "Averaged over the five models and both budgets, the
   accuracy of a linear probe on a randomly initialised foundation model minus that of MR-Hydra is
   \numRandomProbeMinusMrhydraMean{}." (= "is -0.124": correct sign frame; averaging scope stated,
   matches the 200 paired dataset cells in provenance).
3. **R1 (oracle overstatement) — FIXED.** "No rule for choosing among these six settings can exceed
   it." and the abstract's "an upper bound on what choosing among its settings can achieve" — both
   now correctly scoped to the six swept settings.
4. **R2 (probe vs head undefined) — FIXED.** Setup now defines the probe ("a standardised-feature
   logistic regression on the frozen backbone's features, no gradient training") and Appendix C
   ("Features and heads") states what each model pools and what the trained head is; probe and head
   arms use the same frozen features.
5. **R3 (related-work clause) — PARTLY.** Rewritten but not as suggested; see wrong 1.
6. **R4 (sign frame + averaging) — FIXED.** See item 2.
7. **R5 (recipe constants only in code) — PARTLY.** "The recipe constants are defined in
   \texttt{tor/signal/recipe.py} and used by \texttt{tor/train.py}" added (both files exist), and GPU
   models are named; but the named GPU sentence is itself wrong (FACTS wrong 3), and the
   Reproducibility section still does not name the environment (`requirements.lock`) or the run-log
   commit, both r8 suggestions.
8. **R6 (dataset names missing) — FIXED.** Appendix C lists all 20 names; the set equals provenance
   Coverage exactly (order differs: the paper uses the selection-rule hash order).
9. **R7 (oracle seed-0 asymmetry) — FIXED.** "It still trails the best baseline (both at seed 0) for
   every model at both budgets".
10. **R8 (opaque wording) — FIXED.** "all claims rest on the Holm-corrected tests, and the intervals
    report effect sizes" and "all of the 70\%" adopted as suggested. Caveat: the adopted "all claims"
    phrasing over-scopes — see FACTS wrong 2.
11. **R9 (author block / acknowledgement) — PARTLY.** The author block now lists both authors
    ("Hadar Cohen \and Raja Giryes\\Tel Aviv University"); there is still no acknowledgement or
    funding line (Director's call).

Counts: FIXED 7, PARTLY 4, **NOT FIXED 0**.

## FACTS

87 claims checked (every sentence with a number, significance claim, ranking or all/every/none
quantifier; includes all uses of "significant", "not significantly different", "equivalent",
"comparable"; "parity", "indistinguishable", "no detectable difference" no longer occur in v12).
**4 wrong**, 7 not verifiable in the evidence base (listed below), 76 confirmed.

### Wrong (quoting sentence -> correct)

1. Related work: "The first finds pretraining gains of 1.4--5.2 points (2.6 on average, with only one
   model significant after correction), **comparable to ours for MantisV2 and UniShape** and below
   our gains for MOMENT-large and Chronos-Bolt" -> **wrong as written.** Their gains are 1.43–5.19
   points (`citation_check_r4.md`); our probe gains for MantisV2 and UniShape are +0.006 and +0.010
   (0.6 and 1.0 points; full data, `tab_pretrain`/`tab_stats_pretrain`; 5-per-class +0.007/+0.003) —
   not comparable in magnitude (their smallest gain is ~40% above our larger of the two, their
   largest ~5×), and isiacik et al. tested MOMENT Small/Base/Large, Mantis, MantisV2, UniTS, NuTime —
   **not UniShape**, so the clause again implies a coverage their study does not have. The "below our
   gains for MOMENT-large and Chronos-Bolt" half is correct (8.3 and 13.1 points). Suggested
   correction: "The first finds pretraining gains of 1.4--5.2 points (2.6 on average, with only one
   model significant after correction), larger than our near-zero probe gains for MantisV2 (0.6
   points) and UniShape (1.0 point) and below our gains for MOMENT-large and Chronos-Bolt (8.3 and
   13.1 points); it did not test UniShape."
2. Limitations: "Twenty datasets give limited power; **all claims rest on the Holm-corrected tests**,
   and the intervals report effect sizes." -> **overbroad quantifier.** The paper's rank claims rest
   on the Friedman and Nemenyi tests (Results, Figure 1 right; provenance `fig_cd`), and "not
   significantly associated with training-set size" on uncorrected Spearman p (provenance Definitions
   applies Holm only to the Wilcoxon families). Correct: "all claims of an accuracy difference
   between arms rest on the Holm-corrected tests; the rank comparisons rest on the Friedman and
   Nemenyi tests, and the intervals report effect sizes."
3. Appendix C: "Runs used RTX 2080 Ti GPUs, and **a few cells used an RTX A6000**." -> **wrong for the
   reported runs.** Every GPU record of the kinds `make_assets` reads (pilot, signal2; provenance
   Source) is `"NVIDIA GeForce RTX 2080 Ti"` — 5,651 records, zero A6000. All 52 `"NVIDIA RTX A6000"`
   records are kind `probe` (early exploratory runs backing no number in the paper). Correct: "Runs
   behind this paper used RTX 2080 Ti GPUs." (or add "early exploratory runs, not part of these
   results, also used an RTX A6000").
4. Reproducibility: "the code, the dataset-selection rule and the fixed splits, the run records and
   the generated assets are in the repository accompanying this paper,
   \url{https://github.com/h-cohen/tune-or-rocket}" -> **not true at that URL as of 2026-12-02.**
   Fetched today: the URL is an empty placeholder (1 commit; `.gitignore`, `LICENSE`, `README.md`
   only) — none of the claimed artifacts are there. The working repository's `git remote origin` is
   `https://github.com/h-cohen/tune-or-rocket-study.git`, which 404s publicly (private). r8 recorded
   this URL as "matches `git remote origin` exactly"; that no longer holds (remote renamed/changed
   since r8, or r8 erred). Fix before posting: push the repository content (code, selection rule,
   `splits/`, `runs/runlog.jsonl`, `paper/generated/`) to the stated URL and make it public, or
   restate the URL to the real public repository.

### Not verifiable in the evidence base (carried; not counted wrong)

- Setup recipe constants (AdamW/wd 0.01, 10% warm-up, LR grid, `min(100,max(10,ceil(500/s)))`, "final
  epoch ... no early stopping", "share one recipe"): code-level; v12 now points to
  `tor/signal/recipe.py` + `tor/train.py` (both files exist) — the pointer is accurate, the constants
  themselves are still not re-verifiable from the r9 evidence base (same status as r8).
- Probe internals ("standardised-feature logistic regression"), feature dimensions ("256 / 128
  dimensions per channel"), head architectures, checkpoint IDs (`paris-noah/MantisV2`,
  `AutonLab/MOMENT-1-base`/`-large`, `amazon/chronos-bolt-base`, `qianlima-lab/UniShape` commit
  `78d3265`): code/HF-level, outside the evidence base.
- `auer2025pretrained` ("use frozen forecasting models as zero-shot feature extractors") and
  `xu2025specialized` ("do not beat well-tuned supervised baselines") summaries: consistent with the
  cited titles/venues in `refs.bib`; full texts not fetched in this pass.

Verified with read-only run-log access (outside the evidence base, r8 precedent): grid sweep values —
`runs/runlog.jsonl` grid cells contain exactly lr ∈ {3e-05, 1e-04, 3e-04} and epoch_multiplier ∈
{1, 3} ("default and three times longer", "six settings" ✓); GPU models (wrong 3 above).

### Confirmed (highlights; all 76 agree with their sources)

- **Abstract.** 20 datasets, five models, both budgets, two baselines ✓ (numbers.tex, tab_main);
  "No model is more accurate than RocketPFN at either budget" ✓ (all 10 `FullDelta*Rocketpfn` < 0);
  "four of the five significantly less accurate ... with full data" ✓ (Holm p = 0.014/0.016/0.018/
  0.006 for MOMENT-base/large, Chronos-Bolt, UniShape; MantisV2 0.185); oracle "does not change this"
  ✓ (all 10 oracle means < 0 vs best free); "not significantly different from zero for MantisV2 and
  UniShape" ✓ (one-sided Holm p = 0.619/0.342); "random-weight features ... strongest of the five
  with full data" ✓ (rand column 0.842/0.815 top-2 of 0.842/0.815/0.776/0.769/0.725).
- **Setup.** Dataset rule matches the committed rule (fix3 §4: equal length, no missing, length ≥16,
  2–10 classes, ShapeletSim excluded, sha256 name order, ≥8 per class in the 70% pool, stop at 20) ✓;
  70/30 fixed split ✓; "Every arm we report is run with \numNSeeds{} seeds" ✓ (pilot/signal2 seeds
  [0,1,2]; grid/oracle seed 0, disclosed; carried from r8's run-log verification); MR-Hydra = aeon
  1.6.0 defaults re-assembled, only threading/kernel seeds differ ✓; RocketPFN = 10×1,000 kernels,
  TabPFN v2.5, 8 estimators ✓ (`citation_check_r4.md` §4, baseline_configs.md); bootstrap 10,000 /
  Wilcoxon two-sided (baselines), one-sided (controls) / Holm within family ✓ (provenance Definitions).
- **Results.** All tabled means/CIs/p match `tab_stats_full`, `tab_stats_bestfm`,
  `tab_stats_pretrain`, `numbers.tex` exactly. "Every mean difference is negative" ✓ (20/20 in
  Table 1); MantisV2 CIs ✓; "interval excludes zero, corrected test separates MantisV2 from neither
  baseline" ✓ (CI [-0.047,-0.003]; p=0.185/0.679); "about two points" ✓ (0.022); best-FM construction
  ✓ (provenance Definitions: max over seed means of full/LoRA/FT-TabPFN × 5 models vs max of the two
  baselines); "not significantly different from the baselines" ✓ (Holm p=1.000 both budgets);
  W/T/L 8/3/9, 6/6/8 ✓; Spearman ρ/p ✓ (−0.362/0.117, −0.192/0.418, "not significantly associated"
  matches); ranks ✓ (RocketPFN 2.40 first, MantisV2 2.88, MR-Hydra 2.92, other four 4.40–5.67,
  Friedman p<0.001); CD sentence ✓ (gaps vs 2.40: MOMENT-base 2.38, MOMENT-large 2.55, UniShape 3.27
  all > CD 2.01; Chronos-Bolt 2.00 "just inside"); fig caption "not significantly different
  (Nemenyi)" ✓ (provenance fig_cd, Nemenyi CD 2.014, k=7, N=20).
- **Tuning/oracle.** Grid values ✓ (read-only run log, above); "kept, per dataset, the setting with
  the best accuracy on the evaluation split" and "trained on all training data of its budget
  (80%→100% retrained)" ✓ (provenance Oracle; E1/E2 inner-80% cells excluded at full data); "maximum
  of six ... biases upwards" ✓; "trails ... for every model at both budgets" ✓ (10/10 oracle means
  < 0); "with full data the interval excludes zero for all five" ✓ (−0.017/−0.039/−0.029/−0.046/
  −0.025 full-data CIs all strictly negative); MantisV2 "best model ... −0.017 [−0.036, −0.002], 4
  wins in 20" ✓.
- **Pretraining.** Probe gains ✓ (+0.131 [+0.093,+0.168] Chronos-Bolt, +0.083 MOMENT-large, +0.049
  MOMENT-base); "not significantly different from zero" ✓ (MantisV2 +0.006 p=0.619; UniShape +0.010
  p=0.342 — see REVIEW minor 2 on wording); "Fine-tuning shows the same ordering" ✓ (FT−scratch:
  +0.273 > +0.068 > +0.029 = probe-gain order for the three models with a scratch control);
  scratch gaps ✓ (+0.273/+0.068); MantisV2 "+0.029 [+0.013, +0.048]: small but significant" ✓
  (one-sided Holm p=0.006); "two models that gain least ... random-weight features are strongest" ✓;
  "minus that of MR-Hydra is −0.124" ✓ (mean of the 10 `RandomProbeMinusMrhydra*` = −0.1244).
- **Cost.** 17.1 / 89.2 / 7.9 GPU-hours and ≤57.3 CPU core-hours, shared-host upper bound ✓
  (provenance Per output; "across all datasets, budgets and seeds" matches the GPU-hour definition).
- **Related work** (vs `citation_check_r4.md`): "1.4–5.2 points (2.6 on average, with only one model
  significant after correction)" ✓ (1.43–5.19, 2.58, only NuTime after Holm); "up to 23 points; its
  two forecasters include Chronos-Bolt" ✓; "in line with ours for Chronos-Bolt" ✓ (+0.131);
  "still lose to the strongest non-pretrained baseline in most settings" ✓ (15/17 settings);
  contribution sentence ✓. See wrong 1 for the comparability clause.
- **Limitations.** "six comparisons at a two-point margin, the bootstrap TOST is equivalent in
  \numEquivCountBootstrapDTwo{} (=0) and the signed-rank TOST in \numEquivCountSignedRankDTwo{} (=2)"
  ✓ (`reports/equivalence/equivalence.md`, `tab_equiv`; "six comparisons" ✓, δ=0.02 ✓); "MDE at 80%
  power is 0.024 to 0.069" ✓; "we do not claim equivalence" + "(this is not a test of equivalence)"
  ✓ consistent with the TOST table's exploratory labelling; "from-scratch control ... three of the
  five" ✓; "matches aeon's \texttt{MultiRocketHydraClassifier} predictions exactly on six datasets
  and three seeds" ✓ (18/18 cells, identical predicted labels); "no official RocketPFN code exists"
  ✓ per `baseline_validation/summary.md` (verified 2026-11; time-sensitive for the arXiv posting);
  MOMENT/UniShape UCR-pretraining and MantisV2 synthetic-only ✓ (externally verified in r8 against
  the model papers, sentences unchanged); scope quantifiers ("Only two ROCKET-family classifiers ...,
  no claim about MiniRocket or MultiRocket alone, multivariate data, or the causes") ✓.
- **Reproducibility.** "generated ... by scripts/paper/make\_assets.py" ✓ (provenance; tab_equiv via
  the imported `scripts/paper/equivalence.py`, as r8 accepted). See wrong 4 for the URL claim.
- **Appendix C.** The 20 dataset names = provenance Coverage set exactly ✓; "the fixed epochs with no
  early stopping" consistent with Setup ✓.

## REVIEW

[major] 1. The Reproducibility repository claim (FACTS wrong 4) is the one hard blocker before arXiv:
a reader following the stated URL finds an empty placeholder repository with none of the artifacts
the sentence promises. Either publish `splits/`, `runs/runlog.jsonl`, `paper/generated/`, the code
and the selection rule to `h-cohen/tune-or-rocket` before posting, or restate the URL to the real
public repository.

[major] 2. Related-work clause (FACTS wrong 1; r8 R3 still open in substance): "comparable to ours
for MantisV2 and UniShape" misstates the magnitudes and again juxtaposes UniShape with a study that
did not test it. This is the sentence that held r8's wrong fact 1; two rewrites later it still does
not match the sources — please use the correction in FACTS wrong 1.

[major] 3. "all claims rest on the Holm-corrected tests" (FACTS wrong 2) is an overstatement the
paper's own Results falsify (Friedman/Nemenyi rank claims, Spearman correlation). The Setup's
version is correctly scoped ("Claims of a difference rest on the corrected test"); mirror it.

[minor] 4. "the bootstrap TOST is equivalent in \numEquivCountBootstrapDTwo{} and the signed-rank TOST
in \numEquivCountSignedRankDTwo{}" renders as "...equivalent in 0 and the signed-rank TOST in 2" —
dangling units. Add "of the six comparisons" (or "0 of 6 ... 2 of 6").

[minor] 5. "the improvement is not significantly different from zero" rests on one-sided (greater)
Holm tests (0.619/0.342); "not significantly greater than zero" matches the test exactly (the 95%
CIs straddle zero either way, so nothing substantive changes). Same phrasing note for the abstract.

[minor] 6. R5 residual: the Reproducibility section still does not name the environment
(`requirements.lock`) or the run-log commit (`57c9754`, per provenance) that the artifacts were
built from — both cheap, reader-useful additions now that v12 has the code pointers.

[minor] 7. R9 residual: two authors are now listed, but there is still no acknowledgement or funding
statement; arXiv readers will expect one (or an explicit "no funding" note). Director's call.

[minor] 8. "A Chronos-Bolt trained from scratch is \numFtScratchChronosboltFullMean{} behind its
fine-tuned counterpart and MOMENT-base \numFtScratchMomentbaseFullMean{}" — "+0.273 behind" reads
awkwardly (drop the "+" or say "trails ... by 0.273"); the sentence also silently uses full-data
values (the table caption covers it, but "with full data" would cost two words).

Counts: BUILD clean (8 pages, 0 errors, 0 undefined, 0 overfull, floats in order);
R8 STATUS: 7 FIXED, 4 PARTLY, 0 NOT FIXED; FACTS 87 checked, 4 wrong, 7 unverifiable-in-scope;
REVIEW 3 major, 5 minor.
