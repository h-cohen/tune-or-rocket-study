# paper_r8 — arXiv fact-check and reviewer pass (build, claims audit, related work, limitations)

Scope: demanding reviewer + fact-checker pass over `paper/main.tex` for arXiv submission (no page
limit). Repo untouched except this file; build tree `/tmp/opencode/paperbuild_r8` (outside the repo);
nothing committed; no sub-agents, no GPU, no secrets. Evidence base: `paper/generated/*.tex`,
`paper/generated/provenance.md`, `reports/equivalence/`, `reports/baseline_validation/summary.md`,
plus (for the special-attention items) `experiments/reviews/citation_check_r4.md`, the run-log data
`runs/runlog.jsonl` (read-only), and direct fetches of the MOMENT / UniShape / MantisV2 papers.

## BUILD

Recipe `experiments/reviews/paper-assets_fix3.md` §3 (faithful build, nothing installed):
`pdflatex -> bibtex -> pdflatex x2` in `/tmp/opencode/paperbuild_r8` with `TEXINPUTS="./sty:"`
(`sty/` = real `booktabs.sty` + hyperref dep chain `pdftexcmds.sty`, `infwarerr.sty` from the cached
tectonic bundle; system hyperref kept; `xcolor.sty` no-op stub — no `\todo` marker is used in the
current `main.tex`, so the stub affects nothing). Fresh copies of `paper/main.tex`, `paper/refs.bib`,
`paper/generated/`; `latexmk` absent on the host, so the `latexmk -pdf -interaction=nonstopmode
main.tex` recipe could not be run verbatim and the equivalent pdflatex/bibtex sequence was used.

- **Pages:** 8 total (letter). Body pages 1–5 (Limitations and Reproducibility on page 5);
  `References` starts on page 5 and runs to page 6; Appendix A (All arms) page 7, Appendix B
  (Equivalence and power) page 8. No page limit applies (arXiv).
- **LaTeX errors:** 0 (`^!` count 0). **Undefined references/citations/macros:** 0. All
  `\num...` macros resolve (368 registered, 0 `--`); no `??` in the PDF text.
- **Overfull boxes:** 0 (so none > 5 pt). Underfull 0, missing characters 0.
- **Floats order:** Table 1 (`tab:stats-full`, p.2) < Figure 1 (`fig:delta`, p.3) < Table 2
  (`tab:oracle`, p.4) < Table 3 (`tab:pretrain`, p.4) < Table 4 (`tab:main`, p.7) < Table 5
  (`tab:equiv`, p.8). Numbering order = page order; no float inversion.
- The r7 `tab:stats` issue is gone (main.tex now references `tab:stats-full` etc.; all labels match
  the generated tables).

## FACTS

84 claims checked (every sentence with a number, significance claim, ranking or
all/every/none quantifier). **2 wrong**, 1 not verifiable in the evidence base, 81 confirmed.

Wrong (quoting sentence -> correct):

1. Related work: "The first finds pretraining gains of 1.4--5.2 points (2.6 on average, with only
   one model significant after correction), **consistent in direction with our probe results for
   MantisV2 and UniShape but not for MOMENT**" -> **wrong as written.** `citation_check_r4.md`
   records isiacik2026random as "Pretrained variants achieve higher mean accuracy across all seven
   instances" (MOMENT Small/Base/Large included): its direction is positive for MOMENT too, and our
   own MOMENT probe gains are positive and significant (`tab_pretrain`: +0.049 and +0.083,
   p=0.047 / <0.001). Direction is consistent for all overlapping models; what differs for MOMENT
   is *magnitude* (ours 4.9/8.3 pts vs their 1.4–5.2 pt range). Also, isiacik tested MOMENT, Mantis,
   MantisV2, UniTS, NuTime — **not UniShape**. Suggested correction: "The first finds pretraining
   gains of 1.4–5.2 points (2.6 on average, with only one model significant after correction),
   consistent with our near-zero probe gains for MantisV2 but smaller than our gains for MOMENT
   (4.9–8.3 points); it did not test UniShape."
2. Pretraining: "Averaged over models, a linear probe on a randomly initialised foundation model
   **trails MR-Hydra by \numRandomProbeMinusMrhydraMean**" (renders "trails MR-Hydra by -0.124")
   -> **mis-signed.** The macro is the signed difference (random probe) − (MR-Hydra) = −0.124; "trails
   by d" needs d = +0.124. Correct: "is 0.124 below MR-Hydra on average" or "trails MR-Hydra by 0.124
   (\numRandomProbeMinusMrhydraMean{} as a signed difference)". Also "Averaged over models" hides that
   the average is over five models **and both budgets** (200 paired dataset cells, `provenance.md`).

Not verifiable in the evidence base:

- Setup recipe constants ("AdamW with weight decay 0.01, 10\% linear warm-up and cosine decay;
  learning rate $10^{-3}$ for the head, $5\times10^{-4}$ for LoRA and $10^{-4}$ for full training;
  $\min(100,\max(10,\lceil 500/s\rceil))$ epochs ... The final epoch is evaluated; no early
  stopping"): these live only in code (`tor/signal/pilot.py`), not in `paper/generated/`,
  `provenance.md`, `reports/equivalence/` or `reports/baseline_validation/summary.md`. Carried from
  earlier code-level rounds; not re-verifiable from the r8 evidence base. Grid LR/epoch values in the
  Tuning paragraph *were* verified: `runs/runlog.jsonl` grid configs contain exactly lr ∈
  {3e-05, 1e-04, 3e-04} and epoch_multiplier ∈ {1, 3}.

Confirmed (highlights; all 81 checked items agree with their sources):

- **Abstract.** 20 datasets (`\numNDatasets` = 20, provenance Coverage); "scored on held-out training
  data" = accuracy on held-out 30% of TRAIN (numbers.tex header, provenance Measurement) — accurate;
  five models and both budgets (tab_main); "No model is more accurate than RocketPFN at either
  budget" (all 10 `FullDelta*<Budget>Rocketpfn` < 0); "four of the five significantly less accurate
  ... with full data" (Holm p = 0.014/0.016/0.018/0.006 for MOMENT-base/large, Chronos-Bolt, UniShape;
  MantisV2 0.185); oracle "does not change this" (all oracle means < 0 vs best free, both budgets);
  probe gains large for Chronos-Bolt/MOMENT, indistinguishable from zero for MantisV2 (p=0.619) and
  UniShape (p=0.342); MantisV2/UniShape random-weight probes strongest of the five with full data
  (tab_pretrain rand column 0.842/0.815 vs 0.776/0.769/0.725).
- **Setup.** Dataset rule matches the committed rule in fix3 §4 (equal length, no missing, length ≥16,
  2–10 classes, ShapeletSim excluded, sha256 name order, ≥8 per class in the pool, stop at 20);
  70/30 stratified TRAIN split fixed per dataset; "Every arm we report is run with \numNSeeds{} seeds"
  **verified true** on the current run log (all non-grid arms of all models have seeds 0,1,2 on both
  budgets; grid/oracle seed 0 only, as the paper discloses — this closes the seed-0-only concern in
  fix3 §1; 6120 ok pilot+signal2 records = 6040 cells + 76 superseded + 4 grad-ckpt copies);
  MR-Hydra = aeon 1.6.0 defaults re-assembled, only threading/per-seed kernel seeds differ
  (baseline_configs.md, baseline_validation/summary.md); RocketPFN = 10 groups × 1,000 kernels,
  TabPFN v2.5, e = 8 (baseline_configs.md); bootstrap 10,000 resamples, two-sided Wilcoxon for
  baselines, one-sided for controls, Holm within family (provenance Definitions).
- **Results.** All tabled means/CIs/p-values match `tab_stats_full`, `tab_stats_bestfm`,
  `tab_stats_pretrain`, `numbers.tex` exactly; W/T/L 8/3/9, 6/6/8 with ±0.01 tie band; Spearman
  ρ/p pairs; ranks (RocketPFN 2.40 first, MantisV2 2.88, MR-Hydra 2.92, other four 4.40–5.67,
  Friedman p<0.001) and the CD=2.01 grouping (MOMENT-base 4.78, MOMENT-large 4.95, UniShape 5.67 all
  > 2.01 behind RocketPFN; Chronos-Bolt 4.40 just inside) are internally consistent and match
  `numbers.tex`/`provenance.md` fig_cd entries.
- **Tuning/oracle.** Oracle definition (per-dataset best of six settings on the eval split; full-data
  settings retrained on 100%; one seed; max of six biased upwards) matches provenance; trails best
  baseline for every model at both budgets and full-data CIs exclude zero for all five; best model
  MantisV2 full −0.017 [−0.036, −0.002], 4 wins in 20.
- **Pretraining.** All probe/FT-scratch means, CIs, p-values match `tab_pretrain` /
  `tab_stats_pretrain`; "same ordering" holds for the three models with a scratch control
  (Chronos-Bolt > MOMENT-base > MantisV2 on both probe and FT gains); "random convolutions far better
  than a random transformer" is the −0.124 gap, supported.
- **Cost.** 17.1 / 89.2 / 7.9 GPU-hours and ≤57.3 CPU core-hours, shared-host upper bound
  (provenance Per output / Definitions).
- **Related work** (vs `citation_check_r4.md`): "1.4–5.2 points (2.6 on average, with only one model
  significant after correction)" ✓; "up to 23 points; its two forecasters include Chronos-Bolt" ✓;
  "in line with ours for Chronos-Bolt" ✓ (our +0.131); "still lose to the strongest non-pretrained
  baseline in most settings" ✓ (15/17 settings); contribution sentence ✓. See wrong item 1.
- **Limitations** (special attention, verified in the model papers):
  - "MOMENT ... pretrained on data that include UCR training splits" — **verified.** MOMENT
    (Goswami et al., ICML 2024, arXiv 2402.03885): the Time Series Pile includes the
    "UCR/UEA classification archive (Dau et al., 2018) comprises of 159 time series datasets", and
    "We only use the training splits of all datasets for pre-training". Since our evaluation is on a
    held-out part of UCR TRAIN, "which may favour them" is apt.
  - "UniShape ... pretrained on data that include UCR training splits" — **verified.** UniShape
    (Liu et al., AAAI 2026, arXiv 2601.06429), "The Pretraining Source Dataset": sources are (1) the
    UCR archive, (2) the UEA archive, (3) eight additional datasets; "To prevent test data leakage,
    only the training sets of each sub-dataset ... are employed" (1.89M samples).
  - "MantisV2 was pretrained on synthetic data only" — **verified.** MantisV2 (Feofanov et al.,
    arXiv 2602.17868): final pre-training uses 2M CauKer synthetic series ("CauKer-generated data
    are OOD by construction"; their Table 1 marks CauKer "UCR Included? No"); MantisV2 is the
    refined architecture trained under that same protocol (Mantis+ = original architecture). The
    paper's contrast with the V1 corpus ("partially overlapped with UCR and UEA training sets")
    confirms the claim's framing.
  - Equivalence: six comparisons at δ=0.02, bootstrap TOST equivalent in 0, signed-rank in 2, MDE
    0.024–0.069 ✓ (`reports/equivalence/equivalence.md`, `tab_equiv`); scratch control for three of
    five models ✓; "MR-Hydra ... matches aeon ... exactly on six datasets and three seeds" ✓ (18/18
    cells, identical predicted labels, `baseline_validation/summary.md`); "no official RocketPFN code
    exists to compare against" ✓ per `baseline_validation/summary.md` (arXiv 2606.21786 carries no
    code link) — verified there 2026-11; time-sensitive for the arXiv posting; scope quantifiers ✓.
- **Reproducibility** (special attention): "generated ... by scripts/paper/make\_assets.py" ✓
  (provenance; tab\_equiv via the imported `scripts/paper/equivalence.py`, so "by make\_assets" is
  accurate); "the code, the dataset-selection rule and the fixed splits, the run records and the
  generated assets are in the repository" ✓ (`splits/pilot/datasets.json`, `runs/runlog.jsonl` with
  recorded commit, `paper/generated/` all committed); URL
  `https://github.com/h-cohen/tune-or-rocket` matches `git remote origin` exactly.

## REVIEW

[major] R1. Overstated scope, Tuning paragraph: "No selection rule that does not see the evaluation
split can exceed it." (and the abstract's "an upper bound on what tuning can achieve"). The oracle is
the per-dataset maximum over the six swept settings at seed 0; only a rule restricted to those
settings (and that seed) is provably below it. A rule choosing other hyperparameters, or scored over
seeds, can exceed it. Qualify: "No rule for choosing among these six settings can exceed it."

[major] R2. Missing information a reader needs: the paper never says how the "linear probe on frozen
features" differs from "a classification head on a frozen backbone" — both are trained with the same
recipe on frozen features. Without one sentence (what features the probe pools; what the head
attaches to / how it differs), the probe-vs-head rows of Table 4 and the entire probe-gain analysis
are uninterpretable.

[major] R3. Related-work clause (also FACTS wrong 1): "consistent in direction ... but not for
MOMENT" is inaccurate and confusing — direction agrees for MOMENT; magnitude is what differs; and
isiacik et al. did not test UniShape. Rewrite as suggested above.

[minor] R4. "trails MR-Hydra by -0.124" (FACTS wrong 2): fix the sign frame and the averaging
description ("averaged over models and budgets", or name the 200 paired cells).

[minor] R5. Recipe constants (LRs, warm-up/decay, epoch schedule, "final epoch ... no early
stopping") exist only in code. For an arXiv reader add a pointer to the exact config in the
repository (or restate the formula's source); same for the Reproducibility section, which could name
the environment (requirements.lock), the GPU model (RTX 2080 Ti per run records) and the run-log
commit it was built from.

[minor] R6. The 20 dataset names appear nowhere in the paper (only "20 univariate UCR datasets");
the repository has the list, but one appendix sentence listing them (or naming the exact file) would
save readers.

[minor] R7. Oracle reference asymmetry: the oracle table compares against the *seed-0* best
training-free arm while every other comparison uses 3-seed means. The caption says so; the Results
text ("It still trails the best baseline") does not. Add "(both sides at seed 0)".

[minor] R8. Wording/LLM-flavour: "the corrected tests carry our claims and the intervals show their
size" (Limitations) is opaque — e.g. "all claims rest on the Holm-corrected tests; the intervals
report effect sizes". "Two label budgets are drawn from the 70\%: five examples per class, and all of
it" — "all of the 70\%" is clearer than "all of it".

[minor] R9. Author block lists a single author and there is no acknowledgement; readers (and arXiv
commentary) will expect an acknowledgement of the advisor and funding if applicable. Director's call.

Counts: BUILD clean (8 pages, 0 errors, 0 undefined, 0 overfull >5pt, floats in order);
FACTS 84 checked, 2 wrong, 1 unverifiable-in-scope; REVIEW 3 major, 6 minor.
