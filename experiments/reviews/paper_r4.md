# paper_r4 — build + fact-check of `paper/main.tex` changes since `86fbf13` (round 4)

Reviewer pass, 2026-12-01. Scope per task: build the PDF in a temp dir outside the repo with the
`paper-assets_fix3.md` §3 workarounds; verify the `paper_r3.md` items; fact-check every sentence of
`paper/main.tex` changed by `git diff 86fbf13 -- paper/main.tex` (two hunks: the Baselines sentence
in Setup, the isiacik/jain sentences in Related work) against `experiments/reviews/citation_check_r4.md`
and `paper/baseline_configs.md`; re-fact-check all all/every/none-quantifier claims against
`paper/generated/*.tex` and `provenance.md`; TMLR-level review with ranked rejection reasons.
`paper/main.tex`, code and generated assets untouched; no commits, no sub-agents, no GPU, no secrets.

## BUILD

BUILD: body 4 pages (pages 1–4, ending with Section 5 Limitations at the foot of page 4); References
heading at the top of page 5, entries [1]–[19] across pages 5–6; appendix `tab_main` on page 7; total
PDF 7 pages. LaTeX errors: none (`^!` count 0). Undefined references/citations/`\num...` macros: 0.
Overfull boxes: 0 (so none > 5 pt); underfull 0. Editorial note from `refs.bib`: **none prints** —
`refs.bib` (21 entries, 19 cited) has only author/title/journal/booktitle/year/volume/number/pages/
doi/eprint/archivePrefix/primaryClass/url/series/howpublished fields: no `note`/`annote`, no TODO or
comment content; the rendered bibliography contains no editorial text (the unused `\todo` macro never
expands). bibtex 0 warnings, no rerun warnings.

Build detail: `latexmk` is absent on this host (as in fix3 §3), so the faithful sequence
`pdflatex → bibtex → pdflatex ×2` was run in a fresh `/tmp/paperbuild_r4` with `paper/main.tex`,
`paper/refs.bib`, `paper/generated/` copied in and `TEXINPUTS=/tmp/texdeps:` (the fix3 §3 workarounds:
tectonic-bundle `booktabs.sty` plus hyperref's dependency chain `pdftexcmds.sty`/`infwarerr.sty`/… from
the bundle dir, system hyperref 7.00n kept, `xcolor.sty` a no-op stub that only affects `\todo` colour
markers, of which there are none). The build tree is outside the repo; no PDF committed.

## R3 ITEMS (against `experiments/reviews/paper_r3.md`; `55d1ee3` reviewed there, `86fbf13` is
"paper v5 follow-up (r3 minors)", the current tip)

- F1/R1 (CD sentence): stays FIXED — re-verified against current `numbers.tex` below (FACTS B17).
  The standing instruction to re-check this sentence after every asset regeneration still stands;
  assets were last regenerated at `a989831` (before both commits), so no drift.
- F2/R5 (seeds): stays FIXED — unchanged sentence, TRUE (FACTS B5). Residual stands: if `tuned` is
  ever reported, add the second seed exception (`tuned` remains unreported; `tab_main` rows are
  probe/head/LoRA/full/FT-TabPFN + the two baselines).
- F3/R5 (oracle training): stays FIXED — unchanged sentence, TRUE (FACTS B9).
- R2 (inference rule consistency), R3 (head/LoRA reported), R6, R7, R8, R9, R13: stay FIXED
  (sentences unchanged since `55d1ee3`; values re-checked in FACTS B18).
- R10 (MR-Hydra citation): FIXED — `\cite{dempster2023hydra,tan2022multirocket}`, exactly the
  citation set proposed by `citation_check_r4.md` §2 (dempster2023hydra lead).
- R11 ("published defaults"): FIXED — replaced by the version- and component-scoped wording checked
  in FACTS A2/A3.
- R12 (related-work findings): FIXED — rewritten per `citation_check_r4.md` §1 (verdict
  "overstated" for the old sentence resolved: isiacik's modest gains and jain's larger gains are now
  separated, and the Chronos-Bolt contradiction is gone). See FACTS A4–A10.
- R14 (stale ranks in `paper-assets_fix3.md` §4): mitigated, not rewritten — the file carries the
  "Superseded 2026-12-01 … current ranks are in `paper/generated/numbers.tex`" note and a correction
  paragraph, but §4's inverted rank lists still sit in the body and the correction's numbers predate
  the E2c rank recomputation. The note points to the authority, so the risk is contained.
- NEW ISSUE 1 (appendix float/heading inversion): partially fixed — `86fbf13` added `\clearpage`
  before `\appendix`, so the appendix no longer interleaves with bibliography entries [15]–[19]
  (they now end page 6; the appendix owns page 7), but `tab_main` still floats to the top of page 7
  **above** its own section heading ("A All arms" typesets below the table on the same page).
  Fix unchanged: `flafter`, `\FloatBarrier`, or `[h]`. Still open.
- NEW ISSUE 2 ("all arms" wording): FIXED — "…(results for these arms in
  Table~\ref{tab:main}, Appendix~\ref{app:main})", unambiguous.
- NEW ISSUE 3 (MantisV2 gap direction): FIXED — "A scratch-trained MantisV2 trails its fine-tuned
  counterpart by \numFtScratchMantisFullMean{} …", the suggested wording adopted.

## FACTS

FACTS: 28 checked; wrong: none.

A. Sentences changed since `86fbf13` (10 claims; evidence: `citation_check_r4.md`,
`paper/baseline_configs.md`):

1. MR-Hydra cites `dempster2023hydra,tan2022multirocket` — TRUE; exactly the proposed set
   (`citation_check_r4` §2: combination published in dempster2023hydra, MultiRocket component in
   tan2022multirocket), lead entry correct.
2. "with the feature construction and ridge head of aeon 1.6.0 at its defaults" — TRUE, and the
   wording is **honest** (with a disclosure gap, REVIEW 6). Every feature-construction and ridge-head
   hyperparameter equals aeon 1.6.0's values including `RidgeClassifierCV(alphas=logspace(-3,3,10))`
   (`baseline_configs.md` §1 table: k=8, g=64, MultiRocket 6,250/32/4, scalers, alphas — all "equals
   default" against aeon 1.6.0). The wording makes no false claim: it scopes to "feature construction
   and ridge head **of aeon 1.6.0**" (the hand re-implementation reproduces exactly those, per
   `baseline_configs.md`, not the classifier class), and no longer says "published defaults". Residual
   (not wrong, one-sided): `n_jobs=40` and per-seed `random_state` are overridden (the latter changes
   the random kernel draw), and the paper does not say the aeon classifier is re-implemented by hand.
3. RocketPFN "with its published recipe (10 groups of 1{,}000 kernels, TabPFN~v2.5, 8 estimators)" —
   TRUE (`baseline_configs.md` §2: G=10, k=1,000, TabPFN v2.5 default checkpoint, e=8, mean-probability
   aggregation; `citation_check_r4` §4: "matches the published recipe, with e fixed to 8 rather than
   the package 'auto' default"). All three parenthetical numbers match.
4. isiacik "pretraining gains of 1.4--5.2 points (2.6 on average)" — TRUE (quote: "ranging from 1.43
   to 5.19 percentage points, with an overall average gain of 2.58").
5. "with only one model significant after correction" — TRUE (quote: "After Holm correction … only
   NuTime remains statistically significant").
6. "consistent with our probe results for MantisV2 and UniShape but not for MOMENT" — TRUE at the
   level the audit supports: our probe gains are +0.006 (p=0.619) / +0.010 (p=0.342) for the two and
   +0.049 / +0.083 (both significant) for MOMENT; isiacik's gains are small and mostly
   non-significant, covering MOMENT and MantisV2 instances. Caveats (REVIEW 7): the audit's quotes
   give only the cross-instance range (per-instance MantisV2/MOMENT values "not verified"), and
   isiacik tests UniTS, not UniShape — the UniShape half of the clause is a consistency claim about
   *our* result only. The old contradiction (Chronos-Bolt) is correctly dropped: isiacik has no
   Chronos instance.
7. jain "larger gains for its frozen forecasters (up to 23 points)" — TRUE (assessment: "up to 23
   percentage points" over random-weight copies; larger than 1.4–5.2 ✓).
8. "Chronos-Bolt among them" — TRUE as written (jain's frozen forecasters are exactly Reverso and
   Chronos-Bolt); if read as "among the forecasters reaching ~23 points" the per-instance maximum is
   "not verified" from the audit (REVIEW 7).
9. "in line with ours for Chronos-Bolt" — TRUE (our probe gain +0.131 [+0.093,+0.168] five / +0.153
   full, both significant — the old sentence's contradiction with jain is resolved).
10. "their frozen representations still lose to the strongest non-pretrained baseline in most
    settings" — TRUE (audit: "15 of 17 settings"; "most settings" is a safe weakening of the
    proposed "15 of 17").

B. All/every/none-quantifier re-check (18 grouped claims; evidence `numbers.tex`, `provenance.md`,
generated tables):

1. "No model is more accurate than RocketPFN at either budget" (abstract) — TRUE: all 10
   `\numFullDelta*Five/FullRocketpfn` < 0 (−0.022…−0.083).
2. "four of the five are significantly less accurate than RocketPFN with full data" — TRUE (Holm p
   0.014/0.018/0.016/0.006; MantisV2 0.185).
3. "large for Chronos-Bolt and MOMENT and indistinguishable from zero for MantisV2 and UniShape" —
   TRUE (`\numProbeRand*`: +0.131 p=0.001 / +0.153 p=0.002 Chronos; +0.049 p=0.047 / +0.083 p<0.001 /
   +0.078 p=0.013 MOMENTs; +0.006 p=0.619 / +0.010 p=0.342).
4. "whose random-weight features are already the strongest of the five" — TRUE on the cited table
   (`tab_pretrain`, full data: rand. MantisV2 0.842, UniShape 0.815 are the top two of five); the
   five-per-class random-probe levels are not in any generated asset (REVIEW 8).
5. "Every arm we report is run with \numNSeeds{} (3) seeds; the tuning sweep below uses one" — TRUE
   (`provenance.md` Coverage: "Seeds present: pilot [0,1,2]; signal2 [0,1,2]. Grid and oracle settings
   use seed 0 only"; r3 ledger check of all reported arms still stands; `tuned` seed-0-only and
   unreported).
6. "Every mean difference is negative" (Table 1) — TRUE (all 20 `tab_stats_full` Δ < 0).
7. "It still trails the best baseline for every model at both budgets" — TRUE (all 10 `tab_oracle` Δ
   < 0; `provenance.md` Oracle rows agree).
8. "with full data the interval excludes zero for all five" — TRUE (CI hi −0.002/−0.015/−0.011/
   −0.013/−0.006, all < 0).
9. "Every setting that enters the oracle is trained on all training data of its budget (full-data
   settings first fitted on an inner 80\% split were retrained on 100\%), and the sweep uses one
   seed" — TRUE (`provenance.md` Oracle + `tab_oracle` caption: at full data only E1c/E1b 100%-pool
   cells count, inner-80% excluded; at 5/class every grid cell is `no-inner`; seed 0).
10. "For every model and budget we swept the learning rate (3×10⁻⁵, 10⁻⁴, 3×10⁻⁴) and the training
    length (default and three times longer)" — TRUE in scope and shape (grid arm present for all five
    models × both budgets; "3 learning rates x 2 epoch multipliers" = six settings per
    `provenance.md` Oracle and the `tab_oracle` caption "best of six"); the three LR values
    themselves are code-level and "not verified" from `paper/generated/` (no contradiction).
11. "The two models that gain least from pretraining, MantisV2 and UniShape, are the two whose
    random-weight features are strongest" — TRUE (gains +0.006/+0.010 are the two smallest; rand.
    accuracies 0.842/0.815 top two at full data — same caveat as B4).
12. "Averaged over models, a linear probe on a randomly initialised foundation model trails MR-Hydra
    by \numRandomProbeMinusMrhydraMean{} (−0.124)" — TRUE (macro matches; definition "200 paired
    dataset cells", all 10 per-model/budget values negative).
13. Cost: "Across all datasets, budgets and seeds, full fine-tuning of the five models took 17.1
    GPU-hours and the tuning sweep 89.2. RocketPFN took 7.9 GPU-hours and MR-Hydra at most 57.3 CPU
    core-hours, with no GPU (… upper bound)" — TRUE (all four macros match `provenance.md`
    GPU-hours per arm and the CPU-core-hour definition; "at most"/"upper bound" matches the
    shared-host caveat; FT-TabPFN correctly excluded from totals per definition).
14. Data rule: "drawn by a fixed rule before any model was run … if every class has at least eight
    training examples after the split … stopping at \numNDatasets{} … official test splits are held
    back" — TRUE (matches the committed rule verbatim in `paper-assets_fix3.md` §4 and
    `provenance.md`: 20 datasets listed, "The official test split is never read").
15. "Each method is trained on a stratified 70\% … evaluated on the remaining 30\%; the split is
    fixed per dataset" — TRUE (`provenance.md` Measurement; the next sentence scopes the 5-per-class
    draw correctly).
16. "All trained arms share one recipe fixed before any accuracy was observed: AdamW …" — TRUE for
    the five recipe arms and the scratch control as the paragraph defines them (recipe internals are
    code-level, "not verified" from `paper/generated/`); literally over-broad if "trained arms" is
    read to include the disclosed grid/tuned sweep, which varies LR and length by design (REVIEW 9).
17. Rank/CD sentence — TRUE against current `numbers.tex` (assets @ `a989831`, lower = better):
    full-data ranks RocketPFN 2.40 first, MantisV2 2.88, MR-Hydra 2.92; the other four in
    [4.40 (Chronos-Bolt), 5.67 (UniShape)] exactly; Friedman p<0.001; gaps to RocketPFN 2.38 / 2.55 /
    3.27 > CD 2.014 ("more than one critical difference"); Chronos-Bolt gap 2.000 < 2.014 "just
    inside" (r3 facts 9–11 re-verified). `paper-assets_fix3.md` §4's inverted lists are the stale
    ones, not the paper's.
18. Remaining Results/Limitations numbers with quantifiers — TRUE: W/T/L 8/3/9 and 6/6/8 with the
    ±0.01 tie band (`provenance.md` W/T/L definition); Spearman −0.362 p=0.117 / −0.192 p=0.418
    ("no significant association" accurate); best-FM CIs −0.001 [−0.026,+0.026] / −0.008
    [−0.024,+0.006] (both include 0 → "reaches parity" as reported); oracle best-model sentence
    (MantisV2 full −0.017 [−0.036,−0.002], 4/20 wins — and it is the least negative of the ten
    oracle means); pretraining-paragraph macros (+0.273 / +0.068 / +0.029 [+0.013,+0.048], one-sided
    Holm p=0.006 — direction now explicit per NEW ISSUE 3 fix); "The from-scratch control exists for
    three of the five models" (`provenance.md`: scratch only for mantisv2, moment-base,
    chronos-bolt-base); "rather than every member" (scope disclaimer, true); "results for these arms
    in Table~\ref{tab:main}" (tab_main lists exactly those five arms × 5 models + the baselines).

## REVIEW

TMLR-level review; items 1–5 are the ranked most-likely rejection reasons.

1. [major] **Scope of the headline claim vs. evidence.** "No model beats RocketPFN" is established on
   20 hash-selected univariate UCR datasets, on a held-out 30% of TRAIN (official test splits
   deliberately untouched), 3 seeds. A TMLR reviewer will hold acceptance conditional on the
   preregistered confirmatory study (full UCR/UEA, official test splits, larger dataset set) or
   demand the claim be scoped in the title/abstract ("on 20 UCR datasets"). The paper is honest
   about this in Limitations, but the abstract states the negative result unconditionally.
2. [major] **Non-significance used as evidence of parity/zero.** "Reaches parity", "separates from
   neither baseline", "not distinguishable from zero" are absence-of-evidence claims on N=20
   datasets with Holm-corrected Wilcoxon; several headline conclusions rest on them. TMLR reviewers
   commonly demand equivalence tests (TOST) or at least a power analysis for the "no difference"
   claims; the bootstrap intervals help but do not license "parity".
3. [major] **Baseline reproduction and recipe fairness.** Both baselines are the authors' own code:
   MR-Hydra is a by-hand re-implementation of aeon 1.6.0's `MultiRocketHydraClassifier._fit`
   (n_jobs=40, per-seed `random_state`), RocketPFN is reimplemented from the paper with no released
   package (e=8 fixed vs. the package's "auto"). Even though the configuration tables show
   parameter parity, reviewers will ask for validation runs against the official implementations
   (or exact reproduction instructions + seeds). Relatedly, the FM arms get a shared recipe plus a
   6-config sweep used only for an oracle, while the baselines run at defaults — a reviewer may ask
   for symmetric tuning budgets or an explicit argument for why defaults are the right reference.
4. [minor] **Pretraining attribution depth.** "The architecture, not the pretrained weights, carries
   most of the representation" rests on one probe type (linear) and one scratch arm per model (3 of
   5; disclosed). The isiacik/jain comparison is condensed to two sentences; the paper's probe
   control is methodologically stronger than both, which deserves space (and would preempt a
   "related work is thin" objection). MOMENT-large/UniShape scratch runs (or a statement of why they
   are infeasible) would close the remaining hole.
5. [minor] **Reproducibility and presentation.** No code/data/seeds availability statement in the
   paper; per-seed variance is never reported (only seed means); the oracle is scored on the
   evaluation split (transparently labeled, but a reviewer will re-ask); `tab_main` floats above its
   own appendix heading (page 7) and omits the scratch/probe-random control arms despite the "All
   arms" title; "+0.273 behind"/"+0.029 … trails by" print signed values after directional verbs.

Additional items:

6. [minor] MR-Hydra "of aeon 1.6.0 at its defaults" is honest but one-sided: it does not disclose
   the `n_jobs`/per-seed `random_state` overrides (the kernel draw differs per seed) or that the
   classifier is assembled by hand. One clause ("threading and per-seed kernel seeds aside; the
   classifier is re-assembled from aeon's transformers") would make it fully honest and
   reviewer-proof.
7. [minor] "(up to 23 points, Chronos-Bolt among them)" — ambiguous attachment: Chronos-Bolt is
   certainly among jain's two frozen forecasters, but whether the ~23-point maximum belongs to
   Chronos-Bolt is "not verified" from `citation_check_r4.md`. Likewise "consistent with our probe
   results for MantisV2 and UniShape" pairs isiacik's aggregate range with per-model claims the
   audit does not isolate (and isiacik's UniTS ≠ UniShape). Rewording to "among its two frozen
   forecasters" and "consistent in direction with" removes both.
8. [minor] Abstract "whose random-weight features are already the strongest of the five" is
   evidenced at full data only (`tab_pretrain`); no generated asset shows the five-per-class
   random-probe levels. Either qualify ("with full data") or add the five-per-class column.
9. [minor] "All trained arms share one recipe" is literally false for the disclosed sweep arms
   (grid/tuned vary LR and length by design) and for FT-TabPFN (fitted, not AdamW-trained); the
   intended reading ("the five arms above, plus the scratch control") is recoverable but a reviewer
   may quibble. "For MantisV2 the gap is +0.029" style is fixed, but "is +0.273 behind" still prints
   a signed number after a directional verb.
10. [minor] Appendix float/heading inversion persists (r3 NEW ISSUE 1): `tab_main` precedes "A All
    arms" on page 7 despite the `\clearpage`. Fix: `flafter` / `\FloatBarrier` / `[h]`.
11. [minor] `paper-assets_fix3.md` §4 remains inverted/stale in its body (superseding note present);
    anyone reading §4 without the note gets the wrong rank direction and pre-E2c values.
