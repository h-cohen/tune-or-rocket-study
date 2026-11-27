# paper_r1 — workshop review and fact-check of `paper/main.tex`

Reviewer pass, 2026-11-27. Scope: build the PDF (recipe of
`experiments/reviews/paper-assets_fix3.md` §3, `latexmk` absent), fact-check every claim in
`paper/main.tex` against `paper/generated/numbers.tex`, the generated tables and
`paper/generated/provenance.md`, then review as a demanding workshop reviewer. Nothing was edited
outside this file; the build tree is `/tmp/paperbuild3` (repo untouched). `paper/main.tex`, code and
secrets untouched.

BUILD: pages 3 full + top ~3/4 of page 4 of body (References heading begins on page 4, at ~75% of
the text area; body ends with Section 5, Limitations); References occupy pages 4–6; PDF total 6
pages. Errors: 0 (`^!` count 0; no undefined citations, no undefined references — the old
`\ref{tab:stats}` is gone, `tab:stats-full` resolves; no undefined `\num...` macros; bibtex 0
warnings; no rerun needed). Overfull/underfull boxes: 0, so none > 5 pt.

Build recipe used (verbatim from the fix3 recipe): `TEXINPUTS=/tmp/texdeps: pdflatex
-interaction=nonstopmode main.tex` → `bibtex main` → `pdflatex` ×2, in a fresh `/tmp/paperbuild3`
with `paper/main.tex`, `paper/refs.bib`, `paper/generated/` copied in; `/tmp/texdeps` supplies the
tectonic-bundle `booktabs.sty` + hyperref dependency chain, system hyperref 7.00n kept, `xcolor.sty`
the no-op stub (affects only the `\todo` colour markers; no `\todo` remains in current `main.tex`).
Note: `/tmp/paperbuild2` still held a stale pre-fix3 build (old `main.tex` with `\todo` markers and
`tab_stats.tex`); it was not reused.

FACTS: 58 checked (each sentence with a number, significance claim, ranking or universal
quantifier); wrong: 13; unverifiable in the cited sources: 4. Detailed ledger below. Wrong list
(quote -> correct value/source):

1. "Every configuration is run with \numNSeeds{} seeds." -> WRONG. `provenance.md` Coverage:
   "Seeds: 0, 1, 2 in `pilot`; seed 0 (plus 1-2 for the random-init probes) in `signal2`", and
   `tab_oracle.tex` caption: "(seed 0)". MOMENT-large/UniShape full arms are single-seed and the
   entire oracle grid is seed 0. Correct statement: 3 seeds for the pilot arms; seed 0 for the
   signal2 arms (MOMENT-large, UniShape) except their random-init probes; grid/oracle seed 0 only.
2. "For each we train a linear probe on frozen features, a classification head on a frozen
   backbone, LoRA adapters, and the full network, and we fit TabPFN on the features of the fully
   fine-tuned network." -> WRONG for the head, LoRA and FT-TabPFN arms. `provenance.md` Coverage:
   `moment-large, unishape: probe, probe-random, full, grid, tuned` only; head/LoRA/FT-TabPFN exist
   for `mantisv2, moment-base, chronos-bolt-base` (3 models). Probe and full exist for all 5.
3. "the best of all fine-tuned configurations (full, LoRA, and TabPFN on fine-tuned features,
   across five models)" -> WRONG for "across five models" on LoRA/FT-TabPFN; provenance's Best-FM
   definition says "{full, LoRA, FT-TabPFN} over all five models ... where they exist" (LoRA and
   FT-TabPFN: 3 models).
4. Abstract "it is large for Chronos-Bolt and MOMENT and statistically indistinguishable from zero
   for MantisV2 and UniShape" (value of pretraining) -> WRONG for MantisV2 under the scratch
   control: `\numFtScratchMantisFullMean{}` = +0.029 [0.013, 0.048], p=0.006
   (`numFtScratchMantisFullP`, `tab_stats_pretrain`) — significantly positive. It is also
   untestable for UniShape (no scratch arm). True only for the random-probe control
   (+0.006, p=0.879; +0.010, p=0.342).
5. Abstract "MantisV2 and UniShape, the two strongest fine-tuned models" -> WRONG at full data.
   UniShape is the *weakest* fine-tuned model: Δ vs RocketPFN −0.070, vs MR-Hydra −0.050
   (`tab_stats_full`), average rank 5.17 of 7 (`numRankUnishapeFull`, `fig_cd`), FT accuracy 0.846
   (`tab_pretrain`). The two strongest at full data are MantisV2 (Δ −0.022, rank 2.85, FT 0.894)
   and Chronos-Bolt (Δ −0.043, FT 0.873). At 5/class UniShape and MantisV2 are the top-2 FM ranks
   only (3.80, 4.22).
6. Body "The two models that gain least from pretraining are the two most accurate after
   fine-tuning." -> WRONG (same as 5: UniShape is least accurate after fine-tuning at full data).
   What *is* true and would repair the sentence: they are the two models with the strongest
   random-weight probes (`tab_pretrain` rand. column: MantisV2 0.842, UniShape 0.805 — top two),
   which is what the next sentence ("already good feature extractors") actually needs.
7. "of MOMENT-large by \numProbeRandMomentlargeFullMean{}" (renders +0.083) -> CONTRADICTS Table 3
   (`tab_pretrain`, in the same PDF): MOMENT-large full-data probe gain = +0.089. Root cause: two
   pairing definitions survive in the generator (`\numProbeGainMomentlargeFull` = +0.089 cell-level
   pairing vs `\numProbeRandMomentlargeFullMean` = +0.083 seed-mean pairing, the fix3 canonical
   one). Text and table must agree.
8. "UniShape (\numProbeRandUnishapeFullMean{}, $p=...$)" (renders +0.010) -> CONTRADICTS Table 3:
   UniShape full-data probe gain = +0.020 (`\numProbeGainUnishapeFull`). Same root cause as 7.
9. "each setting trained on the full training data of its budget" -> NOT SUPPORTED at the five-label
   budget. `tab_oracle.tex` caption restricts this only "At full data ... (E1c, plus E1b for
   chronos-bolt-base), never the inner-80% cells"; `provenance.md` Oracle: "At 5 per class every
   grid cell counts" — i.e. no 100%-trained restriction there, and inner-80% grid cells exist.
10. "Selecting the setting on a validation split carved from the training data instead made results
    worse: with as few as four validation examples, the choice was noise." -> UNSUPPORTED: no number,
    table or provenance record covers a validation-split selection experiment (the undocumented
    `tuned` arm is the only trace; "four validation examples" has no source in `paper/generated/`).
11. "among equal-length datasets without missing values, of length at least 16 and with 2 to 10
    classes, we order names by a hash and accept them in that order if every class has at least
    eight training examples ..." -> INCOMPLETE vs the run rule (fix3 §4, committed rule string):
    "ShapeletSim excluded" is part of the rule; as printed, the rule would admit ShapeletSim. The
    printed rule must match the rule that was run.
12. "two-sided Wilcoxon signed-rank tests" -> WRONG for the pretraining controls: `provenance.md`
    Statistics and `tab_stats_pretrain` caption: "one-sided paired Wilcoxon signed-rank p (greater),
    Holm-adjusted". The p=0.879/0.342/0.047... values quoted in "What pretraining buys" are
    one-sided.
13. Figure caption "Right: average ranks over datasets with full data" -> INCOMPLETE: `fig_cd.pdf`
    has TWO panels ("5 per class: Friedman p = 0.002" and "Full data: Friedman p < 0.001"); the
    caption describes only one.

Unverifiable in the cited sources (label as such or add a source): (a) the training recipe details
("AdamW with weight decay 0.01, 10% linear warm-up and cosine decay; learning rate $10^{-3}$ for the
head ... min(100,max(10,ceil(500/s))) epochs ... no early stopping") — nothing in `provenance.md`
records the recipe; (b) "both at their published defaults" (baseline configurations); (c) "a linear
probe on ANY randomly initialised foundation model trails MR-Hydra" — only the aggregate
−0.124 (600 paired cells) is recorded, no per-model breakdown; (d) related-work attributions
("Both find that pretrained weights add little beyond the architecture") — `paper/refs_check.md`
verifies bibliography fields only, not findings.

Verified true (spot list, all cross-checked against `numbers.tex`/tables/`provenance.md`): "No model
is more accurate than RocketPFN at either budget" (10/10 Δ < 0); "four of the five are significantly
less accurate with full data" (Holm p = 0.013/0.013/0.019/0.013 vs MantisV2 0.308; the p-values are
the Holm-adjusted ones — family of 5×2×2, per the `tab_stats_full` caption); "Every mean difference
is negative" (20/20); MantisV2 numbers "closest ... level with MR-Hydra and slightly behind
RocketPFN" (−0.002 [−0.022,+0.019], p=0.679; −0.022 [−0.047,−0.003]); best-FM definition and
W/T/L 7/3/10, 5/5/10, "ties within ±0.01"; best-FM means/CIs (0.000 [−0.035,+0.039];
−0.014 [−0.031,0.000]); Spearman −0.360/−0.238 values; the entire rank sentence (RocketPFN 2.48,
MantisV2 2.85, MR-Hydra 3.00; other four 4.53–5.17; all four > CD 2.014 from RocketPFN: gaps
2.05–2.69; Friedman p<0.001; CD 2.01 — `fig_cd.pdf` visually confirmed to match `numbers.tex`, rank
direction "1 = most accurate" per provenance); oracle 6 settings (3 lrs × 2 lengths), "trails the
best baseline for every model at both budgets" (10/10 Δ < 0), "with full data the interval excludes
zero for all five" (verified each CI: [−0.036,−0.002], [−0.068,−0.015], [−0.049,−0.011],
[−0.087,−0.013], [−0.049,−0.006] — TRUE); Mantis oracle gap −0.017 [−0.036,−0.002], 4 wins in 20,
and "the best model" (best of all 10 oracle means); Chronos +0.131 [0.093,0.168] and MOMENT-base
+0.049 probe gains; scratch gaps +0.273/+0.068/+0.029; random-probe − MR-Hydra = −0.124 (aggregate);
GPU hours 10.8/89.2/7.9 and 57.3 CPU core-hours; 70/30 stratified split of TRAIN with the official
test split unread; budgets drawn from the 70%; averaging order (seeds first, then datasets);
bootstrap 10,000 resamples; Holm families; scratch control 3 models / random probe 5 models
(correctly stated in Controls and Limitations); "20 datasets give limited power" etc.

REVIEW:

1. [major] "it is large for Chronos-Bolt and MOMENT and statistically indistinguishable from zero for
   MantisV2 and UniShape" (abstract) — the scratch control contradicts "indistinguishable from zero"
   for MantisV2 (FT − scratch = +0.029 [0.013, 0.048], p=0.006) and cannot speak for UniShape (no
   scratch arm) — restrict to the frozen-probe control ("on frozen features, ... indistinguishable
   from zero") and state that MantisV2's fine-tune gain is small but significant.
2. [major] "the two strongest fine-tuned models" / "the two most accurate after fine-tuning" —
   false at full data: UniShape is the least accurate fine-tuned model (Δ −0.070/−0.050, rank 5.17,
   FT accuracy 0.846) — rewrite as "the two models whose random-weight probes are strongest"
   (0.842, 0.805, top two), which also licenses the "good feature extractors without it" claim.
3. [major] "Every configuration is run with \numNSeeds{} seeds." — contradicted by provenance
   (signal2 seed 0) and the tab_oracle caption "(seed 0)" — state the actual per-arm seed policy and
   disclose/justify that the oracle selection is single-seed (selection noise concern).
4. [major] "For each we train ... a classification head ... LoRA adapters ... and we fit TabPFN ..."
   — head/LoRA/FT-TabPFN exist for 3 of 5 models (provenance Coverage) — qualify per arm; and
   because no result for the head or LoRA arm is ever reported (only the best-FM max uses LoRA), a
   reviewer will ask where they went: include `tab_main` or drop the arms from the methods.
5. [major] "four of the five are significantly less accurate" (Wilcoxon-Holm) vs Limitations "the
   intervals above, not the point estimates, carry our claims" — the criteria disagree: MantisV2's
   full-data CI [−0.047,−0.003] excludes zero yet it is called merely "slightly behind", and at
   5/class all five CIs exclude zero while only one test is significant — pick one inferential
   criterion and apply it consistently, or say explicitly which one carries which claim.
6. [major] "Selecting the setting on a validation split carved from the training data instead made
   results worse: with as few as four validation examples, the choice was noise." — no supporting
   number or record anywhere in the generated assets ("four validation examples", "worse",
   "noise") — add the experiment to the assets (it appears to be the undocumented `tuned` arm) and
   report it in a table, or cut/soften the sentence.
7. [major] "of MOMENT-large by \numProbeRandMomentlargeFullMean{}" / "UniShape
   (\numProbeRandUnishapeFullMean{})" — the rendered text (+0.083 / +0.010) contradicts Table 3
   (+0.089 / +0.020) in the same paper, because the generator still has cell-level (`\numProbeGain*`)
   and seed-mean (`\numProbeRand*`) pairings (the exact bug class fixed for FullDelta in fix3, but
   unfixed for the probe family) — regenerate with the single seed-mean definition so macros and
   `tab_pretrain` agree.
8. [major] "each setting trained on the full training data of its budget" — only enforced at full
   data ("E1c, plus E1b for Chronos-Bolt"); provenance says at 5/class "every grid cell counts"
   (inner-80% cells exist) — qualify the sentence per budget and explain or drop the E1b exception.
9. [minor] `tab_oracle` caption: "(E1c, plus E1b for Chronos-Bolt), never the inner-80% cells" —
   internal experiment codes E1/E2/E1b/E1c are undefined anywhere in the paper — replace with
   plain descriptions ("settings trained on 100% of the pool").
10. [minor] "two-sided Wilcoxon signed-rank tests" — the pretraining-control p-values are one-sided
    (greater) — say "two-sided for the baseline comparisons, one-sided (greater) for the pretraining
    controls".
11. [minor] Dataset-selection rule omits "ShapeletSim excluded" — as printed the rule is not the
    rule that was run — add the exclusion (and that it is a single named dataset).
12. [minor] Figure caption "Right: average ranks over datasets with full data" — the right
    subfigure is two panels (5 per class and full data) — describe both panels or show one.
13. [minor] "are significantly worse than RocketPFN (Friedman $p<0.001$, critical difference 2.01)"
    — pairwise significance is Nemenyi, Friedman is the omnibus test — write "(Nemenyi, CD=2.01;
    Friedman p<0.001)".
14. [minor] "Their margin shrinks as training sets grow (Spearman ρ=−0.360 and ρ=−0.238...)" —
    cross-dataset association with N=20; ρ=−0.238 is not significant and "shrinks" reads causal —
    report p-values and weaken ("weak negative association").
15. [minor] "MR-Hydra \numMrhydraCpuCoreHours{} CPU core-hours" — provenance: shared host, so these
    are upper bounds on exclusive cost — disclose the caveat.
16. [minor] "a linear probe on any randomly initialised foundation model trails MR-Hydra" — only
    the −0.124 aggregate is in the assets; the universal "any" is unsupported — add per-model
    numbers or change to "on average".
17. [minor] Bibliography prints editorial notes: ref [2] ends "...Model card citation block points to
    the Chronos paper (arXiv:2403.07815); no standalone ChronosBolt publication." (visible on p. 5)
    and the MultiRocket-Hydra entry carries a similar note — strip reviewer notes from `refs.bib`
    before submission.
18. [minor] "winning \numWinsFive{} and \numWinsFull{} of \numNDatasets{} datasets" — quotes the wins
    but hides 10 losses in both rows — report the full W/T/L (7/3/10, 5/5/10).
19. [minor] Chatty/LLM-ish phrasing: "No honest selection rule can do better than this oracle",
    "the choice was noise", "Random weights are not the whole story, though", "i.e.\ level with
    MR-Hydra and slightly behind RocketPFN", "and still they only draw level" — e.g. "No selection
    rule that does not see the evaluation split can exceed this oracle."; "the selected setting was
    no better than chance."; "Random weights alone do not explain the result.".
20. [minor] Baseline coverage: the framing is "the ROCKET family", but only MR-Hydra and RocketPFN
    are tested — add a justification (strongest members in the 2024 bake-off) or plain
    ROCKET/MultiRocket numbers; a reviewer will ask.
21. [minor] Project record: `experiments/reviews/paper-assets_fix3.md` §4 lists fig_cd average ranks
    that are exact mirrors (8 − rank) of the figure, `numbers.tex` and provenance ("1 = most
    accurate") — figure, text and provenance agree with one another; fix3 §4's recomputation
    inverted the rank direction. Correct or retract fix3 §4 so the record is consistent.
