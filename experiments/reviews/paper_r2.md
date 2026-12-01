# paper_r2 — workshop review and fact-check of `paper/main.tex` (round 2)

Reviewer pass, 2026-12-01. Scope: build the PDF (recipe of `experiments/reviews/paper-assets_fix3.md`
§3, `latexmk` absent), fact-check every claim in `paper/main.tex` against `paper/generated/numbers.tex`,
the generated tables and `paper/generated/provenance.md`, verify every r1 item, then review as a
demanding workshop reviewer. Nothing was edited outside this file; the build tree is
`/tmp/paperbuild4` (repo untouched). `paper/main.tex`, code and secrets untouched; no commit, no
sub-agents, no GPU jobs. Where the generated sources were ambiguous I checked the run ledger
(`runs/runlog.jsonl`, compact aggregates only) and the implementation reviews
(`experiments/reviews/phase1-signal2_impl.md`, `_r7.md`, `_r8.md`) read-only.

Note on state: the assets were regenerated after the E2b/E2c chain (commit `a989831`) and the paper
text was revised in v4 (`f4b2ef1`), so several numbers differ from r1 (W/T/L 8/3/9 and 6/6/8; Spearman
−0.362/−0.192; ranks; GPU-hours). All values below are from the current files.

BUILD: pages 4 of body (body ends with Section 5, Limitations, at ~80% of page 4; References heading
begins on page 4, references occupy pages 4–6; total PDF 6 pages); errors: none (`^!` count 0; no
undefined references, no undefined citations, no undefined `\num...` macros; bibtex 0 warnings; no
rerun warnings; overfull/underfull boxes 0, so none > 5 pt). Build recipe: fresh `/tmp/paperbuild4`
with `paper/main.tex`, `paper/refs.bib`, `paper/generated/` copied in;
`TEXINPUTS=/tmp/texdeps: pdflatex -interaction=nonstopmode main.tex` → `bibtex main` → `pdflatex` ×2
(`/tmp/texdeps` supplies the tectonic-bundle `booktabs.sty` + hyperref dependency chain; system
hyperref kept; `xcolor.sty` the no-op stub — no `\todo` remains in current `main.tex`).

FACTS: 58 checked (each sentence with a number, a significance claim, a ranking or a universal
quantifier); wrong: 3; not verifiable in the cited sources: 4. Wrong list (quote -> correct
value/source):

1. "the other four models rank between \numRankChronosboltFull{} and \numRankUnishapeFull{}, more
   than one critical difference behind RocketPFN (Nemenyi, $\text{CD}=\numCdValueFull$...)" ->
   WRONG for Chronos-Bolt. `numbers.tex` (\numRankChronosboltFull = 4.40, \numRankRocketpfnFull =
   2.40; exact values are consistent with these roundings within ±0.005 each) gives a rank gap of
   2.00, and `provenance.md` fig_cd gives CD = 2.014 for both panels: 2.00 < 2.014, so Chronos-Bolt is
   *within* one critical difference of RocketPFN. True only for MOMENT-base (gap 2.38), MOMENT-large
   (2.55) and UniShape (3.27). (This became wrong only after the E2c rerun shifted the ranks; in r1
   the gaps were 2.05–2.69.)
2. "Every arm is run with \numNSeeds{} seeds; the tuning sweep below uses one." -> NOT LITERALLY
   SUPPORTED. Run ledger (`runs/runlog.jsonl`, ok records): every arm the paper reports — probe,
   head, LoRA, full, FT-TabPFN, scratch (3 models), probe-random (5), and both baselines — has seeds
   0,1,2 at both budgets for all five models, and `grid` is seed 0 as disclosed; but the unreported
   `tuned` retrain arm (both budgets, 4 models) is also seed-0-only and is not covered by the
   disclosed "tuning sweep" exception. Correct statement: three seeds for every reported arm; one
   seed for the sweep and for the validation-selected retrain.
3. "Every setting is trained on all training data of its budget" -> TRUE only of the settings that
   count in the oracle, not of the sweep as run. Ledger: at `fraction_1.0` the grid contains 480
   inner-80% cells (experiments E1/E2, `extra.inner_val` present) *and* 600 cells trained on 100% of
   the pool (E1c 480, E1b 120 = chronos-bolt-base); `provenance.md` Oracle and the `tab_oracle`
   caption confirm only the 100%-trained cells count at full data. At `per_class_5` the grid has no
   inner split (all 600 cells `no-inner`), so there every setting is indeed trained on the whole
   budget sample. Correct statement: "every setting that counts is trained on all the training data
   of its budget (full-data settings trained on an inner 80% split were retrained on 100% and only
   those enter)".

Not verifiable in the cited sources (label as such or add a source): (a) "both at their published
defaults" (baseline configurations) — nothing in `paper/generated/` records the baseline configs;
(b) "The final epoch is evaluated; no early stopping" — the rest of the recipe is corroborated
(`phase1-signal2_impl.md` §E1: AdamW, wd 0.01, 10% warm-up then cosine, `min(100,max(10,ceil(500/s)))`
epochs; `phase1-signal2_r7.md`:72: head 1e-3, LoRA 5e-4, full 1e-4), but the final-epoch/no-early-
stopping clause has no record outside code; (c) "among the most accurate methods in a recent large
benchmark" (MR-Hydra in the bake-off) and the related-work findings ("Both find that pretrained
weights add little beyond the architecture") — `paper/refs_check.md` verifies bibliography fields
only, not findings or rankings.

Verified true (spot list, cross-checked against `numbers.tex` / tables / `provenance.md`): "No model
is more accurate than RocketPFN at either budget" (10/10 `\numFullDelta*Rocketpfn` < 0); "four of
the five are significantly less accurate with full data" (vs RocketPFN: Holm p = 0.014 / 0.016 /
0.018 / 0.006 vs MantisV2 0.185 — the quoted p-values are the Holm-adjusted ones from
`tab_stats_full`, family 5×2×2); "Every mean difference is negative" (20/20 in `tab_stats_full`);
MantisV2 numbers "closest" (−0.022 [−0.047,−0.003], p=0.185; −0.002 [−0.022,+0.019], p=0.679) and
"its interval against RocketPFN excludes zero although the corrected test does not reject" (true);
best-FM definition "(full, LoRA, and TabPFN on fine-tuned features, across five models)" (now true —
E2b gave all five models head/LoRA; FT-TabPFN exists for all five; `provenance.md` Best-FM) and its
means/CIs (−0.001 [−0.026,+0.026]; −0.008 [−0.024,+0.006]); W/T/L 8/3/9, 6/6/8 with ties ±0.01
(`numWinsFive`… `numLossesFull`, matching the best-FM definition); Spearman −0.362 (p=0.117) and
−0.192 (p=0.418); the rank ordering RocketPFN 2.40, MantisV2 2.88, MR-Hydra 2.92, "the other four
between 4.40 and 5.67", Friedman p<0.001 (all `numRank*`/`numFriedmanPFull`, direction "1 = most
accurate" per provenance) — except the CD sentence, see wrong #1; oracle sweep "3×10⁻⁵, 10⁻⁴,
3×10⁻⁴" and "default and three times longer" (6 settings, `phase1-signal2_impl.md` §E1), "kept, per
dataset, the setting with the best accuracy on the evaluation split" (Oracle definition), "the sweep
uses one seed" (grid = seed 0 in the ledger); "It still trails the best baseline for every model at
both budgets" (10/10 oracle means < 0) and "with full data the interval excludes zero for all five"
(each full-data CI upper bound < 0: −0.011, −0.002, −0.015, −0.013, −0.006 — TRUE); "For the best
model, MantisV2 with full data, the gap is −0.017 [−0.036,−0.002], with 4 wins in 20 datasets"
(matches `tab_oracle`, and MantisV2/full is the best of the 10 oracle means); probe gains
Chronos-Bolt +0.131 [0.093,0.168], MOMENT-large +0.083, MOMENT-base +0.049 (now equal to
`tab_pretrain`, one seed-mean definition after the r1 fix); MantisV2 (+0.006, p=0.619) and UniShape
(+0.010, p=0.342) "not distinguishable from zero" (one-sided Holm p from `tab_stats_pretrain`);
scratch gaps +0.273 / +0.068 / +0.029 [0.013,0.048] "small but significant" (p=0.006); "The two
models that gain least from pretraining, MantisV2 and UniShape, are the two whose random-weight
features are strongest" (probe gains 0.006/0.010 are the two smallest; rand. column 0.842/0.815 are
the top two of the five in `tab_pretrain`); "Averaged over models, a linear probe on a randomly
initialised foundation model trails MR-Hydra by −0.124" (aggregate, 200 paired cells, provenance);
cost 17.1 / 89.2 / 7.9 GPU-hours and 57.3 CPU core-hours "an upper bound" (shared host, provenance);
methods: "stratified 70\% of the official training split ... 30\%" and "the split is fixed per
dataset", budgets "five examples per class, and all of it" drawn from the 70%, "averaged over seeds
and then compared per dataset", "10{,}000 resamples", "two-sided for comparisons with the baselines
and one-sided for the pretraining controls, Holm-corrected within each family" (matches the
`tab_stats_full`/`tab_stats_pretrain` captions and provenance Statistics); dataset rule now includes
"excluding the synthetic ShapeletSim" and matches the committed rule string (fix3 §4); scratch
control "(MantisV2, MOMENT-base, Chronos-Bolt)" (3 models — ledger: `scratch` exists exactly for
those three); random-probe "(all five models)" (ledger: `probe_random` seeds 0–2 for all five);
"For each we train a linear probe ..., a classification head ..., LoRA adapters, and the full
network, and we fit TabPFN ..." (now true: head/LoRA/full/FT-TabPFN exist with 3 seeds for all five
models after E2b — provenance Coverage and ledger agree); "grid trained on 100% of data" as stated
for the counted settings (see wrong #3 for the caveat); Limitations "The from-scratch control exists
for three of the five models"; "Twenty datasets give limited power".

Methods checklist from the task: recipe ✓ (impl/r7 corroborated), 70/30 split ✓, seeds ✓ with the
`tuned` caveat (wrong #2), selection rule ✓, grid trained on 100% of data ✓ for the counted settings
(wrong #3 for the caveat), scratch for 3 models ✓, random probe for 5 ✓, head/LoRA/full with 3 seeds
for all 5 after E2b ✓.

r1 item status (paper_r1.md):

- r1 facts 1–3 (seeds; head/LoRA/FT-TabPFN coverage; "across five models"): FIXED (see wrong #2 for
  the residual `tuned` nuance).
- r1 facts 4–6 (abstract "indistinguishable from zero"; "two strongest fine-tuned models";
  "gain least ... most accurate"): FIXED — restricted to "On frozen features", and the pair is now
  characterised by random-weight probe strength (0.842/0.815, top two), which is what the
  "good feature extractors" claim needs.
- r1 facts 7–8 (probe macro vs Table 3 mismatch): FIXED — one seed-mean definition; text and
  `tab_pretrain` both show +0.083 / +0.010.
- r1 fact 9 / review 8 ("each setting trained on the full training data of its budget"): FIXED in
  substance — r1's premise ("inner-80% cells exist at 5 per class") was wrong (the 5-per-class grid
  has no inner split; the inner-80% cells are full-data E1/E2 cells, excluded from the oracle);
  wording caveat remains (wrong #3).
- r1 fact 10 / review 6 (validation-split selection sentence): FIXED by deletion (an option r1
  offered); note the `tuned` arm is still unreported anywhere in the paper.
- r1 facts 11–13 (ShapeletSim; one-sided tests; figure caption): FIXED.
- r1 review 1–3, 5(partial), 7, 9–13, 15–18, 20: FIXED (see review 2 for the surviving half of
  item 5, review 4 for the residual of item 3).
- r1 review 4: coverage half FIXED; reporting half STILL OPEN (review 3).
- r1 review 14: FIXED ("weakly negatively associated", p-values shown; see review 9 for residue).
- r1 review 19: FIXED ("No selection rule that does not see the evaluation split can exceed it.";
  "Random weights alone do not explain the result, however."; the "i.e. level with" parenthetical is
  gone); residue in review 13.
- r1 review 21 (fix3 §4 record): FIXED (correction of record added by commit `aad84e9`);
  but the correction's ranks are now stale after the E2c rerun (review 14).

REVIEW:

1. [major] "the other four models rank between \numRankChronosboltFull{} and \numRankUnishapeFull{},
   more than one critical difference behind RocketPFN (Nemenyi, $\text{CD}=\numCdValueFull$...)" —
   false for Chronos-Bolt: rank gap 4.40 − 2.40 = 2.00 < CD 2.014 (provenance fig_cd), so Chronos-Bolt
   is within one CD of RocketPFN; the claim is true for the other three only (gaps 2.38/2.55/3.27) —
   fix: "the other four models rank between 4.40 and 5.67; MOMENT-base, MOMENT-large and UniShape are
   more than one critical difference behind RocketPFN (Nemenyi, CD=2.01), while Chronos-Bolt is not
   (gap 2.00)". (Regression introduced by the E2c rerun's rank shift; re-check this sentence after
   every asset regeneration.)
2. [major] "the intervals above, not the point estimates, carry our claims" (Limitations) vs "Claims
   of a difference rest on the corrected test; the intervals show its size" (Setup) — the paper now
   states two contradictory inferential criteria — fix: keep the Setup rule (it is what the abstract
   uses) and rewrite Limitations: "the corrected tests carry our claims and the intervals show their
   size; the point estimates alone do not."
3. [major] "For each we train a linear probe on frozen features, a classification head on a frozen
   backbone, LoRA adapters, and the full network, and we fit TabPFN ..." — the arms now exist for all
   five models, but no result for the head or LoRA arm is ever reported (only their maximum enters
   best-FM); `generated/tab_main.tex` already contains probe/head/LoRA/full/FT-TabPFN rows for all
   five models but is not `\input` — a reviewer will ask where they went: include `tab_main` (e.g. in
   an appendix) or add "(reported in the appendix; only their maximum enters the comparison below)".
4. [minor] "Every arm is run with \numNSeeds{} seeds; the tuning sweep below uses one." — the
   unreported `tuned` retrain arm is also seed-0-only (ledger) and is not the "tuning sweep" — fix:
   "Every arm we report is run with three seeds; the tuning sweep and the validation-selected retrain
   use one" (or describe the retrain).
5. [minor] "Every setting is trained on all training data of its budget" — literally false of the
   sweep as run (480 inner-80% grid cells at full data, excluded from the oracle) — fix: "Every
   setting that counts is trained on all the training data of its budget" and, ideally, one clause
   disclosing that full-data settings trained on an inner 80% split were retrained on 100% before
   scoring (this also explains the `tab_oracle` caption).
6. [minor] "we read MantisV2 as level with MR-Hydra and behind RocketPFN by about two points" —
   "behind" is a directional claim the corrected test does not support (p=0.185), and the paper's own
   criterion is the corrected test — fix: "the corrected test separates MantisV2 from neither
   baseline; its mean gap to RocketPFN is about two points."
7. [minor] "No model is more accurate than RocketPFN at either budget; four of the five are
   significantly less accurate with full data." — the significance claim holds only against
   RocketPFN (vs MR-Hydra only UniShape separates at full data, p=0.006) and the sentence leaves the
   referent implicit — fix: "four of the five are significantly less accurate than RocketPFN with
   full data".
8. [minor] "MantisV2 loses only \numFtScratchMantisFullMean{} \ci{...}: a small but significant
   effect." — "loses only +0.029" states a loss as a positive number and the losing arm is ambiguous
   (the scratch arm trails, the fine-tune gains) — fix: "the scratch-trained MantisV2 trails its
   fine-tuned counterpart by 0.029 [0.013, 0.048]: a small but significant effect."
9. [minor] "The per-dataset difference is weakly negatively associated with the size of the training
   split (Spearman ρ=−0.362, p=0.117, and ρ=−0.192, p=0.418)." — both associations are
   non-significant and the full-data one is near zero; "associated" still reads as a finding — fix:
   "no significant association (Spearman ρ=−0.362, p=0.117, and ρ=−0.192, p=0.418)".
10. [minor] "MultiRocket-Hydra (MR-Hydra)~\cite{dempster2023hydra}" — the cited reference is the
    HYDRA paper; verify it supports the named MultiRocket-Hydra variant actually run (the earlier
    bib entry with the note flagging this was stripped, but the underlying question is unanswered) —
    fix: cite the source of the exact variant, or name the run configuration in the setup.
11. [minor] "both at their published defaults" — no record of the baseline configurations exists in
    `paper/generated/` — fix: state the versions/settings used (or drop "at their published
    defaults").
12. [minor] "Both find that pretrained weights add little beyond the architecture" (Related work) —
    findings attributions are not verified anywhere in the record — fix: check the two papers'
    stated conclusions before submission and quote them precisely.
13. [minor] "it reaches parity and no more" — mildly chatty (residue of r1 item 19) — fix: "it
    reaches parity" or "the interval includes zero at both budgets".
14. [minor] Project record: `experiments/reviews/paper-assets_fix3.md` §4 and its correction of record
    now hold stale ranks (pre-E2c: RocketPFN 2.775/2.475; current assets: 2.58/2.40, cf.
    `numbers.tex`) — add one line noting the E2c rerun superseded those recomputations so the record
    matches the regenerated assets.
