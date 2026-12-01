# paper_r3 — workshop fact-check of `paper/main.tex` (round 3)

Reviewer pass, 2026-12-01. Scope: build the PDF with the `paper_r2.md` BUILD recipe in a fresh
`/tmp/paperbuild_r3` (repo untouched), verify each `paper_r2.md` item (facts 1–3, review 1–14)
against the current `paper/main.tex`, and fact-check the sentences changed in the last commit
(`55d1ee3` "paper: v5 prose fixes from paper_r2") against `paper/generated/*.tex`,
`paper/generated/provenance.md` and — for the seed/coverage claims — compact aggregates of
`runs/runlog.jsonl` (102 (arm, model, budget) seed-sets, all `ok` records). `paper/main.tex`, code
and generated assets untouched; no commit, no sub-agents, no GPU jobs, no secrets.

BUILD: pages 4 of body (body ends with Section 5, Limitations, near the foot of page 4; References
heading begins on page 4; references occupy pages 4–5, entries [17]–[19] on page 6; appendix
`tab_main` on page 6; total PDF 6 pages). Errors: none — `^!` count 0, no undefined references,
citations or `\num...` macros on the final pass (all 310 macros used in `main.tex` are defined in
`generated/numbers.tex`), bibtex 0 warnings, no rerun warnings, overfull/underfull boxes 0 (so none
> 5 pt). Build recipe (r2, unchanged): fresh `/tmp/paperbuild_r3` with `paper/main.tex`,
`paper/refs.bib`, `paper/generated/` copied in; `TEXINPUTS=/tmp/texdeps: pdflatex
-interaction=nonstopmode main.tex` → `bibtex main` → `pdflatex` ×2.

R2 ITEMS: fixed F1 F2 F3 R1 R2 R3 R4 R5 R6 R7 R8 R9 R13; open R10 R11 R12 R14.

Item detail:

- F1 / R1 (CD sentence): FIXED. New text: "MOMENT-base, MOMENT-large and UniShape are more than one
  critical difference behind RocketPFN (Nemenyi, CD=…); Chronos-Bolt (4.40) is just inside it."
  Verified below (FACTS 11–12). The r2 instruction to re-check this sentence after every asset
  regeneration still stands.
- F2 / R4 (seeds): FIXED, with a residual. "Every arm we report is run with 3 seeds; the tuning
  sweep below uses one" is now literally true: ledger aggregates show every reported arm — probe,
  probe-random, head, LoRA, full, FT-TabPFN (5 models × 2 budgets each), scratch (3 models × 2),
  MR-Hydra, RocketPFN — has exactly seeds {0,1,2} (the only seed-0-only cells are `grid` 5×2 and
  `tuned` 4×2, and `grid` is the disclosed sweep). The `tuned` retrain arm remains unreported
  anywhere in the paper (the oracle counts `grid` cells only per `provenance.md` Oracle), so the
  restricted claim holds; the revision also chose r2's alternative "describe the retrain" (oracle
  paragraph). Residual: if `tuned` is ever reported, add the second seed exception.
- F3 / R5 ("every setting trained on all training data of its budget"): FIXED. Ledger (grid, ok):
  at `per_class_5` all 600 cells are `no-inner` (E1 240 + E1b 360); at `fraction_1.0` the oracle
  counts only the 600 cells trained on 100% of the pool (E1c 480 retrains + E1b 120
  chronos-bolt-base), and the 480 inner-80% cells (E1 240 + E2 240) are excluded — matching
  "Every setting that enters the oracle is trained on all training data of its budget (full-data
  settings first fitted on an inner 80% split were retrained on 100%)" and the `tab_oracle`
  caption. (E1b was trained on 100% directly, never inner-fitted; the parenthetical is restrictive
  and does not misstate it.)
- R2 (contradictory inferential criteria): FIXED — Limitations now reads "the corrected tests carry
  our claims and the intervals show their size", consistent with Setup.
- R3 (head/LoRA never reported): FIXED — `tab_main` is `\input` in Appendix A ("All arms") and the
  Setup sentence points to it "(all arms in Table 4, Appendix A)". See NEW ISSUES 2 for the residual
  wording ambiguity.
- R6 (MantisV2 "level with/behind"): FIXED — "the corrected test separates MantisV2 from neither
  baseline; its mean gap to RocketPFN is about two points" (p=0.185 / 0.679; −0.022 ✓).
- R7 (implicit referent of "significantly less accurate"): FIXED — "than RocketPFN with full data".
- R8 ("loses only +0.029"): FIXED in substance — "For MantisV2 the gap is +0.029 [+0.013,+0.048]:
  small but significant" (numbers match; the positive-number phrasing is gone; direction now comes
  from the two preceding scratch sentences). See NEW ISSUES 3.
- R9 ("weakly negatively associated"): FIXED — "shows no significant association" (p=0.117/0.418).
- R13 ("it reaches parity and no more"): FIXED — "and reaches parity:".
- R10 (MR-Hydra citation), R11 ("published defaults"), R12 (related-work findings), R14 (stale
  ranks in `paper-assets_fix3.md` §4 after E2c): OPEN — not addressed by this revision (per task).

FACTS: 14 checked (claim-level checks over the 11 sentences changed in `55d1ee3` — each with a
number, a significance claim, a ranking or a universal quantifier); wrong: none. Detail:

1. "four of the five are significantly less accurate than RocketPFN with full data" — TRUE;
   `tab_stats_full` full-data vs RocketPFN Holm p = 0.014 (MOMENT-base) / 0.018 (Chronos-Bolt) /
   0.016 (MOMENT-large) / 0.006 (UniShape) < 0.05; MantisV2 p=0.185; all means negative.
2. "Every arm we report is run with \numNSeeds{} seeds; the tuning sweep below uses one." — TRUE;
   ledger (all `ok` records, 102 (arm, model, budget) cells): every reported arm has exactly seeds
   {0,1,2} at both budgets; `grid` (the sweep) and the unreported `tuned` arm are seed-0-only
   (`provenance.md` Coverage: "Grid and oracle settings use seed 0 only"; `tab_oracle` caption
   "(seed 0)").
3. "(all arms in Table 4, Appendix A)" — TRUE as a pointer: `tab_main` contains probe, head, LoRA,
   full, FT-TabPFN for all five models plus MR-Hydra and RocketPFN (wording caveat: NEW ISSUES 2).
4. "Its interval against RocketPFN excludes zero" — TRUE (−0.022 [−0.047,−0.003]).
5. "the corrected test separates MantisV2 from neither baseline" — TRUE (p=0.185 vs RocketPFN,
   p=0.679 vs MR-Hydra, both Holm).
6. "its mean gap to RocketPFN is about two points" — TRUE (−0.022).
7. "The selection favours the foundation models and reaches parity: −0.001 [−0.026,+0.026] …
   −0.008 [−0.024,+0.006]" — TRUE (`numBestFmStat*`; both intervals include zero).
8. "no significant association with the size of the training split (Spearman ρ=−0.362, p=0.117, and
   ρ=−0.192, p=0.418)" — TRUE (values match `numbers.tex`; both p > 0.05, so "no significant
   association" is accurate).
9. "the other four models rank between 4.40 and 5.67 (Friedman p<0.001)" — TRUE (Chronos-Bolt 4.40,
   MOMENT-base 4.78, MOMENT-large 4.95, UniShape 5.67; `numFriedmanPFull`=<0.001;
   `provenance.md` fig_cd fraction_1.0/full p<0.001).
10. "MOMENT-base, MOMENT-large and UniShape are more than one critical difference behind RocketPFN
    (Nemenyi, CD=2.01)" — TRUE (gaps to RocketPFN 2.40: 2.38 / 2.55 / 3.27, each > CD 2.014).
11. "Chronos-Bolt (4.40) is just inside it" — TRUE. Unrounded check: `provenance.md` fig_cd gives
    CD = 2.014 (both panels); the average ranks are multiples of 0.025 (per-dataset ranks with
    tie-averaging over N=20), so the printed 4.40/2.40 are exactly 4.400/2.400, gap = 2.000 <
    2.014; even on the conservative ±0.005 rounding bounds the gap is ≤ 2.010 < 2.014. The gap is
    below the CD, as the sentence states.
12. Oracle sentence "Every setting that enters the oracle is trained on all training data of its
    budget (full-data settings first fitted on an inner 80% split were retrained on 100%), and the
    sweep uses one seed" — TRUE (see F3/R5 detail above: ledger grid cells + `provenance.md`
    Oracle + `tab_oracle` caption agree).
13. "For MantisV2 the gap is +0.029 [+0.013,+0.048]: small but significant" — TRUE
    (`numFtScratchMantisFull*`; one-sided Holm p=0.006).
14. Limitations "the corrected tests carry our claims and the intervals show their size" — TRUE as
    a consistency claim (matches Setup's rule; no longer contradicts it).

(`tab_main`, newly included by this commit, was cross-checked: its full-data Δ column equals the
`FullStat*`/`FullDelta*` means of `numbers.tex`/`provenance.md` for all five models and both
baselines.)

NEW ISSUES:

1. [minor] Appendix float/heading inversion — "A All arms" (Appendix heading) sits at the foot of
   page 6, *below* references [17]–[19], while its Table 4 floated to the top of page 6: the reader
   meets the table before its own section heading and before the last three bibliography entries.
   Fix: `\usepackage{flafter}` (floats never precede their source) or `\FloatBarrier` before
   `\bibliography`, or give `tab_main` `[h]` placement in the generated wrapper.
2. [minor] "(all arms in Table~\ref{tab:main}, Appendix~\ref{app:main})" — ambiguous: `tab_main`
   lists the five foundation-model arms plus the two baselines, but not the study's controls
   (scratch, probe-random) or the sweep arms; "all arms" can be read as "all arms of the study",
   which is false. Fix: "(the five arms above are reported in Table 4, Appendix A)" or add
   scratch/probe-random rows to `tab_main`.
3. [minor] "For MantisV2 the gap is +0.029 [+0.013,+0.048]" — the gap's direction is still implicit
   (r2 review 8's suggested wording was not adopted); the two preceding "is … behind its fine-tuned
   counterpart" sentences carry it, but "the scratch-trained MantisV2 trails its fine-tuned
   counterpart by 0.029 [0.013, 0.048]" would be unambiguous.
