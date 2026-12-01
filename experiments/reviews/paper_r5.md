# paper_r5 — assets regen, build, fact-check of `paper/main.tex` changes since `6f3dea5` (round 5)

Reviewer pass, 2026-12-02. Scope per task: `make_assets.py --strict` into a temp copy of
`paper/generated` (repo untouched), HEAD-vs-worktree `numbers.tex` macro check, PDF build in a temp
dir with the `paper-assets_fix3.md` §3 workarounds, fact-check of every sentence changed by
`git diff 6f3dea5 -- paper/main.tex` against `paper/generated/tab_equiv.tex`, `numbers.tex` and
`reports/baseline_validation/summary.md`, and status of the `paper_r4.md` items. `paper/main.tex`,
code and generated assets untouched; no commits, no sub-agents, no GPU, no secrets.

## ASSETS

ASSETS: `python scripts/paper/make_assets.py --strict --out /tmp/opencode/paper_r5/generated` (tor env,
run from the repo root) — **exit 0**, "wrote 12 files"; the repo's `paper/generated/` was not touched.
Fresh regeneration vs the working tree: **11 of 12 files byte-identical** (numbers.tex, all 6 tables,
all 3 PDFs, tab_stats_*); `provenance.md` differs on **2 cosmetic lines** (below). `numbers.tex`
HEAD (`0c71538`) vs working tree: **byte-identical, diff empty** (368 `\newcommand` each, macro-name
sets equal) — every macro in HEAD survives unchanged in the working tree; the allowance for
`\numEquiv*` additions was not needed (the working tree is clean; the 58 `\numEquiv*` macros were
already added in HEAD itself). Characterisation of the v8 numbers change for the record:
`git diff fd65f72 HEAD -- paper/generated/numbers.tex` = +58 lines / −0, and all 58 are
`\numEquiv*` (0 non-`\numEquiv` additions). Diff summary: **empty** for HEAD vs worktree.

**Non-reproducibility of `provenance.md` (new, minor).** A fresh `--strict` run from the committed
code does not reproduce the committed `paper/generated/provenance.md`; two lines differ, both
hand-edited in the artifact but not in the generator:

| line | committed (`HEAD`) | generator output |
|---|---|---|
| 217 | "Six comparisons in three families" | "6 comparisons in three families" (`make_assets.py:1939` prints `{equiv_count}`) |
| 222 | "`\numEquivSignedRankVerdict<Stem>DThree`/`DTwo`" | "`…DTwo`/`DThree`" (`make_assets.py:1959`) |

No numbers are affected (provenance is metadata), but "every asset comes from make_assets.py" is
violated for this file. Fix: revert the artifact to generator output or make the wording change in
`make_assets.py` and regenerate.

## BUILD

BUILD: built as in `paper-assets_fix3.md` §3 / `paper_r4.md`: fresh `/tmp/opencode/paper_r5/build`
with `paper/main.tex`, `paper/refs.bib`, `paper/generated/` copied in,
`TEXINPUTS=/tmp/texdeps:` (tectonic-bundle `booktabs.sty` + hyperref dependency chain, system
hyperref 7.00n kept, `xcolor.sty` no-op stub — verified still a stub), `pdflatex → bibtex →
pdflatex ×2`, all passes exit 0. `latexmk` still absent. Build tree outside the repo; no PDF
committed.

- **Body before References: 4 full pages + 5 body lines on page 5** (Limitations spills over; the
  `References` heading sits mid-page 5). **Exceeds the 4-body-page limit** (r4 build ended the body
  at the foot of page 4; the v7/v8 Limitations additions pushed it over). Total PDF 8 pages
  (refs pages 5–6, appendix pages 7–8).
- **LaTeX errors:** none (`^!` count 0). **Undefined references / citations / `\num...` macros: 0.**
  bibtex 0 warnings, no rerun warnings. Underfull boxes: 0.
- **Overfull boxes >5 pt: 1** — `Overfull \hbox (40.92235pt too wide) … at lines 12–26` inside
  `generated/tab_equiv.tex` (the new Table 5 tabular is ~41 pt wider than `\textwidth`). New with
  the equivalence table; r4 had 0 overfull.
- **Appendix floats vs headings:** `tab_main` **still does not print after its heading** — Table 4
  tops page 7 while both headings "A All arms" and "B Equivalence and power" are pushed to the foot
  of page 7 (r4 NEW ISSUE 1 / item 10 unchanged). `tab_equiv` does print after its heading in order
  (heading at the foot of page 7, Table 5 on page 8), but the heading is orphaned from its table.
  Fix unchanged: `flafter` / `\FloatBarrier` / `[h]`, or place headings with the floats.

## FACTS

FACTS: 15 checked; wrong: 1 (F8, wording-level).

Evidence: `paper/generated/tab_equiv.tex`, `numbers.tex`, `tab_stats_pretrain.tex`,
`tab_stats_bestfm.tex`, `reports/baseline_validation/summary.md`.

Changed sentences (`git diff 6f3dea5 -- paper/main.tex`: 3 hunks — the "shows no detectable
difference" Results sentence, the Limitations equivalence/baseline block, the Appendix B input):

1. "shows no detectable difference from the baselines (the interval contains zero …)" (best
   configuration vs best baseline) — TRUE: both 95% CIs contain zero (`\numBestFmStatFiveMean`
   −0.001 [−0.026, +0.026], `\numBestFmStatFullMean` −0.008 [−0.024, +0.006]) and the Holm-corrected
   two-sided Wilcoxon is non-significant (p = 1.000 / 1.000, `tab_stats_bestfm`).
2. The four printed values in that sentence match `numbers.tex` exactly — TRUE.
3. "(the interval contains zero; this is not a test of equivalence, see Limitations)" — TRUE and
   honest; no equivalence is asserted.
4. Named no-detectable-difference case 1 (best configuration vs baselines) — TRUE: also the 90% CIs
   in `tab_equiv` (−0.008 [−0.021, +0.004] full; −0.001 [−0.022, +0.021] five) contain zero.
5. Named case 2 (MantisV2 vs MR-Hydra) — TRUE: −0.002 [−0.022, +0.019], p = 0.679 (95%,
   `numFullStatMantisFullMrhydra*`) and −0.002 [−0.019, +0.016] (90%, `tab_equiv`) both contain
   zero; corrected test non-significant. (Five-per-class −0.033 [−0.072, +0.005], p = 0.185 also
   contains zero; the named claim is the full-data one.)
6. Named case 3 (pretraining gain of MantisV2 and UniShape) — TRUE: probe − random, full data
   +0.006 [−0.027, +0.045], p = 0.619 (MantisV2) and +0.010 [−0.037, +0.051], p = 0.342 (UniShape);
   90% CIs [−0.022, +0.039] / [−0.029, +0.045]; five-per-class +0.007 / +0.003 also contain zero.
   All intervals contain zero, all tests non-significant.
7. MantisV2 vs RocketPFN is correctly **not** among the named cases and its interval excludes zero
   (−0.022 [−0.047, −0.003] 95%; [−0.042, −0.005] 90%), consistent with Results "Its interval
   against RocketPFN excludes zero" — TRUE (as the task notes).
8. **"of six such comparisons"** — **WRONG as worded** (imprecise). The equivalence table has
   exactly 6 rows, but only **five** of them are "such" (no-detectable-difference) comparisons: the
   three named cases map to 2 best-FM budgets + 1 MantisV2-vs-MR-Hydra + 2 probe gains. The sixth
   row (MantisV2 full vs RocketPFN) has an interval excluding zero and is explicitly excluded from
   the named list. Either "five such comparisons" (and describe RocketPFN as a contrast) or "six
   comparisons, five of them such".
9. "at a margin of two accuracy points" — TRUE (δ = 0.02 is tested; the quoted counts are the
   δ = 0.02 column).
10. "finds the bootstrap TOST equivalent in 0 and the signed-rank TOST in 2" — TRUE: `tab_equiv`
    δ = 0.02 columns give 0 `equiv.` (boot) and 2 `equiv.` (SR: 0.021 best-FM/full, 0.033
    MantisV2−MR-Hydra); macros `\numEquivCountBootstrapDTwo` = 0, `\numEquivCountSignedRankDTwo` = 2.
11. "with 20 datasets the minimum detectable effect at 80% power ranges from 0.024 to 0.069" —
    TRUE: MDE column min 0.024 / max 0.069 (`\numEquivMdeSmallest`/`\numEquivMdeLargest`), n = 20.
12. "Both baselines are our own code" — TRUE (`summary.md`: ours is a re-assembled pipeline;
    `RocketPFNArm` is our re-implementation).
13. "the MR-Hydra arm gave predictions identical to aeon's MultiRocketHydraClassifier in a check on
    six datasets and three seeds" — TRUE (`summary.md`: 6 datasets × 3 seeds = 18 cells, identical
    predicted labels 18/18, max |diff| = 0.000000).
14. "no official RocketPFN code was available to compare against" — TRUE (`summary.md`: no official
    package or source release found for the arXiv paper).
15. Appendix B wiring — TRUE: `\ref{app:equiv}` renders "Appendix B", `\input{generated/tab_equiv}`
    builds (Table 5), label `tab:equiv` defined.

Residual (not wrong): the Limitations sentence prints "…see Limitations):−0.001" (no space before
`\numBestFmStatFiveMean`, REVIEW 4 below). "six such comparisons" (F8) is the only fact error.

## R4 STATUS

Against `experiments/reviews/paper_r4.md`:

- **1 [major] headline scope vs evidence — OPEN.** Unchanged since `6f3dea5`: the abstract still
  states "No model is more accurate than RocketPFN at either budget" with scoping only from the
  setup sentence; no title/abstract scoping added; confirmatory study still pending.
- **2 [major] non-significance as parity — FIXED (residual minor).** "reaches parity" is gone
  ("shows no detectable difference … this is not a test of equivalence"), and the demanded
  equivalence tests plus power analysis now exist (Appendix B TOST at δ = 0.02/0.03 × 2 test
  versions, MDE at 80% power), with the Limitations explicitly declining to claim equivalence.
  Residual: the abstract's "indistinguishable from zero" remains an absence-of-evidence phrase
  (the Limitations caveat covers the same two models).
- **3 [major] baseline reproduction / recipe fairness — MOSTLY FIXED, residual open.** The MR-Hydra
  validation against upstream aeon 1.6.0 (18/18 identical cells) and the RocketPFN "no upstream
  code" disclosure are now in Limitations and backed by `reports/baseline_validation/summary.md`.
  Residual: RocketPFN has no upstream to validate against (disclosed), and the FM-sweep vs
  baseline-defaults tuning asymmetry still rests on the oracle upper-bound argument alone.
- **6 [minor] MR-Hydra disclosure — FIXED.** "(re-assembled from aeon's transformers; only
  threading and per-seed kernel seeds differ)" is in the Setup sentence (present since `6f3dea5`);
  both requested disclosures (hand assembly, n_jobs/random_state overrides) are made.
- **7 [minor] related-work attachments — FIXED.** "consistent in direction with our probe results"
  and "(up to 23 points; its two forecasters include Chronos-Bolt)" are in the text (present since
  `6f3dea5`); the ambiguous "Chronos-Bolt among them" attachment is gone. Residual: the per-instance
  attribution of the ~23-point maximum remains "not verified", now harmlessly un-implied.
- **8 [minor] abstract random-weight claim — FIXED.** "…the strongest of the five **with full
  data**" (qualifier present since `6f3dea5`).
- **9 [minor] recipe scope / signed numbers — PARTIAL.** The recipe sentence now enumerates "The
  probe, head, LoRA and full-training arms and the scratch control" (FT-TabPFN and the sweep
  excluded) — fixed. Open residual: "A Chronos-Bolt trained from scratch is +0.273 behind its
  fine-tuned counterpart and MOMENT-base +0.068" still prints signed numbers after the directional
  "behind" (as do "trails … by +0.029" and "+0.124 … trails MR-Hydra by").
- **10 [minor] appendix float inversion — OPEN.** `tab_main` still precedes "A All arms" on page 7;
  now both appendix headings are pushed to the foot of page 7 below Table 4 (and "B Equivalence and
  power" is orphaned from Table 5 on page 8).

(Items 4, 5, 11 — not in the requested set — are unchanged: pretraining-attribution depth open;
reproducibility statement/per-seed variance open; `paper-assets_fix3.md` §4 stale-but-noted.)

## REVIEW (new at r5)

1. [major] **Body exceeds the 4-page limit.** Body text runs 5 lines onto page 5 before References
   (the v7/v8 Limitations additions). ~6 lines must be cut (or the equivalence summary moved to the
   appendix) to restore a 4-page body.
2. [minor] **"six such comparisons"** miscounts the antecedent set (FACTS F8): five of the six
   analyzed comparisons are no-detectable-difference cases; the sixth (MantisV2 vs RocketPFN,
   interval [−0.042, −0.005]) is deliberately not one. One-word fix.
3. [minor] **New overfull box:** `tab_equiv.tex` tabular is 40.9 pt too wide (`\scriptsize` +
   `\tabcolsep 3pt` insufficient). Fix in the generator (narrower columns or `resizebox`).
4. [minor] **Missing space** in the changed Results sentence: "…see Limitations):\numBestFmStatFiveMean"
   renders "Limitations):-0.001".
5. [minor] **`paper/generated/provenance.md` not reproducible** from the committed generator
   (ASSETS above): 2 hand-edited lines. Regenerate or fix the generator wording.
