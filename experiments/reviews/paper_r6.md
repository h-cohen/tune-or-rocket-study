# paper_r6 — build check of `paper/main.tex` and re-check of two sentences (round 6)

Reviewer pass, 2026-12-02. Scope per task: faithful PDF build of `paper/main.tex` in a temp dir outside
the repo with the `paper-assets_fix3.md` §3 workarounds; report body pages before References (criterion:
References heading starts on page 4 or earlier), LaTeX errors, undefined refs/cites/macros, overfull
boxes >5 pt, appendix order; plus a re-check of the Limitations sentence beginning "Where we report no
detectable difference" against `paper/generated/numbers.tex` and `reports/baseline_validation/summary.md`,
and of the Results "shows no detectable difference" sentence for spacing before the number. Repo
read-only apart from this file; build tree `/tmp/opencode/paper_r6_build` (no PDF committed).

## BUILD

Recipe exactly as `paper-assets_fix3.md` §3 (`latexmk` absent; system TeX tree is base-only):
`booktabs.sty`, `pdftexcmds.sty`, `infwarerr.sty` from the cached tectonic bundle; system `hyperref.sty`
kept; `xcolor.sty` a no-op stub — irrelevant here, `\todo` is defined but never invoked. Sequence
`pdflatex → bibtex → pdflatex ×2`, nonstopmode. `paper/` untouched.

- **Total PDF: 8 pages.** Body pages 1–4 complete (through "…matched aeon's classifier exactly on six
  datasets and"); References occupies pages 5–6; appendix pages 7–8.
- **References starts on page 5 — the "page 4 or earlier" requirement is NOT met.** Exactly two body
  lines spill to page 5 before the heading (verbatim from pdftotext, top of page 5):
  `three seeds; no official RocketPFN code exists). Scores are on held-out training data, not the official test`
  `splits.`
  These are the tail of the Limitations paragraph (last sentence). Moving those two lines onto page 4
  (≈2 lines of space) would satisfy the criterion.
- **LaTeX errors:** 0 (no `!` lines in `main.log`).
- **Undefined refs / cites / macros:** none. No undefined-reference, undefined-citation or
  undefined-control-sequence warnings; no `??` or stray `\num…` in the PDF text. The round-3
  `\ref{tab:stats}` defect is gone: `main.tex:90` now uses `\ref{tab:stats-full}`, which resolves.
  `main.blg`: 0 warnings.
- **Overfull boxes:** 0 (no Overfull `\hbox`/`\vbox`, no Underfull), so none >5 pt.
- **Appendix order (matches source and body references):** A "All arms" (`app:main`,
  `main.tex:196`) → B "Equivalence and power" (`app:equiv`, `main.tex:199`).

## SENTENCE RE-CHECKS

**Limitations ("Where we report no detectable difference…") — correct against sources.** Renders as
"…of six comparisons at a two-point margin, the bootstrap TOST is equivalent in 0 and the signed-rank
TOST in 2, and the minimum detectable effect at 80\% power is 0.024 to 0.069."

- Six comparisons at a two-point margin: `tab_equiv.tex` has exactly 6 rows (2 best-FM budgets,
  2 MantisV2-full references, 2 probe-gain models) at margins δ=0.02/0.03; DTwo = the 2-point margin. ✓
- `\numEquivCountBootstrapDTwo` = 0: all six bootstrap `*DTwo` verdicts are `inconclusive`. ✓
- `\numEquivCountSignedRankDTwo` = 2: `equivalent` only for BestFmFull and MantisFullMrhydra at DTwo;
  the other four are `inconclusive`. ✓
- `\numEquivMdeSmallest`/`\numEquivMdeLargest` = 0.024/0.069: the six MDEs are 0.024, 0.032, 0.035,
  0.040, 0.056, 0.069; `tab_equiv.tex` defines MDE at 80% power, α=0.05. ✓
- "MR-Hydra matched aeon's classifier exactly on six datasets and three seeds; no official RocketPFN
  code exists": `reports/baseline_validation/summary.md` gives 6 datasets × 3 seeds = 18/18 cells with
  all differences exactly 0.000000 and identical predicted labels, and states no official RocketPFN
  package/source release was found. ✓ (note: "exactly" is supported only for these 6 datasets, which
  is what the sentence claims).

**Results ("…shows no detectable difference … see Limitations") — spacing before the number correct.**
Renders as "…(not a test of equivalence; see Limitations): -0.001 [−0.026, +0.026] with five labels per
class and -0.008 [−0.024, +0.006] with full data." — a space after the colon before `\numBestFmStatFiveMean`
in the source (`main.tex:107`) is preserved in the PDF (no glued `):-0.001`), and the `\ci` spacing is
intact. Values match `numbers.tex` (`\numBestFmStatFive*` = −0.001 [−0.026, +0.026];
`\numBestFmStatFull*` = −0.008 [−0.024, +0.006]).

## VERDICT

CHANGES_REQUIRED (one item only): the References heading starts on page 5; two body lines spill past
the 4-page budget (quoted above). Everything else is clean: 0 LaTeX errors, 0 undefined
refs/cites/macros, 0 overfull boxes >5 pt, appendix order correct, and both re-checked sentences agree
with `numbers.tex`, `tab_equiv.tex` and `reports/baseline_validation/summary.md`, with correct spacing
before the number. `main.tex` is outside this task's write scope, so no fix was applied.
