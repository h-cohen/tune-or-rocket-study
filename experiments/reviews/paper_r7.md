# paper_r7 — fresh build, page-4/5 overflow check, Spearman sentence

Build: `/tmp/opencode/paperbuild_r7`, stale `main.aux`/`main.pdf`/`main.log`/`main.out`/`main.bbl`/`main.blg`
and stale `generated/` deleted first; fresh copies of the current repo `paper/main.tex` (13973 B, edited
after the previous 01:49 build), `paper/refs.bib`, `paper/generated/`. Recipe `paper-assets_fix3.md` §3:
`pdflatex → bibtex → pdflatex ×2` with `TEXINPUTS="./sty:"` (tectonic-bundle `booktabs.sty` + hyperref dep
chain, system hyperref, no-op `xcolor.sty` stub), `latexmk` absent. Repo untouched except this file.
Build health: LaTeX errors 0, overfull boxes 0, no undefined references or citations; total 8 PDF pages
(body pages 1–4, References on page 5, appendix after).

## Overflow

- **Last text line on page 4** (then only the page-number footer "4"):
  `RocketPFN code exists). Scores are on held-out training data, not the official test splits.`
- **First lines on page 5 before the References heading:** none — `References` is the very first line of
  page 5.
- **Text lines spilling onto page 5: 0.** Nothing must be cut; the body (through Section 5, Limitations)
  ends on page 4 in the current `main.tex`.

## Page-4 ends of the previous 3 paragraphs (verbatim, `-layout` extraction)

1. Pretraining-benefits paragraph: `linear probe on a randomly initialised foundation model trails MR-Hydra by -0.124. As a random feature` /
   `map, a stack of random convolutions is far better than a random transformer.`
2. Cost paragraph: `the tuning sweep 89.2. RocketPFN took 7.9 GPU-hours and MR-Hydra at most 57.3 CPU core-hours, with` /
   `no GPU (shared host, so an upper bound).`
3. Related work: `Xu et al. [18] report that specialised foundation models do not beat well-tuned supervised` /
   `baselines.`

(The final paragraph on page 4 is Limitations, ending with the last line quoted above.)

## Spearman sentence (Results) — prints correctly

PDF text: `The difference is not significantly associated with training-set size (Spearman p = 0.117 and 0.418).`
Both macros resolve from `generated/numbers.tex`: `\numSpearmanBestFmNTrainFiveP` = 0.117,
`\numSpearmanBestFmNTrainFullP` = 0.418. No `??`/missing macros; the second p-value prints without an
explicit `p =` prefix (`and 0.418`), which is the source's shorthand, not a build artefact.
