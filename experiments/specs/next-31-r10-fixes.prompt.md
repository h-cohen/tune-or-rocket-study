# Task: apply r10 asset-side fixes and build deliverable (no new runs; do not edit paper/main.tex)
Source: `experiments/reviews/paper_r10.md`.
1. `scripts/paper/make_assets.py` (+ tests): the `tab_equiv.tex` caption must describe all five equivalence families
   (parity 2, mantis_full 2, probe_gain 2, ladder 6, fm_minirocket 10; Holm within each family) instead of the old single family.
   Also fix the `tab_stats_full` caption wording if it says "the two training-free baselines" without naming them: say "RocketPFN and MR-Hydra".
2. `reports/e4_summary.md`: correct the line claiming MiniRocket is "outside the CD from RocketPFN/MR-Hydra" at 5/class
   (it is inside: 3.70 vs 3.00/3.05, CD 2.35; also inside at full data).
3. Regenerate assets (`make_assets.py --strict` must exit 0), run affected tests.
4. Build the paper PDF from `paper/main.tex` (same procedure as r10: temp dir, removed afterwards) and copy it to
   `deliverables/paper.pdf`; also refresh `deliverables/arxiv_source.tar.gz` the way the v13 release did (check `next-21-finalize.prompt.md`).
   Report page count, LaTeX errors, undefined refs, overfull boxes.
5. Commit explicit paths, plain message, no trailers.
Report <= 10 lines.
