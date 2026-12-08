# Task: fact-check + build check of paper v14 (review only; do not edit main.tex)
Read `experiments/specs/next-16-factcheck-r8.prompt.md` for the pattern, `reports/e4_summary.md`, `paper/generated/numbers.tex`,
`paper/generated/tab_*.tex`, `paper/main.tex` (commit HEAD; v14 adds the MiniRocket + ridge arm and a paper-1 continuation framing).
1. BUILD: compile `paper/main.tex` in a temp dir (remove it afterwards): report page count, LaTeX errors, undefined refs/macros,
   overfull boxes, and whether `\paperone` placeholder prints.
2. FACT-CHECK every sentence added or changed in v14 (abstract, intro paragraphs + contribution 3, Setup "Baselines and
   statistics", Results rank sentence + two new paragraphs, cost, Limitations, Summary, Appendix baselines). For each claim
   verify against generated macros/tables and the run records. Specific risks: (a) "no fine-tuned model is significantly more
   accurate than MiniRocket" and "three of five significantly less at full data" vs `tab_minirocket_pairs` Holm p; (b) "MiniRocket
   within one critical difference of RocketPFN" vs ranks/CD in `numbers.tex`; (c) "linear probes of all five models have lower mean
   accuracy than MiniRocket" vs `tab_main.tex` (both budgets); (d) equivalence statements at delta=0.02 vs `numEquiv*` macros;
   (e) paper 1 facts (96 UCR datasets, five labels per class, eight frozen models, 'at most about one point' fusion gain, official test
   splits) vs the paper 1 PDF at `/home/hadar/.claude/uploads/1689a182-cc41-4aa9-ba09-486ce268b150/d02ee0bb-main.pdf` (read pages 1-2);
   (f) MiniRocket recipe description vs `paper/baseline_configs.md` and `reports/baseline_validation/minirocket/`;
   (g) any sentence elsewhere in the paper now stale because MiniRocket is the 8th method (CD, ranks, 'both baselines', 'six comparisons').
3. Also check `reports/e4_summary.md` line saying MiniRocket is "outside the CD from RocketPFN/MR-Hydra" at 5/class: ranks 3.70 vs 3.00, CD 2.35 suggest it is inside.
Output `experiments/reviews/paper_r10.md`: first line BUILD ok/fail; then a list `WRONG | STALE | UNSUPPORTED | OK` per checked claim
with location; <= 40 lines.
