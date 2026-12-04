# Task: implement E4 (MiniRocket + ridge baseline) — implementation only, NO launch

Read first: `experiments/specs/e4-minirocket-baseline.md` (authorized spec), `WORKFLOWS/experiment-execution.md`,
`paper/baseline_configs.md`. Mirror how the MR-Hydra baseline arm is implemented, validated against aeon,
and logged (`tor.runlog`, `experiments/results.jsonl`).

Objective: add a `minirocket_ridge` baseline arm: same 20 UCR datasets, same held-out-30% splits, same budgets
(five per class, full) and same 3 seeds as the MR-Hydra arm. Use aeon MiniRocket + ridge (alpha chosen by
internal CV on the training part only). Test split must stay locked (`TOR_PHASE` < 1).

Allowed: new arm module and tests, `scripts/paper/make_assets.py` extension (new arm in main comparison table,
ranks, equivalence/TOST, cost table), `paper/baseline_configs.md`. Forbidden: split files, existing run
records, official TEST split, secrets, `paper/main.tex`.

Steps: (1) implement + unit test on a tiny dataset; (2) dry run; (3) validate arm against aeon directly
(identical cells, like `reports/baseline_validation/`); (4) extend make_assets so the arm appears with macros
(`\numMiniRocket*`) and in the tables; (5) report the exact launch command. Do NOT run the full 120 cells;
a reviewer must approve first.

Report (<= 20 lines): changed files, commands, checks, deviations from spec, launch command.
