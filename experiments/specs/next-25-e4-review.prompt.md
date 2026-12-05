# Task: independent pre-launch code review of E4 (MiniRocket + ridge arm), review only

Spec: `experiments/specs/e4-minirocket-baseline.md`. Implementation commit `7f057ae` (git show it).
Check: (1) same datasets/splits/budgets/seeds as the MR-Hydra arm; (2) no leakage, official TEST split
untouched (`tor.data.load_test` locked); ridge alpha chosen on train part only; (3) recipe matches aeon
MiniRocketClassifier + spec; seed semantics (random_state=seed varies kernels bias/channel draw: acceptable
or not, and what the paper must say); (4) runlog/results.jsonl writing, resumability, no overwrite of
existing records; (5) make_assets/equivalence changes correct (ranks, CD, Holm, TOST, macros);
(6) launch command safe (cores/GPU limits, CPU only, TOR_CACHE).
Do not modify any file except writing the verdict.
Output: `experiments/reviews/e4_r1.md`, first line `VERDICT: APPROVE` or `VERDICT: CHANGES_REQUIRED`,
then <= 20 lines of findings with file:line.
