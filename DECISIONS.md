# Research decisions log

Durable decisions only; detail in linked files. Older rulings: `docs/phase0/sdd/progress.md`,
`docs/phase1/decisions.md`, `docs/phase1/sdd/progress.md`. Format: date — decision; alternatives;
rationale/evidence; implications. (U) = user decision, (O) = orchestrator ruling under delegation.

- 2026-11-20 (U) — Paper 2 is standalone; paper 1 code/embeddings unavailable; public data/checkpoints only. Implications: `NEXT-PAPER-BRIEF.md`.
- 2026-11-20 (U) — Phase 0 computes no accuracy; official test split never read before preregistration (`tor.data.load_test` guard).
- 2026-11-23 (U) — Venue TMLR (main study); primary training-free baseline RocketPFN; TabPFN local v2.5, hosted v3.5 later as a separate arm label. `docs/phase1/decisions.md`.
- 2026-11-23 (O) — Also run MR-Hydra (cheap; reviewers expect it). Pilot FMs: mantisv2, moment-base, chronos-bolt-base. TIGER only if public code runs (not yet checked). `docs/phase1/decisions.md`.
- 2026-11-24 (U) — Signal check failed S1 under its pre-committed rule -> drop the weight-statistics decomposition as headline; lead with fine-tuned FMs vs RocketPFN across label budgets with measured cost. `reports/signal/verdict.md`, `docs/phase1/decisions.md`.
- 2026-11-24 (U) — Pilot design: score on held-out 30% of TRAIN; extend the signal runner; one shared recipe for all arms. `docs/superpowers/specs/2026-11-24-phase1-pilot-design.md`.
- 2026-11-24 (U) — Every implementer/reviewer runs via OpenCode; Claude only orchestrates; git only under the repo-local identity; no attribution trailers.
- 2026-11-25 (U) — Pilot result reads as a negative result; run early signal experiments E1–E3 with gates fixed in advance; UniShape allowed for research use (no source copied). `experiments/specs/phase1-signal2.md`.
- 2026-11-25 (U) — RocketPFN is a third-party method (not the user's); no conflict-of-interest framing.
- 2026-11-25 (U) — Gates: E1 FAIL, E2 FAIL, E3 PASS -> write a workshop paper now (option 2); TMLR analysis paper possibly later. `reports/signal2/summary.md`.
- 2026-11-26 (U) — Paper must be publication grade: no mention of runs stopped by OOM — every cell must be run; statistics and precise claims. Claude writes paper prose; numbers only from generated assets. Format: generic 4 pages.
- 2026-11-26 (U) — Complete the tuning sweep for all five models (E1b); "not in a rush".
- 2026-11-26 (O) — OOM recovery must be exact: micro-batch accumulation with BatchNorm head and loss on the full logical batch (fix `3e90009`), ladder k up to 64 (`bfef729`). Dropout masks differ per chunk (different random draw, same recipe).
- 2026-11-27 (O) — Full-data oracle uses only grid cells trained on 100% of the pool (E1c, E1b for chronos-bolt); the inner-80% E1/E2 grid cells are excluded. Reason: an oracle trained on 80% is not an upper bound.
- 2026-11-27 (O) — Validation-split ("tuned") selection is not reported as evidence: inner-val sets of 4–9 samples made it noise (`experiments/reviews/phase1-signal2_diag1.md`); the oracle bound carries the tuning claim.
- 2026-11-27 (O, pending authorization of the run) — E2b: give MOMENT-large and UniShape the head/LoRA/full(+ft_tabpfn) arms with 3 seeds so every reported arm has 3 seeds. Spec addendum committed (`7db5d6c`); implementation stopped by the user mid-task.
- 2026-11-28 (U) — Migrate to the research-management system in this repo; stop all research work until the user says continue.
- 2026-12-04 (U) — Authorize E4: MiniRocket+ridge baseline on the same 20 UCR datasets/splits/3 seeds, CPU only; paper 2 framed as continuation of paper 1 (cite with placeholder arXiv id); frozen-probe vs MiniRocket from existing arms, no new FM runs; page limit lifted (5-6 body pages OK). `experiments/specs/e4-minirocket-baseline.md`.
- 2026-12-08 (U) — Paper 1 code/numbers are comparable to paper 2 (user double-checked); do not state "paper 1 code unavailable / not directly comparable". Supersedes the 2026-11-20 note for the MiniRocket arm.
