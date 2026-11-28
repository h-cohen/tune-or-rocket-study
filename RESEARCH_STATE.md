# Research state (compact) — 2026-11-28

## Goal / phase
- Goal: a publishable paper on fine-tuned TS foundation models vs training-free ROCKET-family
  classifiers (now: 4-page workshop paper; later option: preregistered TMLR study).
- Phase: Phase 1 exploratory, complete except E2b. ALL WORK PAUSED by the user (2026-11-28) pending
  migration review; resume only on the user's word.

## Current question / hypothesis
- Can the workshop paper's claims be stated with every arm at 3 seeds and every number traceable?
- Testable claims: C1–C11 in `PAPER_EVIDENCE.md`.

## Key evidence (measured, held-out 30% of TRAIN, 20 UCR datasets)
- No FM full fine-tune beats RocketPFN at either budget (10/10 mean Δ < 0); 4 of 5 significantly worse
  with full data (Holm p <= 0.019); MantisV2 level with MR-Hydra (−0.002 [−0.022, +0.019]).
- Best-of-all FM config per dataset reaches parity only: 0.000 / −0.014 (n.s.).
- Oracle tuning bound trails the best baseline for all 5 FMs; full-data CIs exclude 0.
- Pretraining (probe vs random frozen): large for Chronos-Bolt (+0.131), MOMENT; ~0 for MantisV2 and
  UniShape. Random-init FM probe trails MR-Hydra by 0.124.
- Signal check S1 FAIL; E1 FAIL; E2 FAIL; E3 PASS (`reports/signal/verdict.md`, `reports/signal2/summary.md`).
- Source: `paper/generated/numbers.tex` @ `fa1e74e`; all paper cells present (`--strict` exit 0).

## Decisions / unresolved
- See `DECISIONS.md`. Unresolved (user): authorize E2b; prereg decisions (margin δ, dataset set, H1
  framing, models); TabPFN v3.5 arm (quota after 2026-12-01); TIGER inclusion; Mantis corpus size;
  UEA HC2 convention.

## Experiments
- See `EXPERIMENT_MAP.md`.

## Blockers / contradictions (flagged, not resolved)
- E2b implementer was stopped mid-task: unknown partial edits may exist in `tor/`, `scripts/paper/`,
  `tests/` — check `git status` first.
- Uncommitted: `paper/main.tex` (v4 text fixes), `runs/runlog.jsonl` and `experiments/results.jsonl`
  (+5 lines each, origin unknown — possibly from the stopped agent's tests or the last recovery run)
  [NEEDS INPUT: inspect before committing]. Many review files untracked.
- Probe-gain macros vs `tab_pretrain` disagree (pairing definitions) — generator fix pending.
- `docs/phase1/decisions.md` says UniShape is out of the pilot; later user ruling (2026-11-25) allowed
  it for E2/E3 — both stand (pilot excluded it; signal2 includes it).
- Old `HANDOFF.md` open item "RocketPFN arXiv ID 2606.21786 vs 2606.21776": bibliography agent verified
  2606.21786 exists with the RocketPFN entry (`paper/refs_check.md`).

## Next action (one highest-value action; requires user authorization)
- Task: run E2b (implement -> review -> dry run -> run), then regenerate assets `--strict`, then
  fact-check the paper (`HANDOFF.md`).
- Decision it informs: whether claims C2/C7 hold with 3 seeds for MOMENT-large and UniShape, and
  whether head/LoRA can be reported for all five FMs.
- Minimum evidence: E2b cells complete, `make_assets --strict` exit 0, fact-check r2 with 0 wrong.

## Relevant artifacts
- Specs: `experiments/specs/` · Runs: `runs/runlog.jsonl`, `experiments/results.jsonl` ·
  Evidence: `PAPER_EVIDENCE.md` · Paper: `paper/main.tex`, `paper/generated/` · Reviews: `experiments/reviews/`
