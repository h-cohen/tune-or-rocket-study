# Research state (compact) — 2026-12-01

## Goal / phase
- Goal: a publishable paper on fine-tuned TS foundation models vs training-free ROCKET-family
  classifiers (now: 4-page workshop paper; later option: preregistered TMLR study).
- Phase: Phase 1 exploratory experiments COMPLETE, including E2b (+ recovery) and E2c. All reported
  arms have 3 seeds for all 5 FMs; `make_assets --strict` exit 0. Fact-check r2 done; `paper/main.tex`
  not yet updated to the post-E2b/E2c numbers (not authorized this session).

## Current question / hypothesis
- Do the paper's claims (C1–C11, `PAPER_EVIDENCE.md`) hold with every arm at 3 seeds and every
  number traceable? Answer: yes with amendments — C5 is contradicted in part (Chronos-Bolt now within
  one CD of RocketPFN), C11 cost numbers are stale, C2 is strengthened; see
  `PAPER_EVIDENCE.md` "Missing inputs / unresolved issues".

## Key evidence (measured, held-out 30% of TRAIN, 20 UCR datasets; assets @ `a989831`, runs @ `57c9754`)
- No FM full fine-tune beats RocketPFN at either budget (10/10 mean Δ < 0); 4 of 5 significantly worse
  with full data (Holm p 0.006–0.018; MantisV2 0.185). NEW: MOMENT-large now also significantly worse
  at the five-per-class budget (p 0.014/0.018), previously n.s. (p 0.255).
- MantisV2 level with MR-Hydra (−0.002 [−0.022, +0.019]).
- Best-of-all FM config per dataset reaches parity only: −0.008 [−0.024, +0.006] (full); W/T/L 8/3/9,
  6/6/8.
- Oracle tuning bound trails the best baseline for all 5 FMs; full-data CIs exclude 0.
- Pretraining (probe vs random frozen): large for Chronos-Bolt (+0.131), MOMENT-large (+0.083),
  MOMENT-base (+0.049); ~0 for MantisV2 (+0.006, p 0.619) and UniShape (+0.010, p 0.342). Pairing
  macros now equal `tab_pretrain` (old contradiction resolved).
- Ranks (full data): RocketPFN 2.40 first; only MOMENT-base, MOMENT-large, UniShape > 1 CD
  (2.014) behind; Chronos-Bolt gap 2.00 < CD (C5 amendment). Friedman p < 0.001 (both budgets).
- Random-init FM probe trails MR-Hydra by 0.124.
- Cost: full FT 17.1 GPU-h (was 10.8 pre-recovery), grid 89.2, RocketPFN 7.9 GPU-h, total 154.2 GPU-h;
  MR-Hydra ≤ 57.3 CPU core-h.
- Signal check S1 FAIL; E1 FAIL; E2 FAIL; E3 PASS (`reports/signal/verdict.md`, `reports/signal2/summary.md`).

## Decisions / unresolved
- See `DECISIONS.md`. Unresolved (user): authorize main.tex edits per fact-check r2 (3 wrong facts,
  14 review items); submission decision; prereg decisions (margin δ, dataset set, H1 framing, models);
  TabPFN v3.5 arm (quota after 2026-12-01); TIGER inclusion; Mantis corpus size; UEA HC2 convention.

## Experiments
- See `EXPERIMENT_MAP.md` (E2b and E2c rows are the latest).

## Blockers / contradictions (flagged, not resolved)
- C5 partly contradicted by the E2c rank shift; C11 stale; both listed in `PAPER_EVIDENCE.md`
  (missing inputs) — not rewritten pending user authorization.
- Incident record (technical, preserved): 33 UniShape E2b cells failed in the first chain (recovery
  stages skipped because exit codes treat oom as done) and a mis-launched rerun without `TOR_CACHE`
  wrote 33 error records; recovered with the exact recipe via `--only E2b --retry-failed`; the failed
  records remain in the runlog (append-only policy) and are visible in provenance.
- `paper-assets_fix3.md` §4 rank correction is stale after E2c (r2 item 14).

## Next action (one highest-value action; requires user authorization)
- Task: update `paper/main.tex` per fact-check r2 (the 3 wrong facts + majors; Setup-arms sentence
  true for all 5 FMs; probe-gain numbers from the fixed macros; new cost table numbers), then the
  user's submission decision.
- Decision it informs: whether the draft is ready for submission with all numbers current.
- Minimum evidence: r2 items addressed; a final rebuild; optionally a quick r3 spot check.

## Relevant artifacts
- Specs: `experiments/specs/` · Runs: `runs/runlog.jsonl` @ `57c9754`, `experiments/results.jsonl` ·
  Evidence: `PAPER_EVIDENCE.md` · Paper: `paper/main.tex`, `paper/generated/` @ `a989831` ·
  Reviews: `experiments/reviews/` (latest: `phase1-signal2_r8.md`, `paper_r2.md`)
