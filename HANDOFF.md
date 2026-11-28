# Handoff — 2026-11-28 (all work paused by the user; resume only on the user's word)

Previous Phase 0 handoff (setup on a new machine, open items): `docs/archive/HANDOFF-phase0-2026-11-20.md`.

## Resume task (specific and bounded)
Finish the workshop paper's evidence: E2b, then assets, then fact-check. Steps, each one agent
(routing in `AGENT_ROUTING.md`), each gated:
0. Ops agent (read-only): report `git status --short`, `git diff --stat`, and whether the stopped E2b
   implementer left partial edits in `tor/`, `scripts/paper/`, `tests/`; report the origin of the 5
   uncommitted lines in `runs/runlog.jsonl` / `experiments/results.jsonl`. Do not discard anything.
   Orchestrator then commits or asks the user.
1. Implementer: `experiments/specs/next-01-e2b-implement.prompt.md` (E2b in `tor/signal/signal2.py`
   + generator fixes in `scripts/paper/make_assets.py`; no GPU). Spec: `experiments/specs/phase1-signal2.md`
   "Addendum 2026-11-27 — E2b".
2. Reviewer (different family): review the step-1 commits against the addendum and
   `experiments/reviews/paper_r1.md` items 7, 9, 17, 21; verdict `experiments/reviews/phase1-signal2_r7.md`.
3. Ops: GPU check, dry run `python -m tor.signal.signal2 --only E2b --dry-run`, then the chain
   `--only E2b --timeout 7200` -> `--oom-retry-accum` -> `--timeout 21600`; commit runs; run
   `signal2_report`; then `scripts/paper/make_assets.py --out paper/generated --strict` (must exit 0).
4. Reviewer: `experiments/specs/next-04-paper-factcheck.prompt.md` (writes `experiments/reviews/paper_r2.md`).
5. Orchestrator: update `paper/main.tex` (Setup arms sentence becomes true for all 5 FMs after E2b;
   probe-gain numbers from the fixed macros), then `PAPER_EVIDENCE.md`.

## Decision/question this task informs
Whether the paper's claims (C1–C11, `PAPER_EVIDENCE.md`) hold with every arm at 3 seeds, and whether
the draft is ready for the user's submission decision.

## Read first
`RESEARCH_STATE.md`, `EXPERIMENT_MAP.md`, `PAPER_EVIDENCE.md`, the E2b addendum, `experiments/reviews/paper_r1.md`.

## Current blocker / uncertainty
User authorization for E2b (compute; estimated by orchestrator, not measured: MOMENT-large is the
dominant cost, ~1600 s per full-data ElectricDevices cell). Uncommitted/partial state (step 0).

## Expected deliverable / acceptance criteria
E2b cells all ok; `--strict` exit 0; fact-check r2: 0 wrong facts; paper compiles to <= 4 body pages.

## Escalate/stop if
Any gate in `phase1-signal2.md` would be affected (must not be); a cell cannot be recovered without a
recipe change; a fact-check finds a claim the new data contradicts (report to the user, do not rewrite
the claim to fit); any request to read the official test split.
