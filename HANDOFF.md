# Handoff — 2026-12-01 (session complete; resume only on the user's word)

Previous handoff (2026-11-28, resume task): superseded — its steps 0–4 are DONE, plus the authorized
post-run, E2c and fact-check work of the 2026-11-30 session (`experiments/specs/orchestrator-resume.prompt.md`).

## What was done (2026-11-30 → 12-01, branch phase1-pilot)
- Post-run audit found E2b incomplete despite the chain's "ok": 33 UniShape cells non-ok + 12 derived
  missing (recovery stages were skipped because the chain treated oom as done; a rerun without
  `TOR_CACHE` had written 33 error records — records preserved, append-only).
- Orchestrator ruling: classify technical (memory/environment); recover with the exact recipe via a
  minimal reviewed planner change (`--retry-failed`, commit `da299e1`), never by editing runlog data.
  Review r8 (`experiments/reviews/phase1-signal2_r8.md`): APPROVE.
- E2c (spec addendum `6e5cdfc`): rerun of full seed-0 for moment-large/unishape (80 cells) producing
  the derived ft_tabpfn seed-0 (80); older E2 seed-0 records superseded (latest-record rule), listed in
  the generated provenance "Superseded `ok` records" section.
- Chain `experiments/e2c-chain.sh` (PID log `experiments/pids/e2c-chain.pid`, status
  `experiments/logs/e2c-chain.status`): E2b 800/800 primary + 160/160 derived; E2c 80/80 + 80/80.
- Commits: `2d1a2d2` (E2b run records), `c13f708` (signal2 report), `6e5cdfc` (E2c addendum),
  `da299e1` (retry path + E2c plan), `57c9754` (recovery+E2c run records + chain provenance),
  `6657f51` (signal2 report), `a989831` (assets, `make_assets --strict` EXIT 0).
- Fact-check r2 (`experiments/reviews/paper_r2.md`): BUILD ok (4 body pages, no errors); 58 facts,
  3 wrong (CD sentence false for Chronos-Bolt after the E2c rank shift; seeds sentence ignores the
  seed-0-only `tuned` retrain arm; "trained on all training data" false for the sweep's inner-80%
  cells); 4 unverifiable in cited sources; 14 review items (3 major, 11 minor).
- Docs updated: `RESEARCH_STATE.md`, `EXPERIMENT_MAP.md`, `experiments/SUMMARY.md`, `PAPER_EVIDENCE.md`
  (missing-inputs section only — conclusions not rewritten).

## Decision/question this task informs
Whether the paper's claims hold with every arm at 3 seeds (yes with amendments) and whether the draft
is ready for the user's submission decision after a main.tex pass.

## Read first
`RESEARCH_STATE.md`, `PAPER_EVIDENCE.md` (missing inputs), `experiments/reviews/paper_r2.md`,
`paper/generated/provenance.md` (superseded-records section), `experiments/agent_logs/orchestrator.log`.

## Current blockers / open items (user decisions)
- `paper/main.tex` was NOT edited (not authorized): the 3 wrong facts + 14 r2 items remain; C5's CD
  sentence and the cost numbers (C11) are the material ones. Authorize the orchestrator's paper pass.
- Submission decision for the workshop paper.
- Prereg (TMLR) decisions: margin δ, dataset set, H1 framing, models; TabPFN v3.5 arm; TIGER;
  Mantis corpus size; UEA HC2 convention.
- Minor: `paper/refs.bib` editorial notes still print; `paper-assets_fix3.md` §4 stale ranks (one
  record line to add when authorized).

## Expected deliverable / acceptance criteria (next session)
main.tex updated per r2 and rebuilt (≤ 4 body pages, 0 wrong facts on a spot re-check); user's
submission decision recorded.

## Escalate/stop if
Any fact-check re-run finds a claim contradicted that cannot be fixed by quoting the current assets;
any request to read the official test split; any new experiment (needs a spec + authorization).
