# SDD ledger — plan: docs/superpowers/plans/2026-11-23-signal-check.md
Spec: docs/superpowers/specs/2026-11-23-signal-check-design.md
Branch: phase1-pilot. Workspace (gitignored): .superpowers/sdd/2026-11-23-signal-check. Implementers: sonnet; reviewers: sonnet; load-bearing/final: opus.
Common rules: docs/phase0/sdd/implementer-common.md + path overrides in docs/phase0/sdd/task-15-brief.md; constraints docs/phase0/sdd/constraints.md.

## Pre-flight scan
| Pair / task | Finding |
|---|---|
| T1→T4 | train_epochs(seed=) used by run_cell: ok |
| T2→T4 | split files splits/signal/*.json consumed by run_cell: ok |
| T3→T4 | apply_init_control(model.backbone, kind, seed); MantisClassifier.backbone verified in tor/models/mantis.py:63 |
| T4 | RocketPFNArm signature (make_classifier, n_groups, kernels_per_group, threads, seed) verified; _make_classifier uses module SEED for TabPFN random_state (TabPFN randomness not per-seed) |
| T4 | isolated_runner(timeout_s, device, threads, run_cfg, kind) verified in tor/probes/memtime.py |
| T5 | consumes only records: ok |

## Rulings
- Ruling: ledger kept in committed docs/phase1/sdd/progress.md (like Phase 0) instead of only the gitignored workspace — survives machine moves — cost: none.
- Ruling: TabPFN's own random_state stays the module constant SEED (only Rocket kernels vary by seed) — avoids changing tabpfn_arms for a reference arm — cost if wrong: RocketPFN seed spread slightly understated; disclosed in the verdict report.
- Ruling: meanvar arm added after the novelty check (user approved 2026-11-23).

## Progress
