# Experiment summary (compact)

Decision-oriented view: `EXPERIMENT_MAP.md`. Accuracy = held-out 30% of TRAIN (exploratory).

| Experiment | Spec | Status | Key records | Outcome / next decision |
|---|---|---|---|---|
| phase0 harness | `docs/superpowers/specs/2026-11-20-phase0-harness-design.md` | done | runlog kinds memtime/smoke/availability | harness works; no accuracy by design |
| phase1a signal check | `docs/superpowers/specs/*signal*` [NEEDS INPUT: exact file] | done, S1 FAIL | 288 runs, kind `signal`; `reports/signal/verdict.md` (commit 9d6a3fd) | decomposition dropped |
| phase1-pilot | `experiments/specs/phase1-pilot.md` | done | kind `pilot`, runs commit 16d2e27; `reports/pilot/` | FMs behind baselines on average |
| phase1-signal2 E1/E2/E3 | `experiments/specs/phase1-signal2.md` | done; gates E1 FAIL, E2 FAIL, E3 PASS | kind `signal2`, runs cfe6c88; `reports/signal2/summary.md` | workshop paper (user, 2026-11-25) |
| E1b | addendum E1b | done | runs 7eef9d6 | oracle grid complete at 5/class + chronos |
| E1c | addendum E1c | done | runs 45a5ca9; assets fa1e74e | full-data oracle on 100% pool |
| E2b | addendum E2b | done (incl. recovery) | runs `2d1a2d2`, `57c9754` | 800+160 cells ok; 33 unishape cells recovered via `--retry-failed` (exact recipe); every reported arm now 3 seeds |
| E2c | addendum E2c | done | runs `57c9754`; assets `a989831` | ft_tabpfn seed-0 gap closed (80 full rerun + 80 derived); old E2 seed-0 records superseded, listed in provenance |
| paper assets | `scripts/paper/make_assets.py` | done post-E2b/E2c | `paper/generated/` @ `a989831` | `--strict` exit 0; no missing paper cell |
| paper fact-check r2 | `experiments/specs/next-04-paper-factcheck.prompt.md` | done | `experiments/reviews/paper_r2.md` | 58 facts, 3 wrong, 14 items (3 major); main.tex edits pending user |
| prereg draft | `experiments/specs/phase1-prereg-draft.md` | draft | — | user decisions open |

Per-run ledger: `experiments/results.jsonl` (pilot and signal2 runs; schema `run_id, exp_id, timestamp,
gpu, models{impl,review}, params, metrics, duration_sec, status, notes`). Phase 0 and the signal check
predate this ledger; their records are only in `runs/runlog.jsonl`.
