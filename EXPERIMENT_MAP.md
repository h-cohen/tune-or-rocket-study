# Experiment map

Run records: `runs/runlog.jsonl` (authoritative) and `experiments/results.jsonl` (one line per run,
`exp_id` field). Accuracy everywhere below = held-out 30% of TRAIN (exploratory), never official test.

| ID | Question/decision | Status | Records / spec | Key result | Next/stop |
|---|---|---|---|---|---|
| P0 `phase0` | Can the harness run every FM/mode at the target shapes? Cost? (no accuracy) | done | runlog kinds memtime/smoke/availability; `reports/phase0/`; `docs/phase0/` | All pilot FMs ok in every mode on an 11 GB 2080 Ti at the FITS shape | stop |
| S `phase1a signal` | Does a weight-statistics decomposition of pretraining benefit show signal? | done (FAIL) | 288 runs, kind `signal`; `reports/signal/verdict.md` | S1 fails (pretraining gain 0.0858 at 100% < 2x seed-spread bar); RocketPFN >= mantisv2 on 6/6 at 100% | decomposition dropped (2026-11-24) |
| PILOT `phase1-pilot` | Fine-tuned FMs vs RocketPFN/MR-Hydra across 2 budgets, with cost | done | 2400 ok records + 1 superseded error, kind `pilot`; spec `experiments/specs/phase1-pilot.md`; `reports/pilot/summary.md`, `wins.md` | Every FM arm behind on average; best-of-9 FM vs best free W/T/L 4/4/12 (5/class), 5/5/10 (full) [superseded definition, see PAPER_EVIDENCE] | led to signal2 |
| E1 `phase1-signal2` | Does tuning (lr x length) close the gap? (mantisv2, moment-base) | done, gate FAIL | kind `signal2`, spec `phase1-signal2.md`; `reports/signal2/summary.md` | Tuned (inner-val selection) mean Δ −0.0805 vs gate −0.011; selection was noise (diag1) | gate fixed; superseded as evidence by oracle (E1b/E1c) |
| E2 `phase1-signal2` | Do stronger FMs (MOMENT-large, UniShape) close the gap? | done, gate FAIL | same | best mean Δ vs RocketPFN −0.0628 (gate −0.005) | E2b completes arms/seeds |
| E3 `phase1-signal2` | Pretrained vs random frozen weights (probe) | done, gate PASS | same | gain spread 0.135 across models; random probe − MR-Hydra −0.124 | headline of the paper's pretraining section |
| E1b | Complete oracle grid: chronos-bolt (both budgets), MOMENT-large & UniShape (5/class) | done | spec addendum E1b; runs `7eef9d6` | all 480 cells ok after exact OOM recovery | stop |
| E1c | Full-data grid on 100% of pool (mantisv2, moment-base, MOMENT-large, UniShape) | done | addendum E1c; runs `45a5ca9`, assets `fa1e74e` | oracle trails best baseline for all 5 FMs; full-data CIs exclude 0 | stop |
| OOM-R | Recover OOM cells with exact recipe | done | `--oom-retry`, `--oom-retry-accum` (k<=64); reviews r3–r5 | `make_assets --strict` exit 0: no missing paper cell | stop |
| E2b | MOMENT-large & UniShape: head/LoRA/full(+ft_tabpfn) seeds 0–2, probe seeds 1–2 | done (incl. recovery) | addendum E2b; runs `2d1a2d2`, `57c9754`; reviews r7, `phase1-signal2_r8.md` | 800 primary + 160 derived cells ok; chain "ok" was misleading (exit codes treat oom as done); 33 unishape cells recovered via `--only E2b --retry-failed` (exact recipe) | stop |
| E2c | Close the ft_tabpfn seed-0 gap (moment-large, unishape): rerun full seed-0, derive ft_tabpfn | done | addendum E2c (`6e5cdfc`); runs `57c9754`; assets `a989831` | 80/80 full seed-0 + 80/80 derived ok; old E2 seed-0 records superseded (latest-record rule), listed in generated provenance | stop |
| PAPER | 4-page workshop paper | draft v4 committed; fact-check r2 done | `paper/`, reviews `experiments/reviews/paper_r1.md`, `paper_r2.md` | 58 facts checked, 3 wrong (CD sentence stale after E2c; seeds wording; sweep wording); 14 review items (3 major) | main.tex edits need user authorization |
| PREREG | Confirmatory TMLR study | draft only, not frozen | `experiments/specs/phase1-prereg-draft.md` | open decisions: margin δ, dataset set, framing, models | user decision |

## Dependencies / sequencing
S -> PILOT -> {E1,E2,E3} (gates) -> E1b -> E1c -> E2b -> E2c -> PAPER assets `--strict` (exit 0) -> paper fact-check r2.
PREREG independent of PAPER; needs user decisions.

## Stop rules / remaining uncertainty
Gates in `phase1-signal2.md` are fixed and must not change. E2b/E2c arm/seed completeness is DONE
(all reported arms 3 seeds for all 5 models; `--strict` exit 0). Remaining: 20 datasets limit power;
oracle is single-seed; `paper/main.tex` not yet updated to the post-E2b/E2c numbers (r2 findings).
