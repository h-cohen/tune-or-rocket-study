# Spec: phase1-signal2 — early signal experiments E1–E3

Status: approved by the user 2026-11-25 (thresholds and UniShape use). Exploratory. Gates below are
fixed before any E1–E3 number exists and must not be changed after.

## Purpose
Answer three reviewer pushbacks on the Phase 1 pilot cheaply before any confirmatory study:
P1 undertrained foundation models (E1), P3 weak model choice (E2), P2 novelty (E3).

## Common setting (identical to `experiments/specs/phase1-pilot.md` unless stated)
- Datasets: the 20 pilot datasets, `splits/pilot/` unchanged. Budgets `per_class_5`, `fraction_1.0`.
- Score: accuracy on the held-out 30% of TRAIN only. The official test split is never read.
- Reference arms: reuse the pilot's `mr_hydra` and `rocketpfn` records (same splits, same seeds);
  do not rerun them.
- Records: `kind: "signal2"`, run ids prefixed `signal2-`, written via `tor.runlog`, plus one line in
  `experiments/results.jsonl`. Cost logged as in the pilot (wall_s, peak GPU MiB, device).
- Reuse the pilot runner (`tor/signal/pilot.py`, `run_plan`, isolated runner, retries, timeouts,
  `--dry-run`, `--oom-retry`). Extend, do not fork.
- Compute caps and GPU eligibility as in CLAUDE.md (Geoffrey: 6 GPUs / 36 cores).

## E1 — tuning sensitivity
- Models: mantisv2, moment-base. Arm: full fine-tune only. Seed 0 only.
- Grid (6 configs): lr ∈ {3e-5, 1e-4, 3e-4} × epochs ∈ {E_floor, 3·E_floor}, where E_floor is the
  pilot rule min(100, max(10, ceil(500/steps_per_epoch))). Other recipe values as the pilot
  (AdamW, wd 0.01, 10% warmup then cosine to 0).
- Inner validation (fraction_1.0 only): split the training portion 80/20 stratified, seed-derived
  (format consistent with `tor/splits.py`). Train on 80%, record inner-val accuracy every epoch.
  The selected config = highest best-epoch inner-val accuracy (ties: smaller lr, then fewer epochs).
  Then retrain the selected config on the full training portion for its best epoch count and score
  on the held-out 30%: this is the **tuned** result.
- per_class_5: no inner validation (too few samples). Use the config selected at fraction_1.0 on the
  same dataset (selection uses only TRAIN-portion data, so no leakage). Also score all 6 configs.
- Also report **oracle** = best of the 6 configs on the held-out 30%. Labelled optimistic; never
  used for a gate.
- Size: 2 models × 20 datasets × (6 grid + 1 retrain) at fraction_1.0 + 6 at per_class_5 ≈ 520 cells.

## E2 — stronger models
- Models: MOMENT-large (public checkpoint; slug confirmed by the implementer from the hub) and
  UniShape (research use only, user ruling 2026-11-25; never copy UniShape source into this repo;
  load via its published package or checkpoint only). If either cannot be loaded within the
  `FMAdapter` interface, record `missing: <reason>` and continue with the other.
- Arms: probe, full fine-tune with the pilot recipe, full fine-tune with each model's E1-style
  selected config (inner-val selection as E1, 6-config grid). Seed 0.
- Both budgets, 20 datasets.

## E3 — random-weights control
- Models: mantisv2, moment-base, chronos-bolt-base (+ E2 models if loaded).
- New arm `probe_random`: identical architecture, all weights re-initialised with the model's own
  init functions under a seed derived from the cell seed, frozen; same probe as the pilot `probe` arm.
- Seeds 0, 1, 2. Both budgets. 20 datasets.
- Sanity: random-init embeddings must be finite and non-constant (assert per batch).

## Gates (fixed now)
- **E1 signal:** for mantisv2 at fraction_1.0, tuned mean Δ vs best-free ≥ −0.011 (half the pilot
  gap of −0.022 vs RocketPFN), AND tuned beats best-free (> +0.01) on ≥ 8 of 20 datasets.
  Best-free = max(mr_hydra, rocketpfn) per dataset, pilot records, seed-0 values.
- **E2 signal:** any E2 model's tuned or pilot-recipe full fine-tune has mean Δ vs rocketpfn ≥ −0.005
  at either budget.
- **E3 signal:** pretrained-minus-random probe gap differs between models by ≥ 0.05 (mean over
  datasets), OR random-init probe is within 0.02 of mr_hydra on mean.
- Decision: E1 or E2 signal → "when does fine-tuning catch up" paper; E3 only → "what pretraining buys"
  analysis paper; none → workshop or stop.

## Acceptance
- Dry run (largest-pool dataset, seed 0, all E1–E3 cells incl. selection/retrain) passes with 0 errors
  before any full launch.
- Report `reports/signal2/summary.md`: per-arm mean Δ tables, W/T/L (±0.01), the three gate verdicts
  computed mechanically, cost per arm. No interpretation in the report.
- Fast tests pass; new tests cover: inner-split determinism and disjointness from held-out 30%,
  config selection tie-breaks, random re-init changes weights and is seed-deterministic.

## Addendum 2026-11-26 — E1b: complete the tuning sweep (user ruling)
Added after the gates were computed; exploratory; does not change any gate verdict.
- Purpose: the oracle bound ("best of 6 configs on the held-out 30%") must cover all five models at
  both budgets.
- Existing coverage: mantisv2, moment-base (E1, both budgets); moment-large, unishape (E2 grid,
  fraction_1.0 only).
- New cells: chronos-bolt-base grid at both budgets; moment-large and unishape grid at per_class_5.
  Same 6 configs, same recipe, seed 0, same 20 datasets, `kind: "signal2"`, `--only E1b`.
- No inner-validation selection or retrain for E1b (the validation-based rule failed for lack of data;
  see `experiments/reviews/phase1-signal2_diag1.md`). The oracle is reported as an upper bound only.
- OOM: use the accumulation recovery (`--oom-retry-accum`); no cell may be left missing.

## Addendum 2026-11-27 — E1c: full-data grid on 100% of the training pool
Exploratory; does not change any gate verdict.
- Finding (`experiments/reviews/paper-assets_fix3.md`, fix4 report): E1/E2 grid cells at fraction_1.0
  trained on the inner 80% split, so their oracle is not an upper bound on full-data tuning.
- New cells: mantisv2, moment-base, moment-large, unishape grid at fraction_1.0, 6 configs, seed 0,
  20 datasets, trained on 100% of the 70% pool (no inner split), scored on the held-out 30%.
  `kind: "signal2"`, `--only E1c`. Chronos-bolt-base full-data grid (E1b) already trains on 100%.
- The paper's oracle at fraction_1.0 uses E1c (+E1b for chronos-bolt) only; the 80% grid cells are not
  used for the oracle. Accumulation OOM recovery applies; no cell may be missing.

## Addendum 2026-11-27 — E2b: complete arms and seeds for MOMENT-large and UniShape
Exploratory; for the paper's completeness (review `experiments/reviews/paper_r1.md` items 3-4).
- New cells for moment-large and unishape, both budgets, 20 datasets, pilot recipe and pilot cell
  semantics (`tor/signal/pilot.py` run_cell): arms head, lora, full (+ derived ft_tabpfn) for seeds
  0, 1, 2, and probe for seeds 1, 2. Reuse existing seed-0 probe/full records where the config is
  identical; never rerun an existing ok cell.
- After E2b every arm of every model in the paper has 3 seeds. The oracle grid stays seed 0 (selection
  over 6 configs on one seed biases the oracle upward, i.e. in the foundation models' favour; stated
  in the paper).
- `kind: "signal2"`, `--only E2b`. Accumulation OOM recovery applies; no cell may be missing.

## Addendum 2026-11-30 — E2c: ft_tabpfn seed-0 recovery (user authorization 2026-11-30)
Exploratory; closes the one known E2b gap: the derived `ft_tabpfn` seed-0 cells for moment-large and
unishape are missing because the older E2 full seed-0 run did not persist fine-tuned weights, and
`ft_tabpfn` is derived from the persisted `full` weights (no post-hoc derivation).
- Rerun the full fine-tune seed 0 for moment-large and unishape, both budgets, 20 datasets (80 full
  primary cells), with the identical recipe and config as E2b's `full` cells (pilot cell semantics,
  `tor/signal/pilot.py` run_cell), so the derived `ft_tabpfn` seed-0 cells (80) are produced exactly as
  for seeds 1-2.
- By the `_config_key` latest-record rule, the new full seed-0 record supersedes the older E2 full
  seed-0 record; the supersession must be listed in `paper/generated/provenance.md` (generated, never
  hand-typed). No other arm changes: probe, head, lora, grid and tuned cells are not rerun.
- After E2c every arm of every model in the paper has 3 seeds, including derived `ft_tabpfn` for
  moment-large and unishape; `make_assets.py --strict` must exit 0.
- `kind: "signal2"`, `--only E2c`. Accumulation OOM recovery applies; every invocation carries
  `--only E2c`; no cell may be missing.
