# phase1-signal2 implementer report

Status: DONE_WITH_CONCERNS (see "Open concerns"; the work is complete, the concerns are for the
PI/reviewer, none blocking).

Spec: `experiments/specs/phase1-signal2.md` (approved 2026-11-25). Extends
`experiments/specs/phase1-pilot.md`. Branch `phase1-pilot`.

## Commits

| commit | content |
|---|---|
| `aba7d1b` | signal2 record kind in `tor/runlog.KINDS`; shared `floor_epochs` in `tor/signal/recipe.py` (`pilot_recipe` now calls it; pilot values unchanged) |
| `5b2cd7e` | `tor/signal/signal2.py`: E1-E3 cells, inner split, grid selection, tuned retrain, probe_random, OOM retry, results line, CLI |
| `59bb64f` | `tor/signal/signal2_report.py`: per-arm Δ/W-T-L/cost tables, oracle table, three fixed gates, E2 model status, renderer + CLI |
| `d7fbfe0` | `tests/test_signal2_run.py` (14 tests), `tests/test_signal2_report.py` (11 tests) |

## Files

New:
- `tor/signal/signal2.py` — cell runner and driver (`python -m tor.signal.signal2`).
- `tor/signal/signal2_report.py` — report (`python -m tor.signal.signal2_report`).
- `tests/test_signal2_run.py`, `tests/test_signal2_report.py`.

Modified:
- `tor/signal/recipe.py` — added `floor_epochs(n_train, batch_size)` (pilot rule); `pilot_recipe`
  uses it, returned values identical (golden values in `tests/test_pilot_recipe.py` still pass).
- `tor/runlog.py` — `"signal2"` added to `KINDS`. No other change; config-hash function untouched,
  so hashes of existing pilot/signal configs are unchanged, and no existing run-log record is
  rewritten.

Nothing is forked: signal2 imports and reuses the pilot's `PILOT_SPLIT_DIR`, `HELDOUT_FRAC`,
`_validate_data`, `_check_preprocessed`, `_run_probe`, `_largest_pool_dataset`, the pilot's
`support_draw`/split files, `tor.signal.run.run_plan`, `_predict`, `budget_key`, and the isolated
runner/retry/timeout machinery from `tor.probes.memtime`. Reference arms are the existing pilot
`mr_hydra`/`rocketpfn` records (read only, never rerun).

## How each spec item is met

**Common setting.** Pilot datasets and `splits/pilot/` unchanged; budgets `per_class_5` and
`fraction_1.0`; score = accuracy on the frozen held-out 30% of TRAIN; the test loader is never
touched. Records are `kind: "signal2"`, run ids `signal2-<dataset>-<budget>-<arm tag>-<seed>-<ms>`,
appended through `tor.runlog.append`; each record also appends one compact line to
`experiments/results.jsonl` under `exp_id="phase1-signal2"` via `flock` (`append_result`). Cost comes
from `tor.cost.measure` (`wall_s`, peak GPU MiB) and `extra.device`. Compute caps: `--jobs` is
clamped to `TOR_MAX_GPUS`, threads to `TOR_MAX_CORES / jobs`; every cell runs on its own leased GPU
in a spawned child with a per-cell timeout.

**E1 — tuning sensitivity.** Models `mantisv2`, `moment-base`; arm `full` only; seed 0.
Grid = 3 lrs (`3e-5, 1e-4, 3e-4`) x 2 relative epoch counts (`E_floor`, `3*E_floor`) with
`E_floor = floor_epochs(|S|, batch_size) = min(100, max(10, ceil(500/steps_per_epoch)))`, i.e. the
pilot rule (new shared helper). AdamW, wd 0.01, 10% warmup then cosine (the pilot `Recipe`).
- `fraction_1.0`: each grid cell trains on the inner 80% of the training portion and records inner-val
  accuracy after every epoch (`extra.inner_val_accuracy`, `best_inner_val_accuracy`, `best_epoch`);
  the inner split is a stratified 20% per class with a seed derived as
  `sha256(f"{dataset}|signal2-inner-val|0.2")[:8]` big-endian (the `tor/splits.py` string format,
  one `default_rng` per dataset, classes in sorted label order). Selection =
  highest best-epoch inner-val accuracy, ties -> smaller lr, then fewer epochs (`select_config`).
  The selected config is retrained on the full training portion for its best epoch count and scored
  on the held-out 30% (`arm: "tuned"`).
- `per_class_5`: no inner validation; the 6 configs are still trained and scored
  (`arm: "grid"`), and one retrain uses the config selected at `fraction_1.0` for the same
  dataset/model (selection uses TRAIN-portion data only).
- Oracle = best of the 6 fraction_1.0 grid cells on the held-out 30%, reported with the label
  "optimistic; never used for a gate"; it never enters a gate computation.
- Cell plan: 2 models x 20 datasets x (6 grid + 1 retrain) at `fraction_1.0` + 6 grid + 1 retrain at
  `per_class_5` = 560 cells. Deviation from the spec's "≈ 520" size line: the size line counts only
  the 6 grid cells at `per_class_5`, while the E1 text says "use the config selected at
  `fraction_1.0`", which needs one retrain there; if the PI prefers the smaller plan,
  `tuned_cells` can skip `per_class_5`.

**E2 — stronger models.** `AutonLab/MOMENT-1-large` (the repo's existing `moment-large` adapter) and
`unishape` if its pinned clone + checkpoint pass `is_available()`. Arms: `probe` (pilot probe:
StandardScaler + LogisticRegression), `full` with the pilot recipe (lr 1e-4, `E_floor`), and `tuned`
with the E1-style 6-config inner-val selection; seed 0; both budgets. The 6-config grid is run at
`fraction_1.0` (that is where selection happens); the selected config is retrained at both budgets.
A model that cannot be loaded is dropped from the plan and written to
`reports/signal2/model_status.json` as `{"available": false, "reason": ...}`; the report renders
`missing: <reason>` for it and continues with the other model.

**E3 — random-weights control.** Models `mantisv2`, `moment-base`, `chronos-bolt-base`, plus the E2
models that loaded. New arm `probe_random`: `adapter.load(("random", seed))` re-initialises the same
architecture with the adapter's own init functions under
`seed = sha256("signal2-probe-random|<cell seed>")[:8]`; weights stay frozen (embedding only) and the
probe is identical to the pilot probe. Embeddings are checked per batch: finite, and non-constant
(per-row std > 0), else the cell is an error record. Seeds 0,1,2; both budgets; 20 datasets.

**Gates (fixed, computed mechanically in `signal2_report.summarise`).**
- E1: mantisv2 `tuned` at `fraction_1.0` vs best-free = `max(mr_hydra, rocketpfn)` from pilot
  seed-0 records: mean Δ ≥ -0.011 AND > +0.01 on ≥ 8 of 20 datasets. Incomplete data (≠20 datasets,
  missing tuned or best-free value) yields `missing: <reason>`, never a verdict.
- E2: any E2 model's `tuned` or `full` mean Δ vs `rocketpfn` ≥ -0.005 at either budget.
- E3: (max - min) pretrained-minus-random probe gap across models ≥ 0.05, OR the mean
  probe_random − mr_hydra paired difference within ±0.02; fewer than 2 models with pairs → `missing:`.
Thresholds live only in `tor/signal/signal2_report.py` next to a comment naming the spec.

**Report.** `reports/signal2/summary.md` (no interpretation): counts and statuses, E2 model status,
per-arm mean Δ vs both references with across-dataset SD and W/T/L at ±0.01, E1 per-dataset gate
detail, E2 gate table, E3 gap table, the optimistic oracle table, cost per arm, and the three gate
verdicts. Missing numbers are printed as `missing: ...`; nothing is estimated.

**CLI.** `python -m tor.signal.signal2` with `--dry-run`, `--jobs`, `--timeout`, `--oom-retry`,
`--only E1|E2|E3` (repeatable), plus `--runlog`, `--results`, `--status` for tests/relocation
(mirrors `tor.signal.pilot`). `--dry-run` = largest-pool dataset, seed 0, every E1-E3 cell including
selection grids, per_class grids, retrains, probes and probe_random. `--oom-retry` re-plans the
latest uncheckpointed OOM signal2 cells with `grad_ckpt=True` (pilot-scoped logic, kind `signal2`).
`python -m tor.signal.signal2_report` writes the report.

## E2 model status (verified here)

- **MOMENT-large: `AutonLab/MOMENT-1-large`.** Confirmed through the Hub API on 2026-11-25
  (public, MIT, revision `ca58581bc7bea2ebed4e80dc0a3e4b8b609c6ecc`, 346M F32 parameters,
  `t5_config.d_model = 1024`, flan-t5-large backbone, 512 input length, patch 8). The repository
  already caches this checkpoint under `TOR_CACHE/hf`; the `moment-large` adapter loads it
  unchanged. No new download logic was added.
- **UniShape:** there is no Hugging Face repo and no PyPI package; it is published only as the GitHub
  repository `qianlima-lab/UniShape` plus the checkpoint file
  `pretrained_model_ckpt/unishape_checkpoint_finetune.pth`. The existing adapter
  (`tor/models/unishape.py`) imports their modules from a pinned clone kept in the cache
  (`TOR_CACHE/unishape/UniShape` at `78d326590ee959bd473c4b07ad6cbc13977c8625`, checkpoint sha256
  `1a908b6...65df`) without vendoring any of their source. On this host the clone, commit and
  checkpoint are present or hash-checked, `is_available()` returned `(True, "")`, so UniShape is
  included in the plan. If the clone is absent on a launch host, the plan drops it and the report
  prints `missing: <reason>`. No UniShape source was copied into this repo.

## Tests

- New: 25 tests (14 in `tests/test_signal2_run.py`, 11 in `tests/test_signal2_report.py`) covering:
  inner-split determinism plus disjointness from the held-out 30% and from the other inner part;
  selection tie-breaks (accuracy, then smaller lr, then fewer epochs, NaN/empty rejected); grid cell
  shape and 6-config count; config validation; per-epoch inner-val recording; per_class grid without
  inner validation; tuned cell using the selected lr/epochs; probe_random seed derivation and record
  fields; embedding sanity rejecting constant/non-finite; random re-init changing weights and being
  seed-deterministic (InceptionTime, no network); OOM retry scoped to `signal2`; results-line schema;
  dry-run plan of all E1-E3 cells (48 cells on the fake largest-split fixture) with tuned cells built
  from the recorded grid; gate E1/E2/E3 pass/fail/missing; W/T/L counting; renderer smoke and empty
  log.
- Full fast suite: `pytest -m "not slow and not network"` -> **244 passed, 82 deselected**
  (includes the 25 new tests; existing tests unchanged and green).

## Open concerns (for the PI / reviewer)

1. **Grid config stores `epoch_multiplier`, not absolute epochs.** `E_floor` depends on the support
   size and each adapter's batch size, so it is computed inside the child. The actual epoch count is
   recorded in `extra.epochs` and used for tie-breaks and for the retrain; `extra.recipe` shows it too.
   Consequence: cells are self-describing only after they ran, which the report handles.
2. **Two-pass planning.** Tuned cells are planned only after the six `fraction_1.0` grid cells of that
   (model, dataset) are `ok` in the run log; otherwise no tuned cell is planned and the report shows a
   missing value for it. This keeps every tuned config self-contained (`selected_lr`,
   `selected_epochs`) and resumable, at the cost of one extra plan+run pass in `main`.
3. **E2 cell count** is 12 cells per model and dataset (6 grid + 1 tuned + 1 probe + 1 full at
   `fraction_1.0`; 1 tuned + 1 probe + 1 full at `per_class_5`), i.e. 480 cells for two E2 models. The
   spec only mandates the selected-config arm at both budgets; the fraction grid is needed for the
   selection. E1's "score all 6 configs at per_class_5" is not applied to E2 (E1-only requirement).
4. **No dry run or GPU job was launched** (per instructions). The dry-run path is covered by a
   monkeypatched plan test only, so the first real dry run still has to validate model loading and
   per-cell memory on the launch host, in particular MOMENT-large full fine-tuning and UniShape
   random init.
5. **E3 probe reference for E2 models** exists only at seed 0 (E2 runs seed 0), while the three base
   models have seeds 0-2 from the pilot. Gap pairs are seed-matched, so E2 models contribute one pair
   per dataset and budget; the report's `n pairs` column makes this visible.
6. **UniShape's own recipe** (lr 1e-3, 300 epochs, constant LR) is used only by its `full` pilot-recipe
   arm through `default_recipe()`; the E1-style grid uses the signal2 lrs and epoch multiples. This
   follows the spec but means the `full` and `tuned` arms differ in schedule shape (cosine vs
   constant) as well as values.
7. `reports/signal2/model_status.json` is written on every `main` invocation (dry run included) and is
   read by the report; it is a run artifact, not a source of numbers.
