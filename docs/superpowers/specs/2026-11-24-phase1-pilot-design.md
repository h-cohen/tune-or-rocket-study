# Phase 1 pilot — design

Status: approved pending user read, 2026-11-24. Scoring split (held-out part of TRAIN) and approach 1 (extend the signal
runner) chosen by the user. Branch `phase1-pilot`.

## Intent
The paper is a controlled comparison of fine-tuned time-series FMs against RocketPFN across label
budgets, with measured cost (decisions.md, 2026-11-24). The pilot exists so the preregistration
(Phase 2) can be written with real inputs:
1. a fixed fine-tuning recipe per model and mode that runs on the hardware;
2. the seed spread and the across-dataset spread of the difference to RocketPFN, from which the
   equivalence margin and the number of main-study datasets are set;
3. measured cost per arm, so the main study is known to fit on Geoffrey.

## Goals
- Run every pilot model × arm × budget × seed on about 20 datasets, scored on the held-out 30%.
- Produce a pilot report with per-cell means and SDs, the spreads above, and measured cost.

## Non-goals and anti-goals
- No confirmatory result, no hypothesis test, no verdict. Records are `kind="pilot"`, exploratory.
- **Anti-goal:** reading any official test split. `TOR_PHASE` stays "0"; `tor.data.load_test` stays closed.
- **Anti-goal:** tuning on the held-out part. Recipes are fixed before the run; the held-out
  score never feeds back into a recipe within this phase (any recipe change after the pilot is a
  disclosed deviation and is re-piloted).
- No new models beyond the three; no UniShape; no TabPFN v3.5 here (added later as a separate arm label).

## Constraints
CLAUDE.md integrity, git and compute rules. Geoffrey cap `TOR_MAX_GPUS=6 TOR_MAX_CORES=36`, one GPU
per run, nohup launch. Every number in the report comes from `runs/runlog.jsonl`. Implementer
subagents run on Sonnet 5.5.

## Approaches
1. **Extend the signal runner (chosen).** Reuse `tor/signal/` split, support draws, references,
   cost records and resume; add a model option, the new arms and `kind=pilot`. Least new code.
2. New `tor/pilot/` package with its own driver. Cleaner separation; duplicates the driver and
   resume path.
3. Config-driven generic runner reused by the main study. Cleanest for Phase 2, biggest build, and
   fixes a design before the pilot shows what the main study needs.

## Design
- **Scoring split:** the signal check's frozen 70/30 stratified split of TRAIN, same seed rule.
- **Datasets:** `choose_datasets(meta, n=20)` with the signal rule (equal length, no missing,
  length ≥ 16, 2–10 classes, ≥ 8 per class in the pool, ShapeletSim excluded). The seeded order is
  the same, so the 6 signal datasets are expected to be the first 6 (builder checks; if not,
  the list is still the rule's output). The list is committed before any run.
- **Budgets:** 5 per class (draw index = seed) and 100% of the pool.
- **Seeds:** 0, 1, 2.
- **Models:** mantisv2, moment-base, chronos-bolt-base (adapters exist; all support head, lora,
  full, scratch).
- **Arms per model:**
  - `head`: frozen backbone, trained head;
  - `lora`: adapter's `lora_config()`;
  - `full`: full fine-tuning from the checkpoint;
  - `scratch`: same architecture, adapter's seeded scratch init, same recipe as `full`;
  - `probe`: frozen embedding + logistic regression (sklearn defaults, as in the signal check);
  - `ft_tabpfn`: embeddings of the `full` model of the same seed, fed to local TabPFN v2.5
    (answers RocketPFN with a fine-tuned feature extractor).
- **Model-free references, once per dataset/budget/seed:** `rocketpfn` (local TabPFN v2.5) and
  `mr_hydra`, as in the signal check.
- **Recipe (user decision 2026-11-24, option A): one shared rule for all three models.**
  - AdamW, weight decay 0.01, linear warmup over the first 10% of steps, then cosine decay to 0.
  - Learning rate by mode: `head` 1e-3, `lora` 5e-4, `full` and `scratch` 1e-4.
  - Length: epochs = min(100, max(10, ceil(500 / steps_per_epoch))), i.e. at least 500 optimizer
    steps and 10 epochs, at most 100 epochs. Batch size is the adapter's default, lowered only to fit
    memory (recorded).
  - Last epoch kept, at both budgets. No inner validation in the pilot; inner validation at 100% is a
    preregistration decision. Per-epoch training loss is recorded.
  - This replaces each adapter's own recipe (mantisv2's 500-epoch paper recipe included) for the pilot.
- **Failures:** an out-of-memory or timeout cell is recorded as failed with its reason. Retry once
  with gradient checkpointing (OOM) or at 21600 s (timeout); still failing = reported as
  `missing: <reason>`. No dataset swap.
- **Agent calls from the builder check (2026-11-24):**
  - `ft_tabpfn` runs inside the `full` cell, after fine-tuning, on the adapter's own pooled
    embedding of the fine-tuned backbone. It writes its own record; its cost is the TabPFN part only,
    with a pointer to the `full` record. No re-fine-tuning.
  - `head` keeps the backbone in eval mode. Preprocessing (context length, patching, padding) is the
    adapter's own.
  - Signal records are not reused. The pilot re-runs every cell as `kind=pilot`; the report and resume
    filter on that kind.
  - If `choose_datasets(meta, n=20)` returns fewer than 20, the pilot runs on what the rule returns.
  - Timeout 7200 s, retry at 21600 s, as in the signal check. No dataset-size cap. The dry run uses
    the pilot dataset with the largest pool, so it measures the worst case.
  - Peak memory for CPU arms and for shared GPUs follows `tor.cost` (None = `missing: unmeasured`).
- **Pilot report** (`reports/pilot/summary.md`, generated from the run log):
  - per dataset × budget × model × arm: mean, SD, n seeds;
  - per model × arm × budget: Δ to RocketPFN per dataset, its mean, its across-dataset SD, and the
    mean seed SD (inputs for margin and power; no margin is chosen here);
  - cost per arm (GPU-hours, CPU core-hours, peak memory) and the total;
  - counts of ok / failed / missing cells.
- **Cost:** measured by one dry run (one dataset, seed 0, every model and arm, both budgets) and
  reported to the user before the full launch. Not estimated.

## Left to the builder
- How `--model` and the new arms are threaded through `tor/signal/run.py`; splitting the arm list
  into model-dependent and model-free arms.
- How `ft_tabpfn` reuses the `full` cell's weights (save the fine-tuned head-less backbone per cell,
  or re-fine-tune inside the cell). Must be the same seed and recipe.
- The record key for the new dimension (`model`) and de-duplication, following verdict.py's
  "last ok wins".
- Report module layout (e.g. `tor/signal/pilot_report.py`).
