# Experiment spec: phase1-pilot

Design: `docs/superpowers/specs/2026-11-24-phase1-pilot-design.md` (approved).
Plan: `docs/superpowers/plans/2026-11-24-phase1-pilot.md` (approved, 6 tasks). Where this spec and the
plan differ, this spec wins; record the ruling in `docs/phase1/sdd/progress.md`.

## Hypothesis (exploratory, not tested here)
The pilot does not test a hypothesis. It measures the inputs a preregistration needs:
- per (model, arm, budget), the difference to RocketPFN per dataset, its mean and across-dataset SD;
- the mean seed SD;
- measured cost per arm.
Working expectation (pilot only, not a claim): fine-tuned FMs do not beat RocketPFN at 100% labels.

## Algorithm
For each dataset d (≤ 20, chosen by the frozen signal rule, `splits/pilot/`), budget b in
{per_class_5, fraction_1.0}, seed s in {0, 1, 2}:
1. Support rows S = pool[support_draw(y[pool], b, draw=s, d)]; held-out rows H (30% of TRAIN, frozen).
   Labels are mapped with `np.searchsorted(classes, y)`.
2. For each model m in {mantisv2, moment-base, chronos-bolt-base}:
   - `head`, `lora`, `full`: from the pretrained checkpoint. `scratch`: the adapter's seeded scratch
     init, never loading weights.
   - All four use one recipe:
     - AdamW, weight decay 0.01.
     - lr: head 1e-3, lora 5e-4, full/scratch 1e-4.
     - Schedule: linear warmup over the first 10% of the T = E × steps_per_epoch steps, then cosine to
       0: lr(t) = lr0 · t/W for t ≤ W, lr0 · 0.5 · (1 + cos(π (t − W)/(T − W))) after,
       with W = max(1, floor(0.1 T)).
     - Epochs: E = min(100, max(10, ceil(500 / steps_per_epoch))), with
       steps_per_epoch = ceil(|S| / batch_size) and batch_size the adapter default.
     - The last epoch is kept.
   - `probe`: frozen pretrained embedding, then StandardScaler and LogisticRegression(max_iter=1000).
   - `ft_tabpfn`: inside the `full` cell, the fine-tuned backbone's embedding is fed to local TabPFN
     v2.5. It is written as its own record, and only when `full` is ok.
3. Model-free arms: `rocketpfn` (local TabPFN v2.5) and `mr_hydra` (ridge), with seed s.
4. Accuracy = mean(pred == y) on H.

## Inputs / outputs
- Inputs: UCR TRAIN split via `tor.data.load_train` only; `splits/pilot/*.json`.
- Output: one `RunRecord` per cell in `runs/runlog.jsonl`, kind `"pilot"`.
  - Config keys: model, dataset, budget, arm, seed, grad_ckpt, heldout_frac. Free arms have model "none".
  - extra: accuracy, recipe (lr, wd, warmup, schedule, batch_size, epochs), losses, n_train,
    n_heldout, n_classes, support_draw.
  - cost: from `tor.cost.measure`.
- Report: `reports/pilot/summary.md` and `reports/pilot/cells.csv`.
- Logging protocol: each run also appends a line to `experiments/results.jsonl` (CLAUDE.md §7),
  referencing the runlog run_id.

## Parameters
- Seeds 0, 1, 2.
- Timeout 7200 s per cell; retry pass at 21600 s.
- OOM: one retry with grad_ckpt=True.
- Cap: TOR_MAX_GPUS=6, TOR_MAX_CORES=36, one GPU per run.
- Every parameter is reachable through a CLI flag or a module constant named in the plan.

## Sanity values
- Initial training loss ≈ ln(n_classes), within a factor of 1.5.
- Accuracy is in [0, 1].
- For 10 support rows and batch 128, E = 100. For |S| = 6249 and batch 16, E = 10.
- The lr after the last step is below 1% of lr0. The lr at t = W equals lr0.
- The signal splits of the 6 signal datasets are byte-identical in `splits/pilot/`.
- Every config with model "none" is either rocketpfn or mr_hydra.

## Acceptance criteria
- Fast tests pass: `pytest -m "not slow and not network"`, including the new pilot tests listed in the
  plan's Tasks 1–5, and the existing signal tests unchanged.
- `--dry-run` passes before the full launch: largest-pool dataset, seed 0, every model and arm, both budgets.
- A reviewer finds no blocker. In particular:
  - no read of an official test split;
  - no held-out row in training;
  - every RNG is seeded.
- The full run is launched only after the user has seen the dry-run cost.
