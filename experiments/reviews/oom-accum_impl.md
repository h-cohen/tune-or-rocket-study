# signal2 second OOM recovery (`--oom-retry-accum`) — implementation report

Date: 2026-11-26. Implementer: opencode-go/deepseek-v4.1-flash (branch `phase1-pilot`).
Problem (from `experiments/reviews/phase1-signal2_diag1.md`): 12 signal2 UniShape cells stay
`oom` after the single grad-checkpoint retry (6 grid fraction_1.0, 2 full, 4 tuned; datasets
HandOutlines, MixedShapesRegularTrain, SemgHandGenderCh2, SemgHandSubjectCh2,
UWaveGestureLibraryAll).

## What changed

**`tor/train.py`**
- New `accum_steps` / `micro_batch` arguments on `train_epochs` (defaults `1` / `None`).
- New helper `_batch_backward(model, X, y, loss_fn, micro)`: backwards one logical batch in
  chunks of `micro` rows, weighting each chunk loss by `chunk_size / batch_size`, so the
  accumulated gradient equals the gradient of the full-batch mean loss.
- The epoch loop still iterates the **logical** batches of `recipe.batch_size` and calls
  `opt.step()` / `sched.step()` once per logical batch. Effective batch size, optimizer-step
  count and lr schedule are therefore unchanged. With the defaults the code path is the
  historical one (single chunk, plain `loss.backward()`), so existing results are unaffected.
- Validation: `accum_steps >= 1`, `micro_batch >= 1`.

**`tor/signal/signal2.py`**
- `run_cell(..., oom_accum=None)`: `oom_accum={"k": k}` is the second recovery. It records
  `extra["oom_accum"] = {"k", "grad_ckpt": True, ...}` before training (so a repeated OOM
  escalates instead of restarting at k=2), switches grad checkpointing on at model build, and
  shrinks the eval/embedding batch as well as the training micro-batch.
- `_accum_batches(oom_accum, batch_size, total_batch=EVAL_BATCH)` → `(k, micro_batch, eval_batch)`:
  `micro = max(1, batch_size // k)`, `eval = max(1, EVAL_BATCH // k)`, `(1, None, EVAL_BATCH)`
  when the recovery is off.
- `_train_and_score` passes `accum_steps=k, micro_batch=...` to `train_epochs`, builds the
  classifier with `grad_ckpt = cfg["grad_ckpt"] or oom_accum is not None`, and records in
  `extra["oom_accum"]`: `k`, `batch_size` (effective, unchanged), `micro_batch`, `eval_batch`,
  `grad_ckpt`. `extra["recipe"]` is unchanged (same lr/wd/warmup/schedule/batch_size/epochs).
- Inference/embedding chunking: `_predict` and `_embed` (`tor/signal/run.py`) take a `batch`
  argument (default `EVAL_BATCH`); `_inner_accuracy`, `_embed_checked` and `pilot._run_probe`
  take the same argument. The recovery passes `EVAL_BATCH // k`, covering an OOM in the
  held-out scoring, inner-validation scoring, E2 probe embeddings and E3 `probe_random`
  embeddings as well as in training.
- `oom_accum_retry_cells(runlog)`: groups signal2 records by `_config_key` (grad_ckpt ignored),
  keeps the latest record per cell, and returns `{"config": <unchanged config>, "ks": [...]}`
  only for cells whose latest record is `oom`. Factors already tried are skipped using the
  failed attempt's `extra.oom_accum.k`. The config is **not** modified: no `grad_ckpt` flip, no
  k/micro-batch fields, so the recovery record has the same `config_hash` as the cell it
  supersedes (it wins by being appended later, like the existing retry).
- `run_oom_accum(tasks, runner_for_k, runlog, jobs, ...)`: per cell, runs k = 2, then 4, then 8
  and stops at the first non-`oom` record; every attempt is appended to the runlog and
  mirrored to `experiments/results.jsonl`.
- CLI: new `--oom-retry-accum` (mutually exclusive with `--dry-run`/`--oom-retry`). Runners are
  built with `functools.partial(run_cell, oom_accum={"k": k})` so each cell is still executed
  in an isolated spawn child with the same GPU lease and timeout behaviour.

**`tor/signal/pilot.py` / `tor/signal/run.py`**
- `_run_probe(..., batch=EVAL_BATCH)` and `_embed(..., batch=EVAL_BATCH)` so probe-arm
  embeddings can be chunked; defaults preserve every existing call site.

No change to phase guards, splits, seeds, class mapping, selection logic, or reported numbers.
Official test splits are still never read.

## Tests (TDD)

Added to `tests/test_train.py`:
- `test_accumulated_gradient_matches_full_batch`: gradient accumulated over k=4 micro-batches
  equals the full-batch gradient on a tiny CPU model (max abs diff < 1e-5).
- `test_accumulated_gradient_matches_full_batch_with_uneven_tail`: same with chunks 4/4/2.
- `test_accumulation_keeps_optimizer_steps_and_schedule`: same number of optimizer steps
  (`len(lrs)`) and the identical lr at every step as the plain run; losses/parameters match
  within 1e-5.
- `test_accumulation_defaults_reproduce_the_plain_path`: defaults are bit-identical to the
  historical path.
- `test_accumulation_rejects_invalid_factors`.

Added to `tests/test_signal2_run.py`:
- `test_oom_accum_cell_keeps_config_and_uses_micro_batches`: same config and `config_hash`,
  `extra.oom_accum` = k/batch_size/micro_batch/eval_batch/grad_ckpt, grad checkpointing on,
  `train_epochs` receives `accum_steps=2, micro_batch=64` with `recipe.batch_size=128`, epoch
  count still `floor_epochs(n, 128)`.
- `test_oom_accum_batches_shrink_training_and_eval_batches`: k=2/4/8 → micro 256/128/64 and
  eval 128/64/32 for a 512/256 batch pair; k<2 rejected.
- `test_oom_accum_retry_cells_only_latest_oom`: healed cells, ok cells, non-signal2 records and
  exhausted-k cells are not selected; a cell whose grad_ckpt retry also OOMed is selected once
  with its latest config; factors already tried are removed.
- `test_run_oom_accum_escalates_until_success_and_keeps_key`: k = 2, 4 then stop; every attempt
  keeps the cell's config hash and is appended.
- `test_main_oom_retry_accum_reruns_latest_oom_cells`: the CLI path runs the latest-OOM cell at
  k=2 and mirrors one result line with the unchanged params.

Added to `tests/test_signal_run.py`:
- `test_predict_and_embed_chunk_with_the_requested_batch`: `_predict`/`_embed` honour the
  smaller eval batch (chunks 4/4/2 for 10 rows).

Fast suite: `TOR_CACHE=/mnt5/home/hadar/tor-cache python -m pytest -m "not slow and not network" -q`
→ **264 passed, 83 deselected** (no failures).

## Usage

```
python -m tor.signal.signal2 --oom-retry-accum --jobs <N>
```

Runs only cells whose latest record is `oom`, at k=2 first, escalating to 4 and 8 on repeated
OOM. Each recovery record keeps the cell's config/key; `extra.oom_accum` documents k, the
micro-batch, the eval batch and that grad checkpointing was on.

## Known limits

- A cell that still OOMs at k=8 stays `oom`; the flag then selects nothing for it (no silent
  retry loop).
- The recovery record's config is byte-identical to the superseded record, so provenance of the
  runtime overrides lives only in `extra.oom_accum` (as required by the "same key" rule).
- Only the signal2 driver gained the flag; the pilot runner is unchanged apart from the optional
  `batch` argument on `_run_probe`/`_embed`.
