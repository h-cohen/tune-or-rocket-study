# Task 3 implementation report — phase1 pilot cell runner

## Outcome

Implemented Task 3's cell runner and tests. No pilot cells were launched.

## Files changed

- `tor/signal/pilot.py` — pilot constants, config builder, lazy adapter factory, split/data and
  shape validation, fine-tuning/probe/free-arm cell execution, `ft_tabpfn` handling, and
  `split_ft_tabpfn`.
- `tor/runlog.py` — added `"pilot"` to accepted run-record kinds.
- `tests/test_pilot_run.py` — six fast tests using fake adapters, fake training, and fake TabPFN.
- `tests/test_signal_split.py` — verifies the default rule text equals the signal rule text
  exactly, while n=20 says `stop at 20`.
- `tor/signal/split.py`, `splits/pilot/datasets.json`, and
  `docs/phase1/sdd/progress.md` — Task 3 step 0 changes, recorded in the separate first commit.

For Task 3 step 0, `git diff --stat -- splits/pilot` showed only
`splits/pilot/datasets.json` changed; the per-dataset pilot JSON files were untouched.
`git diff -- splits/signal` was empty. The default n=6 rule text is tested against the
existing signal metadata rule.

## Test summary

- TDD red phase: all six new tests failed because `tor.signal.pilot` did not yet exist.
- Focused final tests: 13 passed (`test_pilot_run.py` and `test_signal_split.py`).
- Full fast suite, `TOR_CACHE=/mnt5/home/hadar/tor-cache
  /mnt5/home/hadar/envs/tor/bin/python -m pytest -m "not slow and not network"`:
  **198 passed, 82 deselected, 21 warnings**.
- Warnings were existing aeon/NumPy and PyTorch padding warnings, plus PyTorch's NVML
  initialization warning. Tests used CPU and fakes; no model weights or network access.

## `ft_tabpfn` production

`ft_tabpfn` is not independently runnable as a cell. A successful `full` cell first completes
fine-tuning and scores the classifier. It then points the adapter embedding path at the
classifier's fine-tuned backbone, embeds support and held-out rows through the shared signal
`_embed` helper, fits local TabPFN v2.5 through the same classifier factory used by RocketPFN,
and predicts the held-out rows. The nested `extra["ft_tabpfn"]` contains status, accuracy,
wall time, and an error if needed. `split_ft_tabpfn` emits the separate `ft_tabpfn` record only
for an `ok` full record with a nested result; its cost contains only `wall_s`. If full training
fails or diverges, no `ft_tabpfn` record is emitted. Nested TabPFN failures are recorded with
their own non-ok status and do not erase the full result.

The class limit is applied to RocketPFN before execution and to the nested TabPFN evaluation;
the full FM arm itself still trains and scores.

## Adapter input sizing

For all three adapters, `seq_len` is taken from
`adapter.preprocess(X_support).shape[-1]` and passed to `classifier`; support and held-out
preprocessed shapes are checked at the boundary. Batch size comes from
`adapter.default_recipe().batch_size`. The pilot recipe receives the support-row count and that
batch size to compute the epoch count and recipe. The implementation does not hard-code an
adapter-specific sequence length or batch size.

## Integrity and deviations

- Labels are mapped by `np.searchsorted(classes, y)` and support indices are drawn with the
  same `support_draw(y[pool], budget, seed, dataset)` call as `tor/signal/run.py::run_cell`.
- Only `load_train` and frozen `splits/pilot/` indices are used; the official test split is not
  read. The first epoch loss is recorded as `extra["initial_loss"]`.
- No GPU, real-data training, model weights, secrets, or TabPFN checkpoint were used. No
  `experiments/results.jsonl` or runlog entries were produced because this was implementation
  and fake-test work only.
- Task 4's driver/CLI and dry-run orchestration were not implemented, as instructed.
- No independent reviewer was dispatched, per the explicit no-subagents instruction. This
  implementation report is not a review verdict.
- No other spec deviations.

## Commits

- `728b2a1` — `fix: pilot rule text states n; ledger task 2`
- `0a4712c` — `feat: pilot cell runner`
