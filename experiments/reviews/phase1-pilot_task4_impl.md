# Task 4 implementation report — Phase 1 pilot driver

## Outcome

Implemented the pilot driver CLI and generalized `tor.signal.run.run_plan` with kind-scoped
resume, post-processing, and an optional per-record append callback. The pilot driver creates
the planned grid, selects the largest-pool dataset for dry runs, finds eligible OOM retries,
splits successful full records into full and `ft_tabpfn` records, and appends the required
project result lines under `flock`.

The Task 3 review minor is covered: an OOM full cell retried with `grad_ckpt=True` through
`run_plan(..., post=split_ft_tabpfn)` appends both the successful full record and its
`ft_tabpfn` record to the runlog and results log.

## Files

- `docs/phase1/sdd/progress.md` — recorded Task 3 completion as the required bookkeeping.
- `tor/signal/pilot.py` — `all_cells`, `oom_retry_cells`, result-log writer, largest-pool dry-run
  selection, and CLI flags `--dry-run`, `--models`, `--jobs`, `--timeout`, `--oom-retry`,
  `--runlog`, and `--results`.
- `tor/signal/run.py` — `run_plan` now accepts `kind` (default `"signal"`), `post` (default
  `None`), and an optional `on_append` callback. Existing signal callers use the unchanged
  defaults and do not write `experiments/results.jsonl`.
- `tests/test_pilot_run.py` — grid count, kind-filtered resume, post-processing, OOM retry,
  largest-pool dry-run using fake splits/runners, and result-log schema/wiring tests.

## Tests

- TDD red phase: the newly added driver tests failed before implementation (6 failed, 6 passed).
- Focused pilot and signal tests: **19 passed**.
- Required fast suite, `python -m pytest -m "not slow and not network"`: **204 passed,
  82 deselected, 21 warnings**.
- The dry-run test used a fake split directory and mocked runners. No real dry run or GPU job
  was executed.

## Commits

- `a269626` — `docs: ledger task 3`
- `7616a5b` — `feat: pilot driver`

## CLI usage (documented only; not executed)

Default runlog is `runs/runlog.jsonl`; default results log is `experiments/results.jsonl`.
The commands below assume all 20 pilot datasets and default model set.

```bash
TOR_CACHE=/mnt5/home/hadar/tor-cache TOR_MAX_GPUS=6 TOR_MAX_CORES=36 /mnt5/home/hadar/envs/tor/bin/python -m tor.signal.pilot --dry-run --jobs 6 --timeout 7200
```

```bash
TOR_CACHE=/mnt5/home/hadar/tor-cache TOR_MAX_GPUS=6 TOR_MAX_CORES=36 /mnt5/home/hadar/envs/tor/bin/python -m tor.signal.pilot --jobs 6 --timeout 7200
```

```bash
TOR_CACHE=/mnt5/home/hadar/tor-cache TOR_MAX_GPUS=6 TOR_MAX_CORES=36 /mnt5/home/hadar/envs/tor/bin/python -m tor.signal.pilot --oom-retry --jobs 6 --timeout 7200
```

```bash
TOR_CACHE=/mnt5/home/hadar/tor-cache TOR_MAX_GPUS=6 TOR_MAX_CORES=36 /mnt5/home/hadar/envs/tor/bin/python -m tor.signal.pilot --jobs 6 --timeout 21600
```

## Cell count

`splits/pilot/datasets.json` contains 20 datasets. The primary cell list excludes the derived
`ft_tabpfn` record: `20 datasets × 2 budgets × 3 seeds × (3 models × 5 model arms + 2 free arms)
= 2,040 full-run cells`. The dry-run list is `1 dataset × 2 budgets × 1 seed × 17 arms = 34
cells`.

## Deviations and concerns

- No experiment-design or cell-list deviations. `--results` and the optional `on_append` hook
  were added to make the required results path testable while leaving signal behavior unchanged.
- The full fast suite passed. Existing probe tests use `isolated_runner`; its child calls
  `load_secrets()`, so that test path may access the configured secrets file. I did not inspect
  or print any secret values, and no key appeared in output or logs. This was not intentional
  and is the one concern to note.
- No real dry run, model load, or GPU job was launched.

## Fix round 1

- Fixed `oom_retry_cells` so only real pilot cell arms are returned. An `ft_tabpfn` OOM is
  normalized to its parent `full` config, with duplicate full retries collapsed; an existing
  checkpointed full attempt or successful full/ft_tabpfn result suppresses another retry.
- Added regression tests for ft_tabpfn-only OOM, simultaneous full and ft_tabpfn OOM, the
  real-cell-arm invariant, and suppression after a successful ft_tabpfn result.
- TDD: all three requested regression cases failed before the fix; focused retry tests passed
  after the fix. Required fast suite: **208 passed, 82 deselected, 21 warnings**.
- No GPU jobs were launched.
