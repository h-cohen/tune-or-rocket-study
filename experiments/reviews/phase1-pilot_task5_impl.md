# Task 5 implementation report — Pilot report

## Outcome

Implemented the synthetic-run-log report pipeline and tests. The report de-duplicates pilot cells
with the last `ok` record winning regardless of checkpoint setting; otherwise it uses the last
record. It summarizes counts, per-dataset accuracy, comparisons against RocketPFN and MR-Hydra
(using pooled seed SD with `ddof=1`), costs, and initial-loss sanity by model and fine-tuning mode.
The sanity section lists failing cell keys and is descriptive only; it issues no threshold verdict.

## Files

- `docs/phase1/sdd/progress.md` — recorded Task 4 completion as requested.
- `tor/signal/pilot_report.py` — added run-log loading/de-duplication, summary calculations,
  Markdown rendering, cells CSV output, and CLI.
- `tests/test_pilot_report.py` — added synthetic-log tests for retry de-duplication, hand-computed
  comparison statistics, missing-cost and single-seed SD formatting, and initial-loss sanity.
- `experiments/reviews/phase1-pilot_task5_impl.md` — this implementation report.

## Tests

- Focused: `TOR_CACHE=/mnt5/home/hadar/tor-cache /mnt5/home/hadar/envs/tor/bin/python -m pytest tests/test_pilot_report.py -v`
  — **4 passed**.
- Fast suite: `TOR_CACHE=/mnt5/home/hadar/tor-cache /mnt5/home/hadar/envs/tor/bin/python -m pytest -m "not slow and not network"`
  — **212 passed, 82 deselected**, 21 warnings, in 255.39 seconds.
- TDD red phase: the new test module initially failed collection because
  `tor.signal.pilot_report` did not yet exist, as expected. During focused verification, a strict
  float equality assertion was changed to `math.isclose` after observing normal floating-point
  rounding; the hand-computed expected values were retained.
- `git diff --check` passed before the implementation commit.

## Commits

- `c6765bb` — `docs: ledger task 4`
- `9a1ddc3` — `feat: pilot report`

## CLI usage

`TOR_CACHE=/mnt5/home/hadar/tor-cache /mnt5/home/hadar/envs/tor/bin/python -m tor.signal.pilot_report --runlog <synthetic-runlog.jsonl> --out-dir <output-directory>`

The CLI defaults to the configured run log and `reports/pilot/`. It was not run for this task;
the report was tested using synthetic run logs only.

## Constraints and deviations

- No real `runs/runlog.jsonl` was read, no `reports/pilot/` files were created, and no GPU jobs were
  launched.
- No secrets file was read; no secrets were printed, logged, or committed.
- No sub-agents were dispatched.
- No deviations from the requested scope.

## Fix round 1

- Added synthetic-log regression tests for checkpoint retries superseded by non-checkpoint success,
  retries across free arms, linked full/ft_tabpfn wall-time accounting, and missing links.
- Retry count now includes every pilot record with `grad_ckpt=True`; the report also counts the
  unique retry keys that ended ok.
- Linked `ft_tabpfn` time is subtracted from the inclusive full-arm time. Unlinked `ft_tabpfn`
  costs are marked `missing: unlinked` without adjusting full-arm time.
- Focused pilot report tests: **7 passed**.
- Fast suite: **215 passed, 82 deselected, 21 warnings** in 515.29 seconds.
