# Phase 1 Pilot Task 1 Implementation Report

## Scope

Implemented Task 1 only: added the pilot recipe and an opt-in warmup-cosine schedule while preserving
the default constant schedule used by existing signal training.

## Files changed

- `tor/models/base.py` — added `Recipe.schedule`, defaulting to `"constant"`.
- `tor/train.py` — added warmup-cosine scheduling and per-optimizer-step learning-rate recording in
  `TrainResult.lrs`.
- `tor/signal/recipe.py` — added pilot learning-rate/weight-decay/warmup/epoch constants and
  `pilot_recipe`.
- `tests/test_pilot_recipe.py` — added recipe, epoch-count, warmup-cosine trace, and constant-schedule
  coverage.

## TDD and tests

- Wrote the tests before implementation and ran
  `TOR_CACHE=/mnt5/home/hadar/tor-cache /mnt5/home/hadar/envs/tor/bin/python -m pytest tests/test_pilot_recipe.py -v`.
  It failed during collection as expected because `tor.signal.recipe` did not yet exist.
- Ran the focused command:
  `TOR_CACHE=/mnt5/home/hadar/tor-cache /mnt5/home/hadar/envs/tor/bin/python -m pytest tests/test_pilot_recipe.py tests/test_train.py tests/test_signal_run.py -m "not slow and not network" -v`
  — **23 passed**.
- Ran the full fast suite:
  `TOR_CACHE=/mnt5/home/hadar/tor-cache /mnt5/home/hadar/envs/tor/bin/python -m pytest -m "not slow and not network"`
  — **190 passed, 82 deselected**, with 21 warnings (dependency/runtime warnings; no failures).
- `git diff --check` completed with no output.

## Commits

- `49f4808` — `docs: pilot experiment spec; CLAUDE.md branch rule` (the two requested prose files only).
- `a0e0b3a` — `feat: warmup-cosine schedule and pilot recipe`.

## Deviations and preserved work

No Task 1 implementation deviation. A subsequent unrelated working-tree change to `CLAUDE.md` and
the untracked `experiments/setup/discovery_report.md` were left untouched and are not included in
the Task 1 commit.
