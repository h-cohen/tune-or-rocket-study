# Task 2 implementation report: pilot dataset list and splits

## Files changed

- `tor/signal/split.py`
  - Added `n=6` to `write_all` and forwarded it to the existing dataset-selection rule.
  - Added CLI flags `--n` (default 6) and `--out` (default `OUT_DIR`, the existing `splits/signal` location).
  - Kept the existing default writer behavior and did not modify `splits/signal/`.
- `tests/test_signal_split.py`
  - Added coverage for first-n ordering, byte-identical shared split JSON, and the default six-dataset behavior.
- `splits/pilot/`
  - Generated `datasets.json` and the 20 selected dataset split JSON files using the real metadata and TRAIN loader.

## Tests

- TDD RED: the new `n=20` call failed because `write_all` did not yet accept `n`. An initial default-call check also exposed that `choose_datasets` had captured the original loader as a default argument; the writer now explicitly forwards its current `load_train` function, allowing the fake-loader tests while preserving normal behavior.
- Targeted signal split tests: 7 passed.
- Fast suite: 192 passed, 82 deselected (`pytest -m "not slow and not network"`).
- `git diff --check`: passed.

## Generated pilot datasets

20 datasets (within the maximum of 20):

Car, TwoPatterns, DistalPhalanxOutlineAgeGroup, ElectricDevices, Lightning2, SemgHandGenderCh2, UWaveGestureLibraryAll, ToeSegmentation2, HandOutlines, FreezerRegularTrain, TwoLeadECG, GunPointAgeSpan, ScreenType, UWaveGestureLibraryX, UWaveGestureLibraryZ, MiddlePhalanxOutlineAgeGroup, GunPoint, MixedShapesRegularTrain, SemgHandSubjectCh2, WormsTwoClass.

## Signal split comparison

All six comparisons printed no diff and exited successfully:

- `Car`
- `TwoPatterns`
- `DistalPhalanxOutlineAgeGroup`
- `ElectricDevices`
- `Lightning2`
- `SemgHandGenderCh2`

Signal splits are byte-identical in `splits/pilot/`; `splits/signal/` was not rewritten.

## Commits

- `63b0bd2` — `docs: CLAUDE.md shell and git-identity rules; pilot ledger`
- `25df988` — `feat: pilot dataset list and splits`

## Deviations and concerns

No spec or scope deviations. The initial RED run included the test-fixture/default-loader issue noted above; it was corrected before the passing test runs. No official test split was read.
