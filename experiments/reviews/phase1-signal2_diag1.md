# signal2 diagnosis 1 — tuned vs pilot full anomaly (E1/E2)

Date: 2026-11-26. Read-only diagnosis requested by the PI. Sources: `runs/runlog.jsonl`
(pilot and signal2 records, seed 0), `experiments/specs/phase1-signal2.md`, and read-only
inspection of `tor/signal/signal2.py`, `tor/signal/pilot.py`, `tor/signal/recipe.py`.
No code was modified; no jobs launched. All numbers below come from runlog records unless
labelled inferred.

**VERDICT (this review): SELECTION_NOISE.** No implementation bug found: the tuned retrain
matches the spec exactly (selected lr AND best-epoch count, cosine over that count, full
training portion, same frozen splits and seeds as the pilot). The tuned arm scores worse than
the pilot full arm because the inner-validation sets are tiny, ties at the maximum inner
accuracy are resolved to the smallest lr, and the best-epoch count (often a small fraction of
the schedule) truncates retraining into an undertrained model. The mechanism is genuine
selection noise amplified by a deterministic tie-break, not a coding error.

## Checks requested by the PI

**(a) Retrain uses the selected lr AND the selected best-epoch count, cosine spanning that
count — CONFIRMED.** `tor/signal/signal2.py::_run_tuned` calls `_train_and_score(...,
lr=cfg["selected_lr"], epochs=cfg["selected_epochs"])` with no `val_rows`, and `_train_and_score`
builds `Recipe(lr, wd=0.01, epochs=selected_epochs, warmup_frac=0.1,
schedule="warmup_cosine")`. Every tuned record shows `recipe.lr == selected_lr` and
`recipe.epochs == selected_epochs` (40/40 E1 records checked; e.g. TwoLeadECG mantisv2:
selected lr 3e-05, selected_epochs 3, recipe lr 3e-05 / 3 epochs / warmup_cosine).

**(b) Inner-val sizes are tiny — CONFIRMED.** Inner 80/20 split of the training portion
(`inner_split`, stratified, seed format of `tor/splits.py`). n_val per dataset (identical for
both models, split depends only on the dataset): TwoLeadECG 4, ToeSegmentation2 6, GunPoint 7,
Car 8, Lightning2 9, GunPointAgeSpan 19, FreezerRegularTrain 22, WormsTwoClass 26,
HandOutlines/SemgHandGenderCh2 42, SemgHandSubjectCh2 65, ScreenType 51, ... 10 of the 40
model-dataset cells have n_val <= 9, i.e. one correct/incorrect prediction moves inner accuracy
by 11-25%. Consequence: 14 of 40 cells have ALL SIX grid configs tying at the same best inner
accuracy (usually 1.0); 26 of 40 have at least 2 tied configs.

**(c) Grid trains on 80%, retrain on 100% — CONFIRMED.** `_run_grid` passes
`val_rows=(fit_idx, val_idx)` so `Xfit = Xtr_t[fit_idx]` (the inner 80%); grid records log
`inner_val.n_train`/`n_val` (e.g. ElectricDevices 5000/1249 of 6249; TwoLeadECG 12/4 of 16).
Grid held-out accuracy is the model at the FINAL grid epoch (evaluated after `train_epochs`
returns), not at the best epoch. `_run_tuned` passes no `val_rows`, so it fits all support rows;
tuned records show `n_train` identical to the pilot records per dataset (16, 35, 42, 106, 261,
6249, ...). Corroborating cost evidence: ElectricDevices grid epoch times ~3.5 s (5000 rows),
pilot full ~4.3 s (6249 rows), ratio matches the 80/100 split.

**(d) No seed/split mismatch between tuned and pilot — CONFIRMED.** Both `pilot.py::run_cell`
and `signal2.py::run_cell` read the same frozen `splits/pilot/<dataset>.json` and call the same
`support_draw(y[pool], budget, cfg["seed"], dataset)` with seed 0; both train via
`train_epochs(..., seed=cfg["seed"])` after `adapter.load("pretrained")` with the same
classifier-head seed. Held-out sets are identical: `n_heldout` matches per dataset, and the
pilot-recipe config inside the grid reproduces pilot-level scores (e.g. mantisv2
DistalPhalanxOutlineAgeGroup grid 1e-4 x1..x3 held-out 0.825-0.867 vs pilot 0.8417). The
tuned-vs-pilot difference is therefore confined to (lr, epochs) chosen by inner-val selection.

**(e) Best epoch is sometimes very small — CONFIRMED, concentrated in the tiny-val cells.**
Across the 40 E1 selections: min 3, median 23.5, max 112; 7/40 have best_epoch <= 10.
In the n_val <= 9 cells the selected (smallest-lr) config has best_epoch 3 (TwoLeadECG
mantisv2), 8 (ToeSegmentation2), 21 (GunPoint), 23 (Lightning2), 25 (FreezerRegularTrain),
58 (Car) — every one of them a truncation of a 100-300 epoch schedule.

## Mechanism, with numbers

- Selection tie-break (`select_config`: max inner acc, then smaller lr, then fewer epochs)
  is spec-conformant. Because of the ties above, the smallest lr 3e-05 is selected in 20/40
  E1 cells (1e-4 in 12, 3e-4 in 8) — the tie-break systematically picks the slowest recipe
  whenever tiny val sets saturate at 1.0.
- The retrain then runs only `best_epoch` epochs at that small lr. TwoLeadECG mantisv2:
  3 epochs at 3e-05 on 16 rows, losses 0.693 -> 0.672 -> 0.645 (the model never leaves the
  near-init regime), held-out 0.5714 vs pilot full (lr 1e-4, 100 epochs) 1.0000.
- Isolating the truncation cost: comparing each tuned retrain to the held-out accuracy of the
  SAME selected config in the grid (trained on 80% for the full config length): the retrain is
  worse by 0.4286 (TwoLeadECG), 0.1250 (GunPointAgeSpan moment-base), 0.1136
  (FreezerRegularTrain), 0.1111 (Lightning2), 0.1000 (ToeSegmentation2), 0.0500
  (GunPointAgeSpan mantisv2), and better by +0.1111/+0.1053/+0.0556 in 3 moment-base cells;
  mean over 40 pairs -0.0174. Same lr, same data distribution — the difference is the epoch
  count (and the cosine spanned over it), so the deficit is dominated by schedule truncation
  selected on noisy inner-val curves, not by the 80/100% data split.
- The 80%-data effect is small: grid config (lr 1e-4, x1, full length, 80% train) averages
  0.8804 (mantisv2) vs pilot full 0.8877 — a -0.0073 gap. Tuned averages 0.8406, i.e. the
  selection procedure costs mantisv2 -0.0471 vs the pilot recipe overall (8/20 datasets worse
  by > 0.05). For moment-base the procedure is nearly neutral on average: tuned 0.8533 vs
  pilot 0.8560 (-0.0027; grid 1e-4 x1 0.8470), i.e. selection sometimes helps (SemgHandGenderCh2
  +0.0889, ScreenType +0.0351 vs pilot) and sometimes hurts (TwoLeadECG -0.1429,
  GunPointAgeSpan -0.1250).
- E2 shows the same signature: tuned minus full (fraction_1.0, seed 0) is -0.0202 for
  moment-large and -0.0079 for unishape, worst on the same tiny-val datasets (moment-large:
  TwoLeadECG -0.1429 at sel (3e-4, 42ep), Car -0.1111 at (3e-05, 21ep); unishape: Car -0.1667
  at (3e-05, 57ep), GunPointAgeSpan -0.1250 at (3e-05, 99ep)). Inferred: same mechanism, since
  E2 tuned uses the identical selection/retrain code path.
- Note on the gate framing: the E1 gate compares tuned vs best-free. The ScreenType number
  quoted in the anomaly (tuned 0.6140) is actually ABOVE its pilot full fine-tune (0.6053);
  its -0.2281 gap is vs best-free 0.8421, which even the pilot-recipe full arm does not reach.
  The genuinely anomalous tuned-vs-pilot cells are TwoLeadECG (-0.4286), FreezerRegularTrain
  (-0.1136), ToeSegmentation2 (-0.1000), MiddlePhalanxOutlineAgeGroup (-0.0588),
  Lightning2 (-0.0556), SemgHandGenderCh2 (-0.0556), Car (-0.0556) for mantisv2.

## Per-dataset tables (E1, fraction_1.0, seed 0)

All accuracies are on the held-out 30% of TRAIN. "iv best@ep" = best inner-val accuracy and
the epoch (1-based) at which it was reached; "ho" = held-out accuracy of the grid model at
its final epoch (trained on the inner 80%).

### mantisv2

| dataset | pilot full (lr 1e-4, ep) | n_val | selected cfg (lr, best_ep) | tuned retrain (lr/ep/sched) | tuned acc | tuned - pilot |
|---|---|---:|---|---|---:|---:|
| Car | 0.8889 (1e-4, 100) | 8 | (3e-05, 58) | 3e-05 / 58 / warmup_cosine | 0.8333 | -0.0556 |
| DistalPhalanxOutlineAgeGroup | 0.8417 (1e-4, 100) | 56 | (0.0001, 92) | 0.0001 / 92 / warmup_cosine | 0.8417 | +0.0000 |
| ElectricDevices | 0.9006 (1e-4, 11) | 1249 | (0.0001, 18) | 0.0001 / 18 / warmup_cosine | 0.9059 | +0.0052 |
| FreezerRegularTrain | 0.9773 (1e-4, 100) | 22 | (3e-05, 25) | 3e-05 / 25 / warmup_cosine | 0.8636 | -0.1136 |
| GunPoint | 1.0000 (1e-4, 100) | 7 | (3e-05, 21) | 3e-05 / 21 / warmup_cosine | 1.0000 | +0.0000 |
| GunPointAgeSpan | 1.0000 (1e-4, 100) | 19 | (3e-05, 11) | 3e-05 / 11 / warmup_cosine | 0.9500 | -0.0500 |
| HandOutlines | 0.9600 (1e-4, 84) | 140 | (0.0003, 54) | 0.0003 / 54 / warmup_cosine | 0.9467 | -0.0133 |
| Lightning2 | 0.7778 (1e-4, 100) | 9 | (3e-05, 23) | 3e-05 / 23 / warmup_cosine | 0.7222 | -0.0556 |
| MiddlePhalanxOutlineAgeGroup | 0.8067 (1e-4, 100) | 56 | (0.0001, 9) | 0.0001 / 9 / warmup_cosine | 0.7479 | -0.0588 |
| MixedShapesRegularTrain | 0.9733 (1e-4, 100) | 70 | (0.0003, 33) | 0.0003 / 33 / warmup_cosine | 0.9733 | +0.0000 |
| ScreenType | 0.6053 (1e-4, 100) | 51 | (0.0003, 25) | 0.0003 / 25 / warmup_cosine | 0.6140 | +0.0088 |
| SemgHandGenderCh2 | 0.9333 (1e-4, 100) | 42 | (0.0003, 17) | 0.0003 / 17 / warmup_cosine | 0.8778 | -0.0556 |
| SemgHandSubjectCh2 | 0.9037 (1e-4, 100) | 65 | (0.0003, 34) | 0.0003 / 34 / warmup_cosine | 0.9037 | +0.0000 |
| ToeSegmentation2 | 0.9000 (1e-4, 100) | 6 | (3e-05, 8) | 3e-05 / 8 / warmup_cosine | 0.8000 | -0.1000 |
| TwoLeadECG | 1.0000 (1e-4, 100) | 4 | (3e-05, 3) | 3e-05 / 3 / warmup_cosine | 0.5714 | -0.4286 |
| TwoPatterns | 1.0000 (1e-4, 84) | 140 | (3e-05, 34) | 3e-05 / 34 / warmup_cosine | 0.9933 | -0.0067 |
| UWaveGestureLibraryAll | 0.9442 (1e-4, 100) | 126 | (0.0001, 112) | 0.0001 / 112 / warmup_cosine | 0.9480 | +0.0037 |
| UWaveGestureLibraryX | 0.8476 (1e-4, 100) | 126 | (0.0001, 28) | 0.0001 / 28 / warmup_cosine | 0.8290 | -0.0186 |
| UWaveGestureLibraryZ | 0.7844 (1e-4, 100) | 126 | (0.0001, 72) | 0.0001 / 72 / warmup_cosine | 0.7807 | -0.0037 |
| WormsTwoClass | 0.7091 (1e-4, 100) | 26 | (0.0003, 28) | 0.0003 / 28 / warmup_cosine | 0.7091 | +0.0000 |

Grid detail, mantisv2 (each row = one of the 6 configs; selected config marked *):

| dataset | lr | x | epochs | iv best | @ep | ho acc | sel |
|---|---|---:|---:|---:|---:|---:|---|
| Car | 3e-05 | 1 | 100 | 0.8750 | 23 | 0.8333 |  |
| Car | 3e-05 | 3 | 300 | 1.0000 | 58 | 0.8333 | * |
| Car | 0.0001 | 1 | 100 | 1.0000 | 29 | 0.8333 |  |
| Car | 0.0001 | 3 | 300 | 1.0000 | 34 | 0.8333 |  |
| Car | 0.0003 | 1 | 100 | 1.0000 | 11 | 0.8333 |  |
| Car | 0.0003 | 3 | 300 | 1.0000 | 18 | 0.8333 |  |
| DistalPhalanxOutlineAgeGroup | 3e-05 | 1 | 100 | 0.8750 | 16 | 0.8000 |  |
| DistalPhalanxOutlineAgeGroup | 3e-05 | 3 | 300 | 0.8750 | 24 | 0.8250 |  |
| DistalPhalanxOutlineAgeGroup | 0.0001 | 1 | 100 | 0.8929 | 16 | 0.8250 |  |
| DistalPhalanxOutlineAgeGroup | 0.0001 | 3 | 300 | 0.9107 | 92 | 0.8417 | * |
| DistalPhalanxOutlineAgeGroup | 0.0003 | 1 | 100 | 0.8929 | 9 | 0.8417 |  |
| DistalPhalanxOutlineAgeGroup | 0.0003 | 3 | 300 | 0.9107 | 43 | 0.8667 |  |
| ElectricDevices | 3e-05 | 1 | 11 | 0.8591 | 11 | 0.8629 |  |
| ElectricDevices | 3e-05 | 3 | 33 | 0.9087 | 30 | 0.8939 |  |
| ElectricDevices | 0.0001 | 1 | 11 | 0.9015 | 9 | 0.8902 |  |
| ElectricDevices | 0.0001 | 3 | 33 | 0.9183 | 18 | 0.8980 | * |
| ElectricDevices | 0.0003 | 1 | 11 | 0.9103 | 10 | 0.9010 |  |
| ElectricDevices | 0.0003 | 3 | 33 | 0.9135 | 25 | 0.9047 |  |
| FreezerRegularTrain | 3e-05 | 1 | 100 | 1.0000 | 25 | 0.9773 | * |
| FreezerRegularTrain | 3e-05 | 3 | 300 | 1.0000 | 33 | 0.9773 |  |
| FreezerRegularTrain | 0.0001 | 1 | 100 | 1.0000 | 13 | 0.9773 |  |
| FreezerRegularTrain | 0.0001 | 3 | 300 | 1.0000 | 20 | 0.9773 |  |
| FreezerRegularTrain | 0.0003 | 1 | 100 | 1.0000 | 11 | 0.9773 |  |
| FreezerRegularTrain | 0.0003 | 3 | 300 | 1.0000 | 12 | 0.9773 |  |
| GunPoint | 3e-05 | 1 | 100 | 1.0000 | 21 | 1.0000 | * |
| GunPoint | 3e-05 | 3 | 300 | 1.0000 | 29 | 1.0000 |  |
| GunPoint | 0.0001 | 1 | 100 | 1.0000 | 12 | 1.0000 |  |
| GunPoint | 0.0001 | 3 | 300 | 1.0000 | 18 | 1.0000 |  |
| GunPoint | 0.0003 | 1 | 100 | 1.0000 | 9 | 1.0000 |  |
| GunPoint | 0.0003 | 3 | 300 | 1.0000 | 11 | 1.0000 |  |
| GunPointAgeSpan | 3e-05 | 1 | 100 | 1.0000 | 11 | 1.0000 | * |
| GunPointAgeSpan | 3e-05 | 3 | 300 | 1.0000 | 17 | 1.0000 |  |
| GunPointAgeSpan | 0.0001 | 1 | 100 | 1.0000 | 6 | 1.0000 |  |
| GunPointAgeSpan | 0.0001 | 3 | 300 | 1.0000 | 10 | 1.0000 |  |
| GunPointAgeSpan | 0.0003 | 1 | 100 | 1.0000 | 5 | 1.0000 |  |
| GunPointAgeSpan | 0.0003 | 3 | 300 | 1.0000 | 6 | 1.0000 |  |
| HandOutlines | 3e-05 | 1 | 84 | 0.9357 | 68 | 0.9433 |  |
| HandOutlines | 3e-05 | 3 | 252 | 0.9571 | 72 | 0.9500 |  |
| HandOutlines | 0.0001 | 1 | 84 | 0.9500 | 41 | 0.9533 |  |
| HandOutlines | 0.0001 | 3 | 252 | 0.9571 | 65 | 0.9300 |  |
| HandOutlines | 0.0003 | 1 | 84 | 0.9643 | 54 | 0.9267 | * |
| HandOutlines | 0.0003 | 3 | 252 | 0.9571 | 47 | 0.9267 |  |
| Lightning2 | 3e-05 | 1 | 100 | 1.0000 | 23 | 0.8333 | * |
| Lightning2 | 3e-05 | 3 | 300 | 1.0000 | 30 | 0.8333 |  |
| Lightning2 | 0.0001 | 1 | 100 | 1.0000 | 12 | 0.8333 |  |
| Lightning2 | 0.0001 | 3 | 300 | 1.0000 | 19 | 0.8333 |  |
| Lightning2 | 0.0003 | 1 | 100 | 1.0000 | 7 | 0.8889 |  |
| Lightning2 | 0.0003 | 3 | 300 | 1.0000 | 12 | 1.0000 |  |
| MiddlePhalanxOutlineAgeGroup | 3e-05 | 1 | 100 | 0.8036 | 15 | 0.7647 |  |
| MiddlePhalanxOutlineAgeGroup | 3e-05 | 3 | 300 | 0.7857 | 21 | 0.7815 |  |
| MiddlePhalanxOutlineAgeGroup | 0.0001 | 1 | 100 | 0.8214 | 9 | 0.7479 | * |
| MiddlePhalanxOutlineAgeGroup | 0.0001 | 3 | 300 | 0.8036 | 14 | 0.7647 |  |
| MiddlePhalanxOutlineAgeGroup | 0.0003 | 1 | 100 | 0.8036 | 63 | 0.7563 |  |
| MiddlePhalanxOutlineAgeGroup | 0.0003 | 3 | 300 | 0.8214 | 9 | 0.7395 |  |
| MixedShapesRegularTrain | 3e-05 | 1 | 100 | 0.9286 | 26 | 0.9667 |  |
| MixedShapesRegularTrain | 3e-05 | 3 | 300 | 0.9286 | 39 | 0.9667 |  |
| MixedShapesRegularTrain | 0.0001 | 1 | 100 | 0.9429 | 18 | 0.9800 |  |
| MixedShapesRegularTrain | 0.0001 | 3 | 300 | 0.9429 | 23 | 0.9667 |  |
| MixedShapesRegularTrain | 0.0003 | 1 | 100 | 0.9429 | 7 | 0.9800 |  |
| MixedShapesRegularTrain | 0.0003 | 3 | 300 | 0.9571 | 33 | 0.9667 | * |
| ScreenType | 3e-05 | 1 | 100 | 0.5686 | 79 | 0.6316 |  |
| ScreenType | 3e-05 | 3 | 300 | 0.6667 | 122 | 0.6842 |  |
| ScreenType | 0.0001 | 1 | 100 | 0.6275 | 37 | 0.6579 |  |
| ScreenType | 0.0001 | 3 | 300 | 0.6471 | 39 | 0.6491 |  |
| ScreenType | 0.0003 | 1 | 100 | 0.7059 | 25 | 0.6491 | * |
| ScreenType | 0.0003 | 3 | 300 | 0.6667 | 35 | 0.6053 |  |
| SemgHandGenderCh2 | 3e-05 | 1 | 100 | 0.8810 | 16 | 0.9000 |  |
| SemgHandGenderCh2 | 3e-05 | 3 | 300 | 0.9048 | 27 | 0.9222 |  |
| SemgHandGenderCh2 | 0.0001 | 1 | 100 | 0.9048 | 11 | 0.9000 |  |
| SemgHandGenderCh2 | 0.0001 | 3 | 300 | 0.9048 | 19 | 0.9000 |  |
| SemgHandGenderCh2 | 0.0003 | 1 | 100 | 0.9286 | 17 | 0.9000 | * |
| SemgHandGenderCh2 | 0.0003 | 3 | 300 | 0.9286 | 39 | 0.8889 |  |
| SemgHandSubjectCh2 | 3e-05 | 1 | 100 | 0.8769 | 44 | 0.8222 |  |
| SemgHandSubjectCh2 | 3e-05 | 3 | 300 | 0.8769 | 51 | 0.8667 |  |
| SemgHandSubjectCh2 | 0.0001 | 1 | 100 | 0.9231 | 38 | 0.8444 |  |
| SemgHandSubjectCh2 | 0.0001 | 3 | 300 | 0.9077 | 38 | 0.8667 |  |
| SemgHandSubjectCh2 | 0.0003 | 1 | 100 | 0.9231 | 24 | 0.8815 |  |
| SemgHandSubjectCh2 | 0.0003 | 3 | 300 | 0.9385 | 34 | 0.8593 | * |
| ToeSegmentation2 | 3e-05 | 1 | 100 | 1.0000 | 8 | 0.9000 | * |
| ToeSegmentation2 | 3e-05 | 3 | 300 | 1.0000 | 14 | 0.9000 |  |
| ToeSegmentation2 | 0.0001 | 1 | 100 | 1.0000 | 4 | 0.9000 |  |
| ToeSegmentation2 | 0.0001 | 3 | 300 | 1.0000 | 8 | 0.9000 |  |
| ToeSegmentation2 | 0.0003 | 1 | 100 | 1.0000 | 3 | 0.9000 |  |
| ToeSegmentation2 | 0.0003 | 3 | 300 | 1.0000 | 4 | 0.9000 |  |
| TwoLeadECG | 3e-05 | 1 | 100 | 1.0000 | 3 | 1.0000 | * |
| TwoLeadECG | 3e-05 | 3 | 300 | 1.0000 | 8 | 1.0000 |  |
| TwoLeadECG | 0.0001 | 1 | 100 | 1.0000 | 2 | 1.0000 |  |
| TwoLeadECG | 0.0001 | 3 | 300 | 1.0000 | 3 | 1.0000 |  |
| TwoLeadECG | 0.0003 | 1 | 100 | 1.0000 | 1 | 1.0000 |  |
| TwoLeadECG | 0.0003 | 3 | 300 | 1.0000 | 2 | 1.0000 |  |
| TwoPatterns | 3e-05 | 1 | 84 | 1.0000 | 34 | 0.9967 | * |
| TwoPatterns | 3e-05 | 3 | 252 | 1.0000 | 25 | 0.9967 |  |
| TwoPatterns | 0.0001 | 1 | 84 | 1.0000 | 11 | 1.0000 |  |
| TwoPatterns | 0.0001 | 3 | 252 | 1.0000 | 15 | 1.0000 |  |
| TwoPatterns | 0.0003 | 1 | 84 | 1.0000 | 6 | 0.9967 |  |
| TwoPatterns | 0.0003 | 3 | 252 | 1.0000 | 11 | 1.0000 |  |
| UWaveGestureLibraryAll | 3e-05 | 1 | 100 | 0.9127 | 45 | 0.9182 |  |
| UWaveGestureLibraryAll | 3e-05 | 3 | 300 | 0.9365 | 89 | 0.9480 |  |
| UWaveGestureLibraryAll | 0.0001 | 1 | 100 | 0.9444 | 73 | 0.9480 |  |
| UWaveGestureLibraryAll | 0.0001 | 3 | 300 | 0.9524 | 112 | 0.9628 | * |
| UWaveGestureLibraryAll | 0.0003 | 1 | 100 | 0.9365 | 22 | 0.9405 |  |
| UWaveGestureLibraryAll | 0.0003 | 3 | 300 | 0.9524 | 33 | 0.9554 |  |
| UWaveGestureLibraryX | 3e-05 | 1 | 100 | 0.8413 | 43 | 0.8290 |  |
| UWaveGestureLibraryX | 3e-05 | 3 | 300 | 0.8651 | 147 | 0.8141 |  |
| UWaveGestureLibraryX | 0.0001 | 1 | 100 | 0.8730 | 28 | 0.8216 | * |
| UWaveGestureLibraryX | 0.0001 | 3 | 300 | 0.8730 | 151 | 0.8401 |  |
| UWaveGestureLibraryX | 0.0003 | 1 | 100 | 0.8730 | 17 | 0.8439 |  |
| UWaveGestureLibraryX | 0.0003 | 3 | 300 | 0.8730 | 33 | 0.8401 |  |
| UWaveGestureLibraryZ | 3e-05 | 1 | 100 | 0.8254 | 35 | 0.7695 |  |
| UWaveGestureLibraryZ | 3e-05 | 3 | 300 | 0.8492 | 182 | 0.7546 |  |
| UWaveGestureLibraryZ | 0.0001 | 1 | 100 | 0.8492 | 48 | 0.7695 |  |
| UWaveGestureLibraryZ | 0.0001 | 3 | 300 | 0.8730 | 72 | 0.7918 | * |
| UWaveGestureLibraryZ | 0.0003 | 1 | 100 | 0.8492 | 14 | 0.7732 |  |
| UWaveGestureLibraryZ | 0.0003 | 3 | 300 | 0.8413 | 19 | 0.7621 |  |
| WormsTwoClass | 3e-05 | 1 | 100 | 0.8077 | 30 | 0.6727 |  |
| WormsTwoClass | 3e-05 | 3 | 300 | 0.8462 | 75 | 0.7091 |  |
| WormsTwoClass | 0.0001 | 1 | 100 | 0.8462 | 42 | 0.7273 |  |
| WormsTwoClass | 0.0001 | 3 | 300 | 0.8462 | 48 | 0.7273 |  |
| WormsTwoClass | 0.0003 | 1 | 100 | 0.8846 | 28 | 0.6909 | * |
| WormsTwoClass | 0.0003 | 3 | 300 | 0.8846 | 38 | 0.6909 |  |

### moment-base

| dataset | pilot full (lr 1e-4, ep) | n_val | selected cfg (lr, best_ep) | tuned retrain (lr/ep/sched) | tuned acc | tuned - pilot |
|---|---|---:|---|---|---:|---:|
| Car | 0.8333 (1e-4, 100) | 8 | (3e-05, 34) | 3e-05 / 34 / warmup_cosine | 0.7778 | -0.0556 |
| DistalPhalanxOutlineAgeGroup | 0.8583 (1e-4, 28) | 56 | (0.0001, 22) | 0.0001 / 22 / warmup_cosine | 0.8250 | -0.0333 |
| ElectricDevices | 0.8558 (1e-4, 10) | 1249 | (0.0001, 10) | 0.0001 / 10 / warmup_cosine | 0.8513 | -0.0045 |
| FreezerRegularTrain | 1.0000 (1e-4, 72) | 22 | (3e-05, 10) | 3e-05 / 10 / warmup_cosine | 0.9773 | -0.0227 |
| GunPoint | 1.0000 (1e-4, 100) | 7 | (3e-05, 21) | 3e-05 / 21 / warmup_cosine | 1.0000 | +0.0000 |
| GunPointAgeSpan | 0.9500 (1e-4, 84) | 19 | (3e-05, 15) | 3e-05 / 15 / warmup_cosine | 0.8250 | -0.1250 |
| HandOutlines | 0.9167 (1e-4, 12) | 140 | (0.0001, 33) | 0.0001 / 33 / warmup_cosine | 0.9467 | +0.0300 |
| Lightning2 | 0.6667 (1e-4, 100) | 9 | (3e-05, 28) | 3e-05 / 28 / warmup_cosine | 0.8333 | +0.1667 |
| MiddlePhalanxOutlineAgeGroup | 0.7647 (1e-4, 28) | 56 | (3e-05, 30) | 3e-05 / 30 / warmup_cosine | 0.7983 | +0.0336 |
| MixedShapesRegularTrain | 0.9333 (1e-4, 23) | 70 | (0.0001, 24) | 0.0001 / 24 / warmup_cosine | 0.9200 | -0.0133 |
| ScreenType | 0.6228 (1e-4, 30) | 51 | (0.0001, 15) | 0.0001 / 15 / warmup_cosine | 0.6579 | +0.0351 |
| SemgHandGenderCh2 | 0.7889 (1e-4, 36) | 42 | (0.0001, 33) | 0.0001 / 33 / warmup_cosine | 0.8778 | +0.0889 |
| SemgHandSubjectCh2 | 0.8148 (1e-4, 25) | 65 | (0.0003, 16) | 0.0003 / 16 / warmup_cosine | 0.7926 | -0.0222 |
| ToeSegmentation2 | 0.9000 (1e-4, 100) | 6 | (3e-05, 13) | 3e-05 / 13 / warmup_cosine | 0.9000 | +0.0000 |
| TwoLeadECG | 1.0000 (1e-4, 100) | 4 | (3e-05, 30) | 3e-05 / 30 / warmup_cosine | 0.8571 | -0.1429 |
| TwoPatterns | 1.0000 (1e-4, 12) | 140 | (3e-05, 4) | 3e-05 / 4 / warmup_cosine | 0.9967 | -0.0033 |
| UWaveGestureLibraryAll | 0.9480 (1e-4, 13) | 126 | (3e-05, 8) | 3e-05 / 8 / warmup_cosine | 0.9554 | +0.0074 |
| UWaveGestureLibraryX | 0.8290 (1e-4, 13) | 126 | (0.0003, 11) | 0.0003 / 11 / warmup_cosine | 0.8178 | -0.0112 |
| UWaveGestureLibraryZ | 0.7100 (1e-4, 13) | 126 | (3e-05, 27) | 3e-05 / 27 / warmup_cosine | 0.7286 | +0.0186 |
| WormsTwoClass | 0.7273 (1e-4, 63) | 26 | (3e-05, 17) | 3e-05 / 17 / warmup_cosine | 0.7273 | +0.0000 |

Grid detail, moment-base (each row = one of the 6 configs; selected config marked *):

| dataset | lr | x | epochs | iv best | @ep | ho acc | sel |
|---|---|---:|---:|---:|---:|---:|---|
| Car | 3e-05 | 1 | 100 | 1.0000 | 34 | 0.7222 | * |
| Car | 3e-05 | 3 | 300 | 1.0000 | 44 | 0.7222 |  |
| Car | 0.0001 | 1 | 100 | 1.0000 | 21 | 0.7778 |  |
| Car | 0.0001 | 3 | 300 | 1.0000 | 37 | 0.7222 |  |
| Car | 0.0003 | 1 | 100 | 0.8750 | 72 | 0.7778 |  |
| Car | 0.0003 | 3 | 300 | 1.0000 | 38 | 0.7222 |  |
| DistalPhalanxOutlineAgeGroup | 3e-05 | 1 | 28 | 0.8750 | 16 | 0.8083 |  |
| DistalPhalanxOutlineAgeGroup | 3e-05 | 3 | 84 | 0.8929 | 24 | 0.8167 |  |
| DistalPhalanxOutlineAgeGroup | 0.0001 | 1 | 28 | 0.9107 | 22 | 0.8167 | * |
| DistalPhalanxOutlineAgeGroup | 0.0001 | 3 | 84 | 0.8929 | 25 | 0.8250 |  |
| DistalPhalanxOutlineAgeGroup | 0.0003 | 1 | 28 | 0.8750 | 12 | 0.8583 |  |
| DistalPhalanxOutlineAgeGroup | 0.0003 | 3 | 84 | 0.8750 | 38 | 0.8667 |  |
| ElectricDevices | 3e-05 | 1 | 10 | 0.8431 | 10 | 0.8431 |  |
| ElectricDevices | 3e-05 | 3 | 30 | 0.8431 | 22 | 0.8412 |  |
| ElectricDevices | 0.0001 | 1 | 10 | 0.8455 | 10 | 0.8524 | * |
| ElectricDevices | 0.0001 | 3 | 30 | 0.8423 | 30 | 0.8360 |  |
| ElectricDevices | 0.0003 | 1 | 10 | 0.8159 | 10 | 0.8061 |  |
| ElectricDevices | 0.0003 | 3 | 30 | 0.7830 | 28 | 0.8069 |  |
| FreezerRegularTrain | 3e-05 | 1 | 72 | 1.0000 | 10 | 1.0000 | * |
| FreezerRegularTrain | 3e-05 | 3 | 216 | 1.0000 | 14 | 1.0000 |  |
| FreezerRegularTrain | 0.0001 | 1 | 72 | 1.0000 | 6 | 1.0000 |  |
| FreezerRegularTrain | 0.0001 | 3 | 216 | 1.0000 | 9 | 1.0000 |  |
| FreezerRegularTrain | 0.0003 | 1 | 72 | 1.0000 | 5 | 1.0000 |  |
| FreezerRegularTrain | 0.0003 | 3 | 216 | 1.0000 | 6 | 1.0000 |  |
| GunPoint | 3e-05 | 1 | 100 | 1.0000 | 21 | 1.0000 | * |
| GunPoint | 3e-05 | 3 | 300 | 1.0000 | 22 | 1.0000 |  |
| GunPoint | 0.0001 | 1 | 100 | 1.0000 | 3 | 1.0000 |  |
| GunPoint | 0.0001 | 3 | 300 | 1.0000 | 6 | 1.0000 |  |
| GunPoint | 0.0003 | 1 | 100 | 1.0000 | 5 | 1.0000 |  |
| GunPoint | 0.0003 | 3 | 300 | 1.0000 | 3 | 1.0000 |  |
| GunPointAgeSpan | 3e-05 | 1 | 84 | 1.0000 | 15 | 0.9500 | * |
| GunPointAgeSpan | 3e-05 | 3 | 252 | 1.0000 | 22 | 0.9500 |  |
| GunPointAgeSpan | 0.0001 | 1 | 84 | 1.0000 | 14 | 0.9500 |  |
| GunPointAgeSpan | 0.0001 | 3 | 252 | 1.0000 | 15 | 0.9750 |  |
| GunPointAgeSpan | 0.0003 | 1 | 84 | 1.0000 | 24 | 0.9000 |  |
| GunPointAgeSpan | 0.0003 | 3 | 252 | 1.0000 | 18 | 0.9500 |  |
| HandOutlines | 3e-05 | 1 | 12 | 0.8929 | 8 | 0.8833 |  |
| HandOutlines | 3e-05 | 3 | 36 | 0.9071 | 23 | 0.9233 |  |
| HandOutlines | 0.0001 | 1 | 12 | 0.9071 | 10 | 0.9000 |  |
| HandOutlines | 0.0001 | 3 | 36 | 0.9357 | 33 | 0.9600 | * |
| HandOutlines | 0.0003 | 1 | 12 | 0.8786 | 10 | 0.8733 |  |
| HandOutlines | 0.0003 | 3 | 36 | 0.8857 | 3 | 0.8667 |  |
| Lightning2 | 3e-05 | 1 | 100 | 1.0000 | 28 | 0.8889 | * |
| Lightning2 | 3e-05 | 3 | 300 | 1.0000 | 37 | 0.8333 |  |
| Lightning2 | 0.0001 | 1 | 100 | 1.0000 | 19 | 0.8889 |  |
| Lightning2 | 0.0001 | 3 | 300 | 1.0000 | 19 | 0.8889 |  |
| Lightning2 | 0.0003 | 1 | 100 | 1.0000 | 19 | 0.7222 |  |
| Lightning2 | 0.0003 | 3 | 300 | 1.0000 | 17 | 0.5556 |  |
| MiddlePhalanxOutlineAgeGroup | 3e-05 | 1 | 28 | 0.8214 | 24 | 0.7983 |  |
| MiddlePhalanxOutlineAgeGroup | 3e-05 | 3 | 84 | 0.8571 | 30 | 0.7815 | * |
| MiddlePhalanxOutlineAgeGroup | 0.0001 | 1 | 28 | 0.8571 | 7 | 0.8067 |  |
| MiddlePhalanxOutlineAgeGroup | 0.0001 | 3 | 84 | 0.8571 | 42 | 0.7647 |  |
| MiddlePhalanxOutlineAgeGroup | 0.0003 | 1 | 28 | 0.7857 | 2 | 0.7479 |  |
| MiddlePhalanxOutlineAgeGroup | 0.0003 | 3 | 84 | 0.8214 | 52 | 0.7899 |  |
| MixedShapesRegularTrain | 3e-05 | 1 | 23 | 0.9143 | 6 | 0.9067 |  |
| MixedShapesRegularTrain | 3e-05 | 3 | 69 | 0.9286 | 12 | 0.9267 |  |
| MixedShapesRegularTrain | 0.0001 | 1 | 23 | 0.8857 | 5 | 0.9133 |  |
| MixedShapesRegularTrain | 0.0001 | 3 | 69 | 0.9429 | 24 | 0.9200 | * |
| MixedShapesRegularTrain | 0.0003 | 1 | 23 | 0.9286 | 18 | 0.9200 |  |
| MixedShapesRegularTrain | 0.0003 | 3 | 69 | 0.9286 | 33 | 0.9333 |  |
| ScreenType | 3e-05 | 1 | 30 | 0.6078 | 22 | 0.5263 |  |
| ScreenType | 3e-05 | 3 | 90 | 0.6078 | 59 | 0.6316 |  |
| ScreenType | 0.0001 | 1 | 30 | 0.6471 | 15 | 0.5526 | * |
| ScreenType | 0.0001 | 3 | 90 | 0.6471 | 15 | 0.5263 | * |
| ScreenType | 0.0003 | 1 | 30 | 0.5294 | 3 | 0.5351 |  |
| ScreenType | 0.0003 | 3 | 90 | 0.5294 | 21 | 0.4825 |  |
| SemgHandGenderCh2 | 3e-05 | 1 | 36 | 0.7857 | 15 | 0.7111 |  |
| SemgHandGenderCh2 | 3e-05 | 3 | 108 | 0.8333 | 19 | 0.8222 |  |
| SemgHandGenderCh2 | 0.0001 | 1 | 36 | 0.7857 | 16 | 0.7222 |  |
| SemgHandGenderCh2 | 0.0001 | 3 | 108 | 0.8571 | 33 | 0.7667 | * |
| SemgHandGenderCh2 | 0.0003 | 1 | 36 | 0.8095 | 13 | 0.7444 |  |
| SemgHandGenderCh2 | 0.0003 | 3 | 108 | 0.8333 | 34 | 0.7556 |  |
| SemgHandSubjectCh2 | 3e-05 | 1 | 25 | 0.7538 | 13 | 0.8000 |  |
| SemgHandSubjectCh2 | 3e-05 | 3 | 75 | 0.8000 | 34 | 0.8000 |  |
| SemgHandSubjectCh2 | 0.0001 | 1 | 25 | 0.7846 | 8 | 0.7630 |  |
| SemgHandSubjectCh2 | 0.0001 | 3 | 75 | 0.7846 | 14 | 0.7704 |  |
| SemgHandSubjectCh2 | 0.0003 | 1 | 25 | 0.8769 | 16 | 0.7556 | * |
| SemgHandSubjectCh2 | 0.0003 | 3 | 75 | 0.8154 | 23 | 0.8000 |  |
| ToeSegmentation2 | 3e-05 | 1 | 100 | 1.0000 | 13 | 0.9000 | * |
| ToeSegmentation2 | 3e-05 | 3 | 300 | 1.0000 | 14 | 0.9000 |  |
| ToeSegmentation2 | 0.0001 | 1 | 100 | 1.0000 | 9 | 0.9000 |  |
| ToeSegmentation2 | 0.0001 | 3 | 300 | 1.0000 | 12 | 0.9000 |  |
| ToeSegmentation2 | 0.0003 | 1 | 100 | 1.0000 | 5 | 0.9000 |  |
| ToeSegmentation2 | 0.0003 | 3 | 300 | 1.0000 | 9 | 0.9000 |  |
| TwoLeadECG | 3e-05 | 1 | 100 | 0.7500 | 30 | 0.8571 | * |
| TwoLeadECG | 3e-05 | 3 | 300 | 0.7500 | 40 | 0.8571 |  |
| TwoLeadECG | 0.0001 | 1 | 100 | 0.7500 | 14 | 0.8571 |  |
| TwoLeadECG | 0.0001 | 3 | 300 | 0.7500 | 24 | 0.8571 |  |
| TwoLeadECG | 0.0003 | 1 | 100 | 0.7500 | 14 | 0.8571 |  |
| TwoLeadECG | 0.0003 | 3 | 300 | 0.7500 | 18 | 0.8571 |  |
| TwoPatterns | 3e-05 | 1 | 12 | 1.0000 | 4 | 1.0000 | * |
| TwoPatterns | 3e-05 | 3 | 36 | 1.0000 | 6 | 1.0000 |  |
| TwoPatterns | 0.0001 | 1 | 12 | 1.0000 | 2 | 1.0000 |  |
| TwoPatterns | 0.0001 | 3 | 36 | 1.0000 | 3 | 1.0000 |  |
| TwoPatterns | 0.0003 | 1 | 12 | 1.0000 | 4 | 0.9967 |  |
| TwoPatterns | 0.0003 | 3 | 36 | 1.0000 | 9 | 1.0000 |  |
| UWaveGestureLibraryAll | 3e-05 | 1 | 13 | 0.9762 | 8 | 0.9517 | * |
| UWaveGestureLibraryAll | 3e-05 | 3 | 39 | 0.9683 | 15 | 0.9517 |  |
| UWaveGestureLibraryAll | 0.0001 | 1 | 13 | 0.9524 | 9 | 0.9591 |  |
| UWaveGestureLibraryAll | 0.0001 | 3 | 39 | 0.9524 | 7 | 0.9591 |  |
| UWaveGestureLibraryAll | 0.0003 | 1 | 13 | 0.9444 | 10 | 0.9480 |  |
| UWaveGestureLibraryAll | 0.0003 | 3 | 39 | 0.9762 | 34 | 0.9368 |  |
| UWaveGestureLibraryX | 3e-05 | 1 | 13 | 0.8254 | 4 | 0.7993 |  |
| UWaveGestureLibraryX | 3e-05 | 3 | 39 | 0.8095 | 6 | 0.8067 |  |
| UWaveGestureLibraryX | 0.0001 | 1 | 13 | 0.8254 | 6 | 0.8216 |  |
| UWaveGestureLibraryX | 0.0001 | 3 | 39 | 0.8095 | 4 | 0.8104 |  |
| UWaveGestureLibraryX | 0.0003 | 1 | 13 | 0.8492 | 11 | 0.8216 | * |
| UWaveGestureLibraryX | 0.0003 | 3 | 39 | 0.8175 | 17 | 0.8141 |  |
| UWaveGestureLibraryZ | 3e-05 | 1 | 13 | 0.8175 | 10 | 0.7175 |  |
| UWaveGestureLibraryZ | 3e-05 | 3 | 39 | 0.8571 | 27 | 0.7323 | * |
| UWaveGestureLibraryZ | 0.0001 | 1 | 13 | 0.8413 | 6 | 0.7138 |  |
| UWaveGestureLibraryZ | 0.0001 | 3 | 39 | 0.8413 | 28 | 0.7175 |  |
| UWaveGestureLibraryZ | 0.0003 | 1 | 13 | 0.8016 | 9 | 0.7249 |  |
| UWaveGestureLibraryZ | 0.0003 | 3 | 39 | 0.8016 | 28 | 0.7361 |  |
| WormsTwoClass | 3e-05 | 1 | 63 | 0.9231 | 17 | 0.7455 | * |
| WormsTwoClass | 3e-05 | 3 | 189 | 0.9231 | 21 | 0.6909 |  |
| WormsTwoClass | 0.0001 | 1 | 63 | 0.8846 | 14 | 0.7455 |  |
| WormsTwoClass | 0.0001 | 3 | 189 | 0.9231 | 14 | 0.7273 |  |
| WormsTwoClass | 0.0003 | 1 | 63 | 0.8846 | 5 | 0.6727 |  |
| WormsTwoClass | 0.0003 | 3 | 189 | 0.8846 | 12 | 0.6364 |  |

## OOM census

All 48 oom STATUS EVENTS in `runs/runlog.jsonl` (kind signal2) are E2 / unishape cells:
grid fraction_1.0 36 (30 first attempts + 6 grad-ckpt retries), full fraction_1.0 6
(5 + 1 retry), full per_class_5 2 (1 + 1 retry), tuned fraction_1.0 4 (no retry
attempted). These events cover 40 DISTINCT cells: HandOutlines 8 (6 grid + full at both
budgets), MixedShapesRegularTrain 8 (6 grid + 1 full + 1 tuned), SemgHandGenderCh2 8,
SemgHandSubjectCh2 8, UWaveGestureLibraryAll 8 (same pattern). After the single
grad-ckpt retry pass, 12 cells REMAIN oom (HandOutlines: 6 grid + 2 full; the 4 tuned
cells above were never retried - inferred: the oom-retry pass predates the tuned pass).
The summary report's "oom: 48" counts raw events including retry attempts, not distinct
cells; 12 cells are still missing an accuracy (6 unishape grid selections, hence 4 tuned
fraction_1.0 cells and 15-19 dataset coverage for some unishape arms).

## Summary of findings

1. (fact) The implementation matches the spec on every checked point (a)-(e); no bug was
   found in selection, retraining, splits, seeds or schedules.
2. (fact) Tuned underperforms pilot full exactly where the inner val is tiny and/or the
   selected best-epoch truncates the schedule: mantisv2 -0.0471 mean, worst TwoLeadECG
   -0.4286; moment-base -0.0027 mean; E2 moment-large -0.0202, unishape -0.0079.
3. (fact) The dominant cause is the best-epoch retrain length at the tie-break-favoured
   small lr (mean -0.0174 vs the same config trained to full length on 20% less data).
4. (inference) The E1 gate failure is therefore a property of the preregistered procedure
   (inner-val selection on 4-26 sample validation sets with a smallest-lr tie-break and
   best-epoch retraining), not of the code. Any fix is a design decision for the PI:
   e.g. minimum-epoch floors for retrains, tie-breaks that prefer the pilot recipe, or
   reporting the tuned arm with the schedule kept at the selected config length.
5. (fact) 48 oom events / 40 distinct cells / 12 unresolved cells, all unishape E2; the
   4 tuned unishape oom cells were never grad-ckpt retried.
