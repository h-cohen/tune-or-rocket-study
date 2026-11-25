# Pilot per-dataset win counts

Exploratory pilot data only (accuracy on a held-out 30% of the TRAIN split). Means are averages of the 3 seed accuracies per (dataset, budget, model, arm) from `reports/pilot/cells.csv`, computed exactly from the recorded decimal values and rounded to 4 decimals for display. Win: Δ > +0.0100; tie: −0.0100 ≤ Δ ≤ +0.0100; loss: Δ < −0.0100; deltas within 1e-9 of either boundary count as ties (finite-decimal representation noise; observed deviations ~1e-16). Training-free rows use `model=none`. Ties for best FM are broken in the order (mantisv2, moment-base, chronos-bolt-base) × (full, lora, ft_tabpfn); ties for best training-free are broken mr_hydra before rocketpfn.

## A. FM arm vs training-free reference (per dataset)

Δ = arm_mean − ref_mean; counts over the 20 datasets.

| budget | model | arm | ref | datasets | win | tie | loss |
|---|---|---|---|---:|---:|---:|---:|
| per_class_5 | mantisv2 | full | mr_hydra | 20 | 5 | 1 | 14 |
| per_class_5 | mantisv2 | full | rocketpfn | 20 | 4 | 2 | 14 |
| per_class_5 | mantisv2 | lora | mr_hydra | 20 | 3 | 3 | 14 |
| per_class_5 | mantisv2 | lora | rocketpfn | 20 | 4 | 3 | 13 |
| per_class_5 | mantisv2 | head | mr_hydra | 20 | 2 | 3 | 15 |
| per_class_5 | mantisv2 | head | rocketpfn | 20 | 3 | 1 | 16 |
| per_class_5 | mantisv2 | probe | mr_hydra | 20 | 2 | 1 | 17 |
| per_class_5 | mantisv2 | probe | rocketpfn | 20 | 4 | 0 | 16 |
| per_class_5 | mantisv2 | scratch | mr_hydra | 20 | 3 | 3 | 14 |
| per_class_5 | mantisv2 | scratch | rocketpfn | 20 | 4 | 3 | 13 |
| per_class_5 | mantisv2 | ft_tabpfn | mr_hydra | 20 | 5 | 2 | 13 |
| per_class_5 | mantisv2 | ft_tabpfn | rocketpfn | 20 | 4 | 3 | 13 |
| per_class_5 | moment-base | full | mr_hydra | 20 | 4 | 1 | 15 |
| per_class_5 | moment-base | full | rocketpfn | 20 | 3 | 5 | 12 |
| per_class_5 | moment-base | lora | mr_hydra | 20 | 4 | 2 | 14 |
| per_class_5 | moment-base | lora | rocketpfn | 20 | 3 | 2 | 15 |
| per_class_5 | moment-base | head | mr_hydra | 20 | 2 | 1 | 17 |
| per_class_5 | moment-base | head | rocketpfn | 20 | 3 | 0 | 17 |
| per_class_5 | moment-base | probe | mr_hydra | 20 | 2 | 2 | 16 |
| per_class_5 | moment-base | probe | rocketpfn | 20 | 1 | 0 | 19 |
| per_class_5 | moment-base | scratch | mr_hydra | 20 | 2 | 1 | 17 |
| per_class_5 | moment-base | scratch | rocketpfn | 20 | 1 | 0 | 19 |
| per_class_5 | moment-base | ft_tabpfn | mr_hydra | 20 | 4 | 0 | 16 |
| per_class_5 | moment-base | ft_tabpfn | rocketpfn | 20 | 3 | 5 | 12 |
| per_class_5 | chronos-bolt-base | full | mr_hydra | 20 | 1 | 5 | 14 |
| per_class_5 | chronos-bolt-base | full | rocketpfn | 20 | 1 | 1 | 18 |
| per_class_5 | chronos-bolt-base | lora | mr_hydra | 20 | 3 | 3 | 14 |
| per_class_5 | chronos-bolt-base | lora | rocketpfn | 20 | 3 | 2 | 15 |
| per_class_5 | chronos-bolt-base | head | mr_hydra | 20 | 2 | 3 | 15 |
| per_class_5 | chronos-bolt-base | head | rocketpfn | 20 | 2 | 1 | 17 |
| per_class_5 | chronos-bolt-base | probe | mr_hydra | 20 | 3 | 0 | 17 |
| per_class_5 | chronos-bolt-base | probe | rocketpfn | 20 | 4 | 1 | 15 |
| per_class_5 | chronos-bolt-base | scratch | mr_hydra | 20 | 2 | 0 | 18 |
| per_class_5 | chronos-bolt-base | scratch | rocketpfn | 20 | 1 | 1 | 18 |
| per_class_5 | chronos-bolt-base | ft_tabpfn | mr_hydra | 20 | 1 | 5 | 14 |
| per_class_5 | chronos-bolt-base | ft_tabpfn | rocketpfn | 20 | 1 | 2 | 17 |
| fraction_1.0 | mantisv2 | full | mr_hydra | 20 | 7 | 6 | 7 |
| fraction_1.0 | mantisv2 | full | rocketpfn | 20 | 4 | 7 | 9 |
| fraction_1.0 | mantisv2 | lora | mr_hydra | 20 | 3 | 5 | 12 |
| fraction_1.0 | mantisv2 | lora | rocketpfn | 20 | 2 | 6 | 12 |
| fraction_1.0 | mantisv2 | head | mr_hydra | 20 | 1 | 3 | 16 |
| fraction_1.0 | mantisv2 | head | rocketpfn | 20 | 0 | 4 | 16 |
| fraction_1.0 | mantisv2 | probe | mr_hydra | 20 | 3 | 3 | 14 |
| fraction_1.0 | mantisv2 | probe | rocketpfn | 20 | 2 | 5 | 13 |
| fraction_1.0 | mantisv2 | scratch | mr_hydra | 20 | 4 | 4 | 12 |
| fraction_1.0 | mantisv2 | scratch | rocketpfn | 20 | 2 | 3 | 15 |
| fraction_1.0 | mantisv2 | ft_tabpfn | mr_hydra | 20 | 4 | 8 | 8 |
| fraction_1.0 | mantisv2 | ft_tabpfn | rocketpfn | 20 | 3 | 7 | 10 |
| fraction_1.0 | moment-base | full | mr_hydra | 20 | 3 | 3 | 14 |
| fraction_1.0 | moment-base | full | rocketpfn | 20 | 1 | 5 | 14 |
| fraction_1.0 | moment-base | lora | mr_hydra | 20 | 2 | 5 | 13 |
| fraction_1.0 | moment-base | lora | rocketpfn | 20 | 2 | 3 | 15 |
| fraction_1.0 | moment-base | head | mr_hydra | 20 | 0 | 2 | 18 |
| fraction_1.0 | moment-base | head | rocketpfn | 20 | 0 | 2 | 18 |
| fraction_1.0 | moment-base | probe | mr_hydra | 20 | 1 | 6 | 13 |
| fraction_1.0 | moment-base | probe | rocketpfn | 20 | 1 | 4 | 15 |
| fraction_1.0 | moment-base | scratch | mr_hydra | 20 | 1 | 2 | 17 |
| fraction_1.0 | moment-base | scratch | rocketpfn | 20 | 1 | 2 | 17 |
| fraction_1.0 | moment-base | ft_tabpfn | mr_hydra | 20 | 3 | 3 | 14 |
| fraction_1.0 | moment-base | ft_tabpfn | rocketpfn | 20 | 1 | 6 | 13 |
| fraction_1.0 | chronos-bolt-base | full | mr_hydra | 20 | 3 | 6 | 11 |
| fraction_1.0 | chronos-bolt-base | full | rocketpfn | 20 | 1 | 6 | 13 |
| fraction_1.0 | chronos-bolt-base | lora | mr_hydra | 20 | 2 | 9 | 9 |
| fraction_1.0 | chronos-bolt-base | lora | rocketpfn | 20 | 2 | 5 | 13 |
| fraction_1.0 | chronos-bolt-base | head | mr_hydra | 20 | 1 | 2 | 17 |
| fraction_1.0 | chronos-bolt-base | head | rocketpfn | 20 | 1 | 0 | 19 |
| fraction_1.0 | chronos-bolt-base | probe | mr_hydra | 20 | 1 | 4 | 15 |
| fraction_1.0 | chronos-bolt-base | probe | rocketpfn | 20 | 0 | 5 | 15 |
| fraction_1.0 | chronos-bolt-base | scratch | mr_hydra | 20 | 0 | 1 | 19 |
| fraction_1.0 | chronos-bolt-base | scratch | rocketpfn | 20 | 0 | 1 | 19 |
| fraction_1.0 | chronos-bolt-base | ft_tabpfn | mr_hydra | 20 | 4 | 6 | 10 |
| fraction_1.0 | chronos-bolt-base | ft_tabpfn | rocketpfn | 20 | 2 | 5 | 13 |

## B. Best FM vs best training-free, per dataset

Best FM = max over 3 models × {full, lora, ft_tabpfn}; best free = max(mr_hydra, rocketpfn); Δ = best FM − best free.

### per_class_5

| budget | dataset | n_classes | n_train | best FM (model/arm) | best FM mean | best free (arm) | best free mean | Δ | verdict |
|---|---|---:|---:|---|---:|---|---:|---:|---|
| per_class_5 | Car | 4 | 20 | mantisv2/lora | 0.8333 | mr_hydra | 0.9074 | -0.0741 | loss |
| per_class_5 | DistalPhalanxOutlineAgeGroup | 3 | 15 | chronos-bolt-base/full | 0.8389 | mr_hydra | 0.8361 | 0.0028 | tie |
| per_class_5 | ElectricDevices | 7 | 35 | mantisv2/full | 0.5902 | rocketpfn | 0.6425 | -0.0523 | loss |
| per_class_5 | FreezerRegularTrain | 2 | 10 | mantisv2/ft_tabpfn | 0.8333 | rocketpfn | 0.9773 | -0.1439 | loss |
| per_class_5 | GunPoint | 2 | 10 | mantisv2/full | 1.0000 | mr_hydra | 1.0000 | 0.0000 | tie |
| per_class_5 | GunPointAgeSpan | 2 | 10 | mantisv2/lora | 0.9167 | rocketpfn | 0.8417 | 0.0750 | win |
| per_class_5 | HandOutlines | 2 | 10 | moment-base/ft_tabpfn | 0.8467 | rocketpfn | 0.8222 | 0.0244 | win |
| per_class_5 | Lightning2 | 2 | 10 | chronos-bolt-base/lora | 0.7407 | rocketpfn | 0.6296 | 0.1111 | win |
| per_class_5 | MiddlePhalanxOutlineAgeGroup | 3 | 15 | chronos-bolt-base/lora | 0.7199 | mr_hydra | 0.7227 | -0.0028 | tie |
| per_class_5 | MixedShapesRegularTrain | 5 | 25 | mantisv2/lora | 0.8467 | mr_hydra | 0.8844 | -0.0378 | loss |
| per_class_5 | ScreenType | 3 | 15 | chronos-bolt-base/lora | 0.4678 | rocketpfn | 0.4912 | -0.0234 | loss |
| per_class_5 | SemgHandGenderCh2 | 2 | 10 | chronos-bolt-base/ft_tabpfn | 0.6889 | rocketpfn | 0.7259 | -0.0370 | loss |
| per_class_5 | SemgHandSubjectCh2 | 5 | 25 | chronos-bolt-base/ft_tabpfn | 0.6173 | mr_hydra | 0.6667 | -0.0494 | loss |
| per_class_5 | ToeSegmentation2 | 2 | 10 | mantisv2/full | 0.9333 | rocketpfn | 0.8000 | 0.1333 | win |
| per_class_5 | TwoLeadECG | 2 | 10 | mantisv2/full | 1.0000 | rocketpfn | 1.0000 | 0.0000 | tie |
| per_class_5 | TwoPatterns | 4 | 20 | mantisv2/lora | 0.7656 | rocketpfn | 0.8367 | -0.0711 | loss |
| per_class_5 | UWaveGestureLibraryAll | 8 | 40 | chronos-bolt-base/lora | 0.8129 | mr_hydra | 0.9219 | -0.1090 | loss |
| per_class_5 | UWaveGestureLibraryX | 8 | 40 | moment-base/full | 0.6877 | mr_hydra | 0.7138 | -0.0260 | loss |
| per_class_5 | UWaveGestureLibraryZ | 8 | 40 | moment-base/full | 0.6121 | mr_hydra | 0.6444 | -0.0322 | loss |
| per_class_5 | WormsTwoClass | 2 | 10 | moment-base/full | 0.6788 | mr_hydra | 0.6909 | -0.0121 | loss |

**per_class_5 — best FM vs best free W/T/L: 4/4/12**

### fraction_1.0

| budget | dataset | n_classes | n_train | best FM (model/arm) | best FM mean | best free (arm) | best free mean | Δ | verdict |
|---|---|---:|---:|---|---:|---|---:|---:|---|
| fraction_1.0 | Car | 4 | 42 | mantisv2/full | 0.8889 | mr_hydra | 1.0000 | -0.1111 | loss |
| fraction_1.0 | DistalPhalanxOutlineAgeGroup | 3 | 280 | chronos-bolt-base/ft_tabpfn | 0.8556 | rocketpfn | 0.8778 | -0.0222 | loss |
| fraction_1.0 | ElectricDevices | 7 | 6249 | mantisv2/ft_tabpfn | 0.9014 | rocketpfn | 0.9198 | -0.0184 | loss |
| fraction_1.0 | FreezerRegularTrain | 2 | 106 | moment-base/full | 1.0000 | mr_hydra | 0.9773 | 0.0227 | win |
| fraction_1.0 | GunPoint | 2 | 35 | mantisv2/full | 1.0000 | mr_hydra | 1.0000 | 0.0000 | tie |
| fraction_1.0 | GunPointAgeSpan | 2 | 95 | mantisv2/full | 1.0000 | mr_hydra | 0.9750 | 0.0250 | win |
| fraction_1.0 | HandOutlines | 2 | 700 | mantisv2/full | 0.9633 | rocketpfn | 0.9778 | -0.0144 | loss |
| fraction_1.0 | Lightning2 | 2 | 42 | chronos-bolt-base/lora | 0.9259 | rocketpfn | 0.9444 | -0.0185 | loss |
| fraction_1.0 | MiddlePhalanxOutlineAgeGroup | 3 | 281 | mantisv2/full | 0.7983 | mr_hydra | 0.7871 | 0.0112 | win |
| fraction_1.0 | MixedShapesRegularTrain | 5 | 350 | mantisv2/ft_tabpfn | 0.9689 | mr_hydra | 0.9933 | -0.0244 | loss |
| fraction_1.0 | ScreenType | 3 | 261 | chronos-bolt-base/full | 0.7485 | rocketpfn | 0.8363 | -0.0877 | loss |
| fraction_1.0 | SemgHandGenderCh2 | 2 | 210 | mantisv2/full | 0.9407 | rocketpfn | 0.9667 | -0.0259 | loss |
| fraction_1.0 | SemgHandSubjectCh2 | 5 | 315 | mantisv2/full | 0.8889 | rocketpfn | 0.9358 | -0.0469 | loss |
| fraction_1.0 | ToeSegmentation2 | 2 | 26 | mantisv2/full | 0.9333 | mr_hydra | 0.9000 | 0.0333 | win |
| fraction_1.0 | TwoLeadECG | 2 | 16 | mantisv2/full | 1.0000 | rocketpfn | 1.0000 | 0.0000 | tie |
| fraction_1.0 | TwoPatterns | 4 | 700 | mantisv2/full | 1.0000 | mr_hydra | 1.0000 | 0.0000 | tie |
| fraction_1.0 | UWaveGestureLibraryAll | 8 | 627 | chronos-bolt-base/lora | 0.9653 | mr_hydra | 0.9703 | -0.0050 | tie |
| fraction_1.0 | UWaveGestureLibraryX | 8 | 627 | mantisv2/full | 0.8476 | mr_hydra | 0.8773 | -0.0297 | loss |
| fraction_1.0 | UWaveGestureLibraryZ | 8 | 627 | mantisv2/full | 0.7708 | rocketpfn | 0.7646 | 0.0062 | tie |
| fraction_1.0 | WormsTwoClass | 2 | 126 | mantisv2/lora | 0.7394 | rocketpfn | 0.7152 | 0.0242 | win |

**fraction_1.0 — best FM vs best free W/T/L: 5/5/10**

## C. Pretraining effect: full − scratch, per model

Δ = full_mean − scratch_mean per dataset; mean, median over the 20 datasets, and count with Δ > +0.0100.

| budget | model | mean Δ | median Δ | count Δ > 0.0100 |
|---|---|---:|---:|---:|
| per_class_5 | mantisv2 | 0.0109 | 0.0072 | 10 |
| per_class_5 | moment-base | 0.0889 | 0.0847 | 15 |
| per_class_5 | chronos-bolt-base | 0.1973 | 0.1928 | 16 |
| fraction_1.0 | mantisv2 | 0.0295 | 0.0216 | 12 |
| fraction_1.0 | moment-base | 0.0677 | 0.0457 | 15 |
| fraction_1.0 | chronos-bolt-base | 0.2729 | 0.2611 | 18 |

## D. Spearman correlation of best-FM Δ with dataset size and series length

| budget | Spearman(Δ, n_train) | Spearman(Δ, length) |
|---|---:|---:|
| per_class_5 | -0.5781 | -0.1375 |
| fraction_1.0 | -0.2309 | -0.3710 |
