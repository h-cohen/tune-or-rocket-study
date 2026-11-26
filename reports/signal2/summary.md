# Phase 1 signal2 summary (E1-E3)

Exploratory data. Accuracy on the held-out 30% of the TRAIN split only; the official test split is never read. Gate verdicts are computed mechanically from the fixed thresholds of the spec. No interpretation.

## Counts

- signal2 cells (deduplicated): 1674
- Ok cells with accuracy: 1626
- Ok cells without accuracy: 0
- Datasets: 20 (Car, DistalPhalanxOutlineAgeGroup, ElectricDevices, FreezerRegularTrain, GunPoint, GunPointAgeSpan, HandOutlines, Lightning2, MiddlePhalanxOutlineAgeGroup, MixedShapesRegularTrain, ScreenType, SemgHandGenderCh2, SemgHandSubjectCh2, ToeSegmentation2, TwoLeadECG, TwoPatterns, UWaveGestureLibraryAll, UWaveGestureLibraryX, UWaveGestureLibraryZ, WormsTwoClass)
- Cells by experiment: {'E1': 560, 'E2': 514, 'E3': 600}
- Failed/missing cells by status:
  - oom: 48

## E2 model status

| model | status |
|---|---|
| moment-large | loaded |
| unishape | loaded |

## Per-arm mean Δ vs model-free references

Δ is per dataset over seed-matched pilot records, then averaged over datasets. W/T/L counts per dataset at ±0.01.

| exp | model | arm | budget | reference | mean Δ | across-dataset SD | W | T | L | n datasets |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|
| E1 | mantisv2 | grid | fraction_1.0 | mr_hydra | -0.0144 | 0.0552 | 3 | 6 | 11 | 20 |
| E1 | mantisv2 | grid | fraction_1.0 | rocketpfn | -0.0342 | 0.0519 | 1 | 8 | 11 | 20 |
| E1 | mantisv2 | grid | per_class_5 | mr_hydra | -0.0320 | 0.1086 | 6 | 2 | 12 | 20 |
| E1 | mantisv2 | grid | per_class_5 | rocketpfn | -0.0346 | 0.0833 | 4 | 6 | 10 | 20 |
| E1 | mantisv2 | tuned | fraction_1.0 | mr_hydra | -0.0552 | 0.0729 | 2 | 4 | 14 | 20 |
| E1 | mantisv2 | tuned | fraction_1.0 | rocketpfn | -0.0751 | 0.1083 | 1 | 4 | 15 | 20 |
| E1 | mantisv2 | tuned | per_class_5 | mr_hydra | -0.0653 | 0.1157 | 5 | 2 | 13 | 20 |
| E1 | mantisv2 | tuned | per_class_5 | rocketpfn | -0.0679 | 0.1221 | 4 | 3 | 13 | 20 |
| E1 | moment-base | grid | fraction_1.0 | mr_hydra | -0.0571 | 0.0714 | 1 | 6 | 13 | 20 |
| E1 | moment-base | grid | fraction_1.0 | rocketpfn | -0.0770 | 0.0891 | 1 | 6 | 13 | 20 |
| E1 | moment-base | grid | per_class_5 | mr_hydra | -0.0738 | 0.1086 | 3 | 3 | 14 | 20 |
| E1 | moment-base | grid | per_class_5 | rocketpfn | -0.0764 | 0.0972 | 2 | 4 | 14 | 20 |
| E1 | moment-base | tuned | fraction_1.0 | mr_hydra | -0.0425 | 0.0596 | 2 | 6 | 12 | 20 |
| E1 | moment-base | tuned | fraction_1.0 | rocketpfn | -0.0623 | 0.0669 | 2 | 5 | 13 | 20 |
| E1 | moment-base | tuned | per_class_5 | mr_hydra | -0.1638 | 0.1952 | 3 | 2 | 15 | 20 |
| E1 | moment-base | tuned | per_class_5 | rocketpfn | -0.1664 | 0.1773 | 2 | 2 | 16 | 20 |
| E2 | moment-large | full | fraction_1.0 | mr_hydra | -0.0429 | 0.0734 | 2 | 6 | 12 | 20 |
| E2 | moment-large | full | fraction_1.0 | rocketpfn | -0.0628 | 0.0851 | 1 | 6 | 13 | 20 |
| E2 | moment-large | full | per_class_5 | mr_hydra | -0.0686 | 0.1091 | 3 | 2 | 15 | 20 |
| E2 | moment-large | full | per_class_5 | rocketpfn | -0.0712 | 0.1208 | 6 | 2 | 12 | 20 |
| E2 | moment-large | grid | fraction_1.0 | mr_hydra | -0.0804 | 0.0962 | 1 | 3 | 16 | 20 |
| E2 | moment-large | grid | fraction_1.0 | rocketpfn | -0.1002 | 0.1147 | 1 | 4 | 15 | 20 |
| E2 | moment-large | probe | fraction_1.0 | mr_hydra | -0.0440 | 0.0939 | 2 | 6 | 12 | 20 |
| E2 | moment-large | probe | fraction_1.0 | rocketpfn | -0.0639 | 0.0897 | 1 | 6 | 13 | 20 |
| E2 | moment-large | probe | per_class_5 | mr_hydra | -0.0766 | 0.1112 | 4 | 3 | 13 | 20 |
| E2 | moment-large | probe | per_class_5 | rocketpfn | -0.0792 | 0.1050 | 4 | 2 | 14 | 20 |
| E2 | moment-large | tuned | fraction_1.0 | mr_hydra | -0.0630 | 0.0971 | 2 | 2 | 16 | 20 |
| E2 | moment-large | tuned | fraction_1.0 | rocketpfn | -0.0829 | 0.1057 | 1 | 3 | 16 | 20 |
| E2 | moment-large | tuned | per_class_5 | mr_hydra | -0.1419 | 0.1681 | 4 | 1 | 15 | 20 |
| E2 | moment-large | tuned | per_class_5 | rocketpfn | -0.1445 | 0.1675 | 3 | 2 | 15 | 20 |
| E2 | unishape | full | fraction_1.0 | mr_hydra | -0.0488 | 0.0513 | 1 | 5 | 13 | 19 |
| E2 | unishape | full | fraction_1.0 | rocketpfn | -0.0694 | 0.0796 | 1 | 4 | 14 | 19 |
| E2 | unishape | full | per_class_5 | mr_hydra | -0.0658 | 0.1246 | 3 | 5 | 11 | 19 |
| E2 | unishape | full | per_class_5 | rocketpfn | -0.0659 | 0.1217 | 5 | 4 | 10 | 19 |
| E2 | unishape | grid | fraction_1.0 | mr_hydra | -0.0758 | 0.0697 | 0 | 3 | 16 | 19 |
| E2 | unishape | grid | fraction_1.0 | rocketpfn | -0.0964 | 0.0870 | 0 | 3 | 16 | 19 |
| E2 | unishape | probe | fraction_1.0 | mr_hydra | -0.0708 | 0.0815 | 2 | 2 | 16 | 20 |
| E2 | unishape | probe | fraction_1.0 | rocketpfn | -0.0907 | 0.1043 | 1 | 2 | 17 | 20 |
| E2 | unishape | probe | per_class_5 | mr_hydra | -0.1020 | 0.1268 | 3 | 0 | 17 | 20 |
| E2 | unishape | probe | per_class_5 | rocketpfn | -0.1046 | 0.1281 | 2 | 0 | 18 | 20 |
| E2 | unishape | tuned | fraction_1.0 | mr_hydra | -0.0509 | 0.0889 | 1 | 4 | 10 | 15 |
| E2 | unishape | tuned | fraction_1.0 | rocketpfn | -0.0738 | 0.0792 | 0 | 3 | 12 | 15 |
| E2 | unishape | tuned | per_class_5 | mr_hydra | -0.0758 | 0.1311 | 4 | 1 | 14 | 19 |
| E2 | unishape | tuned | per_class_5 | rocketpfn | -0.0759 | 0.1370 | 5 | 1 | 13 | 19 |
| E3 | chronos-bolt-base | probe_random | fraction_1.0 | mr_hydra | -0.1706 | 0.1169 | 0 | 3 | 17 | 20 |
| E3 | chronos-bolt-base | probe_random | fraction_1.0 | rocketpfn | -0.1907 | 0.1211 | 0 | 2 | 18 | 20 |
| E3 | chronos-bolt-base | probe_random | per_class_5 | mr_hydra | -0.2122 | 0.1662 | 0 | 1 | 19 | 20 |
| E3 | chronos-bolt-base | probe_random | per_class_5 | rocketpfn | -0.2143 | 0.1434 | 0 | 1 | 19 | 20 |
| E3 | mantisv2 | probe_random | fraction_1.0 | mr_hydra | -0.0538 | 0.0793 | 2 | 3 | 15 | 20 |
| E3 | mantisv2 | probe_random | fraction_1.0 | rocketpfn | -0.0739 | 0.0867 | 1 | 3 | 16 | 20 |
| E3 | mantisv2 | probe_random | per_class_5 | mr_hydra | -0.0790 | 0.0945 | 2 | 1 | 17 | 20 |
| E3 | mantisv2 | probe_random | per_class_5 | rocketpfn | -0.0811 | 0.0807 | 2 | 1 | 17 | 20 |
| E3 | moment-base | probe_random | fraction_1.0 | mr_hydra | -0.1197 | 0.0870 | 0 | 2 | 18 | 20 |
| E3 | moment-base | probe_random | fraction_1.0 | rocketpfn | -0.1398 | 0.1076 | 0 | 1 | 19 | 20 |
| E3 | moment-base | probe_random | per_class_5 | mr_hydra | -0.1431 | 0.1026 | 1 | 1 | 18 | 20 |
| E3 | moment-base | probe_random | per_class_5 | rocketpfn | -0.1452 | 0.1008 | 1 | 0 | 19 | 20 |
| E3 | moment-large | probe_random | fraction_1.0 | mr_hydra | -0.1270 | 0.1023 | 0 | 2 | 18 | 20 |
| E3 | moment-large | probe_random | fraction_1.0 | rocketpfn | -0.1471 | 0.1211 | 0 | 1 | 19 | 20 |
| E3 | moment-large | probe_random | per_class_5 | mr_hydra | -0.1517 | 0.1047 | 1 | 1 | 18 | 20 |
| E3 | moment-large | probe_random | per_class_5 | rocketpfn | -0.1538 | 0.1069 | 0 | 2 | 18 | 20 |
| E3 | unishape | probe_random | fraction_1.0 | mr_hydra | -0.0811 | 0.0697 | 0 | 5 | 15 | 20 |
| E3 | unishape | probe_random | fraction_1.0 | rocketpfn | -0.1012 | 0.0789 | 0 | 4 | 16 | 20 |
| E3 | unishape | probe_random | per_class_5 | mr_hydra | -0.1052 | 0.1045 | 1 | 0 | 19 | 20 |
| E3 | unishape | probe_random | per_class_5 | rocketpfn | -0.1073 | 0.0973 | 2 | 1 | 17 | 20 |

## E1 gate detail (mantisv2, tuned, fraction_1.0, seed-0 references)

| dataset | tuned | best-free | Δ |
|---|---:|---:|---:|
| Car | 0.8333 | 1.0000 | -0.1667 |
| DistalPhalanxOutlineAgeGroup | 0.8417 | 0.8750 | -0.0333 |
| ElectricDevices | 0.9059 | 0.9197 | -0.0138 |
| FreezerRegularTrain | 0.8636 | 0.9773 | -0.1136 |
| GunPoint | 1.0000 | 1.0000 | +0.0000 |
| GunPointAgeSpan | 0.9500 | 0.9750 | -0.0250 |
| HandOutlines | 0.9467 | 0.9800 | -0.0333 |
| Lightning2 | 0.7222 | 0.9444 | -0.2222 |
| MiddlePhalanxOutlineAgeGroup | 0.7479 | 0.7815 | -0.0336 |
| MixedShapesRegularTrain | 0.9733 | 0.9933 | -0.0200 |
| ScreenType | 0.6140 | 0.8421 | -0.2281 |
| SemgHandGenderCh2 | 0.8778 | 0.9667 | -0.0889 |
| SemgHandSubjectCh2 | 0.9037 | 0.9407 | -0.0370 |
| ToeSegmentation2 | 0.8000 | 0.9000 | -0.1000 |
| TwoLeadECG | 0.5714 | 1.0000 | -0.4286 |
| TwoPatterns | 0.9933 | 1.0000 | -0.0067 |
| UWaveGestureLibraryAll | 0.9480 | 0.9703 | -0.0223 |
| UWaveGestureLibraryX | 0.8290 | 0.8810 | -0.0520 |
| UWaveGestureLibraryZ | 0.7807 | 0.7658 | +0.0149 |
| WormsTwoClass | 0.7091 | 0.7091 | +0.0000 |

## E2 gate detail

| model | arm | budget | mean Δ vs rocketpfn | n datasets |
|---|---|---|---:|---:|
| moment-large | full | fraction_1.0 | -0.0628 | 20 |
| moment-large | full | per_class_5 | -0.0712 | 20 |
| moment-large | tuned | fraction_1.0 | -0.0829 | 20 |
| moment-large | tuned | per_class_5 | -0.1445 | 20 |
| unishape | full | fraction_1.0 | -0.0694 | 19 |
| unishape | full | per_class_5 | -0.0659 | 19 |
| unishape | tuned | fraction_1.0 | -0.0738 | 15 |
| unishape | tuned | per_class_5 | -0.0759 | 19 |

## E3 gate detail

Gap pairs each probe_random record with the probe record of the same model, dataset, budget and seed (pilot probe for the E1/E3 base models, E2 probe for E2 models).

| model | mean pretrained probe | mean probe_random | gap (pretrained - random) | n pairs |
|---|---:|---:|---:|---:|
| chronos-bolt-base | 0.7825 | 0.6405 | 0.1420 | 120 |
| mantisv2 | 0.7721 | 0.7655 | 0.0066 | 120 |
| moment-base | 0.7560 | 0.7005 | 0.0555 | 120 |
| moment-large | 0.7746 | 0.6926 | 0.0768 | 40 |
| unishape | 0.7485 | 0.7388 | 0.0137 | 40 |

## Oracle over the 6 configs (optimistic; never used for a gate)

| model | dataset | best lr | epoch multiple | best accuracy | best-free | Δ |
|---|---|---:|---:|---:|---:|---:|
| mantisv2 | Car | 0.0003 | 1 | 0.8333 | 1.0000 | -0.1667 |
| mantisv2 | DistalPhalanxOutlineAgeGroup | 0.0003 | 3 | 0.8667 | 0.8750 | -0.0083 |
| mantisv2 | ElectricDevices | 0.0003 | 3 | 0.9047 | 0.9197 | -0.0149 |
| mantisv2 | FreezerRegularTrain | 3e-05 | 1 | 0.9773 | 0.9773 | 0.0000 |
| mantisv2 | GunPoint | 3e-05 | 1 | 1.0000 | 1.0000 | 0.0000 |
| mantisv2 | GunPointAgeSpan | 3e-05 | 1 | 1.0000 | 0.9750 | 0.0250 |
| mantisv2 | HandOutlines | 0.0001 | 1 | 0.9533 | 0.9800 | -0.0267 |
| mantisv2 | Lightning2 | 0.0003 | 3 | 1.0000 | 0.9444 | 0.0556 |
| mantisv2 | MiddlePhalanxOutlineAgeGroup | 3e-05 | 3 | 0.7815 | 0.7815 | 0.0000 |
| mantisv2 | MixedShapesRegularTrain | 0.0001 | 1 | 0.9800 | 0.9933 | -0.0133 |
| mantisv2 | ScreenType | 3e-05 | 3 | 0.6842 | 0.8421 | -0.1579 |
| mantisv2 | SemgHandGenderCh2 | 3e-05 | 3 | 0.9222 | 0.9667 | -0.0444 |
| mantisv2 | SemgHandSubjectCh2 | 0.0003 | 1 | 0.8815 | 0.9407 | -0.0593 |
| mantisv2 | ToeSegmentation2 | 3e-05 | 1 | 0.9000 | 0.9000 | 0.0000 |
| mantisv2 | TwoLeadECG | 3e-05 | 1 | 1.0000 | 1.0000 | 0.0000 |
| mantisv2 | TwoPatterns | 0.0001 | 1 | 1.0000 | 1.0000 | 0.0000 |
| mantisv2 | UWaveGestureLibraryAll | 0.0001 | 3 | 0.9628 | 0.9703 | -0.0074 |
| mantisv2 | UWaveGestureLibraryX | 0.0003 | 1 | 0.8439 | 0.8810 | -0.0372 |
| mantisv2 | UWaveGestureLibraryZ | 0.0001 | 3 | 0.7918 | 0.7658 | 0.0260 |
| mantisv2 | WormsTwoClass | 0.0001 | 1 | 0.7273 | 0.7091 | 0.0182 |
| moment-base | Car | 0.0001 | 1 | 0.7778 | 1.0000 | -0.2222 |
| moment-base | DistalPhalanxOutlineAgeGroup | 0.0003 | 3 | 0.8667 | 0.8750 | -0.0083 |
| moment-base | ElectricDevices | 0.0001 | 1 | 0.8524 | 0.9197 | -0.0672 |
| moment-base | FreezerRegularTrain | 3e-05 | 1 | 1.0000 | 0.9773 | 0.0227 |
| moment-base | GunPoint | 3e-05 | 1 | 1.0000 | 1.0000 | 0.0000 |
| moment-base | GunPointAgeSpan | 0.0001 | 3 | 0.9750 | 0.9750 | 0.0000 |
| moment-base | HandOutlines | 0.0001 | 3 | 0.9600 | 0.9800 | -0.0200 |
| moment-base | Lightning2 | 3e-05 | 1 | 0.8889 | 0.9444 | -0.0556 |
| moment-base | MiddlePhalanxOutlineAgeGroup | 0.0001 | 1 | 0.8067 | 0.7815 | 0.0252 |
| moment-base | MixedShapesRegularTrain | 0.0003 | 3 | 0.9333 | 0.9933 | -0.0600 |
| moment-base | ScreenType | 3e-05 | 3 | 0.6316 | 0.8421 | -0.2105 |
| moment-base | SemgHandGenderCh2 | 3e-05 | 3 | 0.8222 | 0.9667 | -0.1444 |
| moment-base | SemgHandSubjectCh2 | 3e-05 | 1 | 0.8000 | 0.9407 | -0.1407 |
| moment-base | ToeSegmentation2 | 3e-05 | 1 | 0.9000 | 0.9000 | 0.0000 |
| moment-base | TwoLeadECG | 3e-05 | 1 | 0.8571 | 1.0000 | -0.1429 |
| moment-base | TwoPatterns | 3e-05 | 1 | 1.0000 | 1.0000 | 0.0000 |
| moment-base | UWaveGestureLibraryAll | 0.0001 | 1 | 0.9591 | 0.9703 | -0.0112 |
| moment-base | UWaveGestureLibraryX | 0.0001 | 1 | 0.8216 | 0.8810 | -0.0595 |
| moment-base | UWaveGestureLibraryZ | 0.0003 | 3 | 0.7361 | 0.7658 | -0.0297 |
| moment-base | WormsTwoClass | 3e-05 | 1 | 0.7455 | 0.7091 | 0.0364 |
| moment-large | Car | 0.0001 | 1 | 0.8889 | 1.0000 | -0.1111 |
| moment-large | DistalPhalanxOutlineAgeGroup | 0.0003 | 1 | 0.8500 | 0.8750 | -0.0250 |
| moment-large | ElectricDevices | 0.0001 | 1 | 0.8412 | 0.9197 | -0.0784 |
| moment-large | FreezerRegularTrain | 3e-05 | 1 | 1.0000 | 0.9773 | 0.0227 |
| moment-large | GunPoint | 3e-05 | 1 | 1.0000 | 1.0000 | 0.0000 |
| moment-large | GunPointAgeSpan | 3e-05 | 1 | 0.9750 | 0.9750 | 0.0000 |
| moment-large | HandOutlines | 3e-05 | 3 | 0.9133 | 0.9800 | -0.0667 |
| moment-large | Lightning2 | 3e-05 | 1 | 0.8889 | 0.9444 | -0.0556 |
| moment-large | MiddlePhalanxOutlineAgeGroup | 0.0003 | 3 | 0.8067 | 0.7815 | 0.0252 |
| moment-large | MixedShapesRegularTrain | 3e-05 | 3 | 0.9333 | 0.9933 | -0.0600 |
| moment-large | ScreenType | 3e-05 | 3 | 0.5526 | 0.8421 | -0.2895 |
| moment-large | SemgHandGenderCh2 | 3e-05 | 3 | 0.8667 | 0.9667 | -0.1000 |
| moment-large | SemgHandSubjectCh2 | 3e-05 | 1 | 0.8296 | 0.9407 | -0.1111 |
| moment-large | ToeSegmentation2 | 0.0001 | 1 | 0.9000 | 0.9000 | 0.0000 |
| moment-large | TwoLeadECG | 3e-05 | 1 | 0.8571 | 1.0000 | -0.1429 |
| moment-large | TwoPatterns | 3e-05 | 1 | 1.0000 | 1.0000 | 0.0000 |
| moment-large | UWaveGestureLibraryAll | 0.0003 | 1 | 0.9554 | 0.9703 | -0.0149 |
| moment-large | UWaveGestureLibraryX | 0.0003 | 1 | 0.8290 | 0.8810 | -0.0520 |
| moment-large | UWaveGestureLibraryZ | 0.0001 | 3 | 0.7398 | 0.7658 | -0.0260 |
| moment-large | WormsTwoClass | 0.0003 | 3 | 0.7273 | 0.7091 | 0.0182 |
| unishape | Car | 3e-05 | 3 | 0.8333 | 1.0000 | -0.1667 |
| unishape | DistalPhalanxOutlineAgeGroup | 0.0001 | 1 | 0.8750 | 0.8750 | 0.0000 |
| unishape | ElectricDevices | 0.0003 | 3 | 0.8782 | 0.9197 | -0.0415 |
| unishape | FreezerRegularTrain | 0.0003 | 3 | 1.0000 | 0.9773 | 0.0227 |
| unishape | GunPoint | 3e-05 | 1 | 1.0000 | 1.0000 | 0.0000 |
| unishape | GunPointAgeSpan | 0.0001 | 1 | 1.0000 | 0.9750 | 0.0250 |
| unishape | Lightning2 | 3e-05 | 1 | 0.8333 | 0.9444 | -0.1111 |
| unishape | MiddlePhalanxOutlineAgeGroup | 0.0001 | 1 | 0.7815 | 0.7815 | 0.0000 |
| unishape | MixedShapesRegularTrain | 0.0003 | 1 | 0.9733 | 0.9933 | -0.0200 |
| unishape | ScreenType | 0.0003 | 3 | 0.6930 | 0.8421 | -0.1491 |
| unishape | SemgHandGenderCh2 | 0.0001 | 3 | 0.9444 | 0.9667 | -0.0222 |
| unishape | SemgHandSubjectCh2 | 0.0003 | 3 | 0.9481 | 0.9407 | 0.0074 |
| unishape | ToeSegmentation2 | 3e-05 | 1 | 0.8000 | 0.9000 | -0.1000 |
| unishape | TwoLeadECG | 3e-05 | 1 | 0.7143 | 1.0000 | -0.2857 |
| unishape | TwoPatterns | 0.0003 | 3 | 0.9967 | 1.0000 | -0.0033 |
| unishape | UWaveGestureLibraryAll | 0.0003 | 3 | 0.9591 | 0.9703 | -0.0112 |
| unishape | UWaveGestureLibraryX | 0.0001 | 3 | 0.8736 | 0.8810 | -0.0074 |
| unishape | UWaveGestureLibraryZ | 0.0003 | 3 | 0.7844 | 0.7658 | 0.0186 |
| unishape | WormsTwoClass | 0.0003 | 1 | 0.7091 | 0.7091 | 0.0000 |

## Cost per arm

| exp | model | arm | GPU-hours | max peak GPU memory (MiB) | cells |
|---|---|---|---:|---:|---:|
| E1 | mantisv2 | grid | 3.3873 | 648.1235 | 240 |
| E1 | mantisv2 | tuned | 0.2849 | 648.1245 | 40 |
| E1 | moment-base | grid | 8.0099 | 2647.8638 | 240 |
| E1 | moment-base | tuned | 0.6964 | 2643.8823 | 40 |
| E2 | moment-large | full | 2.1030 | 8544.5396 | 40 |
| E2 | moment-large | grid | 17.2933 | 8541.3325 | 120 |
| E2 | moment-large | probe | 0.3621 | 2365.8555 | 40 |
| E2 | moment-large | tuned | 1.5001 | 8544.5396 | 40 |
| E2 | unishape | full | 0.7045 | 10254.4346 | 46 |
| E2 | unishape | grid | 5.7067 | 10211.9263 | 150 |
| E2 | unishape | probe | 0.1565 | 9328.1841 | 40 |
| E2 | unishape | tuned | 0.5789 | 10254.4346 | 38 |
| E3 | chronos-bolt-base | probe_random | 1.4093 | 1968.9609 | 120 |
| E3 | mantisv2 | probe_random | 0.5652 | 558.4448 | 120 |
| E3 | moment-base | probe_random | 1.3199 | 1150.6890 | 120 |
| E3 | moment-large | probe_random | 1.5620 | 2366.8555 | 120 |
| E3 | unishape | probe_random | 0.3335 | 9412.9341 | 120 |

## Gate verdicts (fixed thresholds, mechanical)

- **E1:** FAIL (mean Δ -0.0805 vs threshold -0.011; 1 wins > +0.01, need 8)
- **E2:** FAIL (best mean Δ -0.0628 vs threshold -0.005)
- **E3:** PASS (gap spread 0.1354 vs +0.050; random-init probe minus mr_hydra mean -0.1243, tolerance ±0.020)
