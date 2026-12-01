# Phase 1 signal2 summary (E1-E3, E1b, E1c)

Exploratory data. Accuracy on the held-out 30% of the TRAIN split only; the official test split is never read. Gate verdicts are computed mechanically from the fixed thresholds of the spec. No interpretation.

## Counts

- signal2 cells (deduplicated): 3707
- Ok cells with accuracy: 3644
- Ok cells without accuracy: 0
- Datasets: 20 (Car, DistalPhalanxOutlineAgeGroup, ElectricDevices, FreezerRegularTrain, GunPoint, GunPointAgeSpan, HandOutlines, Lightning2, MiddlePhalanxOutlineAgeGroup, MixedShapesRegularTrain, ScreenType, SemgHandGenderCh2, SemgHandSubjectCh2, ToeSegmentation2, TwoLeadECG, TwoPatterns, UWaveGestureLibraryAll, UWaveGestureLibraryX, UWaveGestureLibraryZ, WormsTwoClass)
- Cells by experiment: {'E1': 560, 'E1b': 507, 'E1c': 480, 'E2': 600, 'E2b': 960, 'E3': 600}
- Failed/missing cells by status:
  - oom: 63
- OOM-accumulation recovered cells: 85 (extra.oom_accum; stage-split micro-batching: per-row stages per chunk, batch-coupled stages and the head full-batch; chunked stages redraw dropout masks)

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
| E1b | chronos-bolt-base | grid | fraction_1.0 | mr_hydra | -0.0377 | 0.0555 | 0 | 5 | 15 | 20 |
| E1b | chronos-bolt-base | grid | fraction_1.0 | rocketpfn | -0.0575 | 0.0601 | 0 | 5 | 15 | 20 |
| E1b | chronos-bolt-base | grid | per_class_5 | mr_hydra | -0.0795 | 0.1133 | 3 | 1 | 16 | 20 |
| E1b | chronos-bolt-base | grid | per_class_5 | rocketpfn | -0.0821 | 0.1066 | 3 | 2 | 15 | 20 |
| E1b | moment-large | grid | per_class_5 | mr_hydra | -0.0662 | 0.1008 | 4 | 2 | 14 | 20 |
| E1b | moment-large | grid | per_class_5 | rocketpfn | -0.0688 | 0.1101 | 5 | 2 | 13 | 20 |
| E1b | unishape | grid | per_class_5 | mr_hydra | -0.0642 | 0.1133 | 3 | 3 | 14 | 20 |
| E1b | unishape | grid | per_class_5 | rocketpfn | -0.0668 | 0.1104 | 4 | 0 | 16 | 20 |
| E1c | mantisv2 | grid | fraction_1.0 | mr_hydra | -0.0065 | 0.0444 | 4 | 7 | 9 | 20 |
| E1c | mantisv2 | grid | fraction_1.0 | rocketpfn | -0.0264 | 0.0523 | 3 | 6 | 11 | 20 |
| E1c | moment-base | grid | fraction_1.0 | mr_hydra | -0.0379 | 0.0606 | 2 | 5 | 13 | 20 |
| E1c | moment-base | grid | fraction_1.0 | rocketpfn | -0.0578 | 0.0735 | 2 | 5 | 13 | 20 |
| E1c | moment-large | grid | fraction_1.0 | mr_hydra | -0.0496 | 0.0884 | 3 | 4 | 13 | 20 |
| E1c | moment-large | grid | fraction_1.0 | rocketpfn | -0.0695 | 0.0938 | 2 | 4 | 14 | 20 |
| E1c | unishape | grid | fraction_1.0 | mr_hydra | -0.0517 | 0.0455 | 0 | 5 | 15 | 20 |
| E1c | unishape | grid | fraction_1.0 | rocketpfn | -0.0715 | 0.0688 | 0 | 3 | 17 | 20 |
| E2 | moment-large | ft_tabpfn | fraction_1.0 | mr_hydra | -0.0464 | 0.0746 | 1 | 7 | 12 | 20 |
| E2 | moment-large | ft_tabpfn | fraction_1.0 | rocketpfn | -0.0663 | 0.0874 | 0 | 7 | 13 | 20 |
| E2 | moment-large | ft_tabpfn | per_class_5 | mr_hydra | -0.0729 | 0.1080 | 4 | 2 | 14 | 20 |
| E2 | moment-large | ft_tabpfn | per_class_5 | rocketpfn | -0.0755 | 0.1193 | 6 | 0 | 14 | 20 |
| E2 | moment-large | full | fraction_1.0 | mr_hydra | -0.0483 | 0.0738 | 1 | 6 | 13 | 20 |
| E2 | moment-large | full | fraction_1.0 | rocketpfn | -0.0682 | 0.0864 | 0 | 7 | 13 | 20 |
| E2 | moment-large | full | per_class_5 | mr_hydra | -0.0750 | 0.1089 | 4 | 2 | 14 | 20 |
| E2 | moment-large | full | per_class_5 | rocketpfn | -0.0775 | 0.1198 | 5 | 2 | 13 | 20 |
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
| E2 | unishape | ft_tabpfn | fraction_1.0 | mr_hydra | -0.0293 | 0.0698 | 6 | 4 | 10 | 20 |
| E2 | unishape | ft_tabpfn | fraction_1.0 | rocketpfn | -0.0492 | 0.0804 | 4 | 4 | 12 | 20 |
| E2 | unishape | ft_tabpfn | per_class_5 | mr_hydra | -0.0925 | 0.1482 | 4 | 2 | 14 | 20 |
| E2 | unishape | ft_tabpfn | per_class_5 | rocketpfn | -0.0951 | 0.1205 | 2 | 2 | 16 | 20 |
| E2 | unishape | full | fraction_1.0 | mr_hydra | -0.0501 | 0.0503 | 1 | 5 | 14 | 20 |
| E2 | unishape | full | fraction_1.0 | rocketpfn | -0.0699 | 0.0775 | 1 | 4 | 15 | 20 |
| E2 | unishape | full | per_class_5 | mr_hydra | -0.0630 | 0.1219 | 3 | 5 | 12 | 20 |
| E2 | unishape | full | per_class_5 | rocketpfn | -0.0656 | 0.1184 | 5 | 4 | 11 | 20 |
| E2 | unishape | grid | fraction_1.0 | mr_hydra | -0.0765 | 0.0679 | 0 | 3 | 17 | 20 |
| E2 | unishape | grid | fraction_1.0 | rocketpfn | -0.0963 | 0.0846 | 0 | 3 | 17 | 20 |
| E2 | unishape | probe | fraction_1.0 | mr_hydra | -0.0708 | 0.0815 | 2 | 2 | 16 | 20 |
| E2 | unishape | probe | fraction_1.0 | rocketpfn | -0.0907 | 0.1043 | 1 | 2 | 17 | 20 |
| E2 | unishape | probe | per_class_5 | mr_hydra | -0.1020 | 0.1268 | 3 | 0 | 17 | 20 |
| E2 | unishape | probe | per_class_5 | rocketpfn | -0.1046 | 0.1281 | 2 | 0 | 18 | 20 |
| E2 | unishape | tuned | fraction_1.0 | mr_hydra | -0.0468 | 0.0810 | 2 | 4 | 14 | 20 |
| E2 | unishape | tuned | fraction_1.0 | rocketpfn | -0.0667 | 0.0738 | 0 | 4 | 16 | 20 |
| E2 | unishape | tuned | per_class_5 | mr_hydra | -0.0700 | 0.1302 | 5 | 1 | 14 | 20 |
| E2 | unishape | tuned | per_class_5 | rocketpfn | -0.0726 | 0.1341 | 5 | 1 | 14 | 20 |
| E2b | moment-large | ft_tabpfn | fraction_1.0 | mr_hydra | -0.0506 | 0.0896 | 2 | 5 | 13 | 20 |
| E2b | moment-large | ft_tabpfn | fraction_1.0 | rocketpfn | -0.0708 | 0.0967 | 2 | 4 | 14 | 20 |
| E2b | moment-large | ft_tabpfn | per_class_5 | mr_hydra | -0.0689 | 0.1107 | 3 | 2 | 15 | 20 |
| E2b | moment-large | ft_tabpfn | per_class_5 | rocketpfn | -0.0708 | 0.1011 | 2 | 3 | 15 | 20 |
| E2b | moment-large | full | fraction_1.0 | mr_hydra | -0.0500 | 0.0961 | 3 | 5 | 12 | 20 |
| E2b | moment-large | full | fraction_1.0 | rocketpfn | -0.0702 | 0.1005 | 2 | 4 | 14 | 20 |
| E2b | moment-large | full | per_class_5 | mr_hydra | -0.0791 | 0.1188 | 2 | 4 | 14 | 20 |
| E2b | moment-large | full | per_class_5 | rocketpfn | -0.0810 | 0.1120 | 3 | 3 | 14 | 20 |
| E2b | moment-large | head | fraction_1.0 | mr_hydra | -0.1920 | 0.1287 | 0 | 2 | 18 | 20 |
| E2b | moment-large | head | fraction_1.0 | rocketpfn | -0.2121 | 0.1295 | 0 | 2 | 18 | 20 |
| E2b | moment-large | head | per_class_5 | mr_hydra | -0.1305 | 0.1424 | 4 | 0 | 16 | 20 |
| E2b | moment-large | head | per_class_5 | rocketpfn | -0.1326 | 0.1266 | 3 | 0 | 17 | 20 |
| E2b | moment-large | lora | fraction_1.0 | mr_hydra | -0.0487 | 0.0767 | 3 | 5 | 12 | 20 |
| E2b | moment-large | lora | fraction_1.0 | rocketpfn | -0.0688 | 0.0871 | 2 | 4 | 14 | 20 |
| E2b | moment-large | lora | per_class_5 | mr_hydra | -0.0603 | 0.1005 | 5 | 2 | 13 | 20 |
| E2b | moment-large | lora | per_class_5 | rocketpfn | -0.0625 | 0.0875 | 3 | 3 | 14 | 20 |
| E2b | moment-large | probe | fraction_1.0 | mr_hydra | -0.0439 | 0.0945 | 2 | 6 | 12 | 20 |
| E2b | moment-large | probe | fraction_1.0 | rocketpfn | -0.0641 | 0.0874 | 1 | 6 | 13 | 20 |
| E2b | moment-large | probe | per_class_5 | mr_hydra | -0.0715 | 0.1221 | 5 | 2 | 13 | 20 |
| E2b | moment-large | probe | per_class_5 | rocketpfn | -0.0734 | 0.1189 | 4 | 2 | 14 | 20 |
| E2b | unishape | ft_tabpfn | fraction_1.0 | mr_hydra | -0.0292 | 0.0695 | 6 | 4 | 10 | 20 |
| E2b | unishape | ft_tabpfn | fraction_1.0 | rocketpfn | -0.0494 | 0.0798 | 4 | 3 | 13 | 20 |
| E2b | unishape | ft_tabpfn | per_class_5 | mr_hydra | -0.1147 | 0.1642 | 3 | 1 | 16 | 20 |
| E2b | unishape | ft_tabpfn | per_class_5 | rocketpfn | -0.1166 | 0.1641 | 2 | 0 | 18 | 20 |
| E2b | unishape | full | fraction_1.0 | mr_hydra | -0.0696 | 0.0689 | 1 | 2 | 17 | 20 |
| E2b | unishape | full | fraction_1.0 | rocketpfn | -0.0899 | 0.0828 | 1 | 3 | 16 | 20 |
| E2b | unishape | full | per_class_5 | mr_hydra | -0.0681 | 0.1323 | 7 | 2 | 11 | 20 |
| E2b | unishape | full | per_class_5 | rocketpfn | -0.0700 | 0.1290 | 6 | 0 | 14 | 20 |
| E2b | unishape | head | fraction_1.0 | mr_hydra | -0.0579 | 0.0817 | 4 | 1 | 15 | 20 |
| E2b | unishape | head | fraction_1.0 | rocketpfn | -0.0780 | 0.0977 | 2 | 3 | 15 | 20 |
| E2b | unishape | head | per_class_5 | mr_hydra | -0.0952 | 0.1354 | 2 | 1 | 17 | 20 |
| E2b | unishape | head | per_class_5 | rocketpfn | -0.0973 | 0.1413 | 2 | 2 | 16 | 20 |
| E2b | unishape | lora | fraction_1.0 | mr_hydra | -0.0518 | 0.0587 | 2 | 3 | 15 | 20 |
| E2b | unishape | lora | fraction_1.0 | rocketpfn | -0.0719 | 0.0771 | 2 | 2 | 16 | 20 |
| E2b | unishape | lora | per_class_5 | mr_hydra | -0.0701 | 0.1141 | 2 | 5 | 13 | 20 |
| E2b | unishape | lora | per_class_5 | rocketpfn | -0.0722 | 0.1157 | 5 | 1 | 14 | 20 |
| E2b | unishape | probe | fraction_1.0 | mr_hydra | -0.0707 | 0.0810 | 2 | 2 | 16 | 20 |
| E2b | unishape | probe | fraction_1.0 | rocketpfn | -0.0909 | 0.1033 | 1 | 3 | 16 | 20 |
| E2b | unishape | probe | per_class_5 | mr_hydra | -0.1024 | 0.1632 | 3 | 1 | 16 | 20 |
| E2b | unishape | probe | per_class_5 | rocketpfn | -0.1043 | 0.1631 | 3 | 3 | 14 | 20 |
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
| moment-large | full | fraction_1.0 | -0.0682 | 20 |
| moment-large | full | per_class_5 | -0.0775 | 20 |
| moment-large | tuned | fraction_1.0 | -0.0829 | 20 |
| moment-large | tuned | per_class_5 | -0.1445 | 20 |
| unishape | full | fraction_1.0 | -0.0699 | 20 |
| unishape | full | per_class_5 | -0.0656 | 20 |
| unishape | tuned | fraction_1.0 | -0.0667 | 20 |
| unishape | tuned | per_class_5 | -0.0726 | 20 |

## E3 gate detail

Gap pairs each probe_random record with the probe record of the same model, dataset, budget and seed (pilot probe for the E1/E3 base models, E2 probe for E2 models).

| model | mean pretrained probe | mean probe_random | gap (pretrained - random) | n pairs |
|---|---:|---:|---:|---:|
| chronos-bolt-base | 0.7825 | 0.6405 | 0.1420 | 120 |
| mantisv2 | 0.7721 | 0.7655 | 0.0066 | 120 |
| moment-base | 0.7560 | 0.7005 | 0.0555 | 120 |
| moment-large | 0.7733 | 0.6926 | 0.0807 | 120 |
| unishape | 0.7454 | 0.7388 | 0.0066 | 120 |

## Oracle over the 6 configs (optimistic; never used for a gate)

Covers E1, E2, E1b and E1c at both budgets. At fraction_1.0 only full-data grid cells count (E1c, plus E1b for chronos-bolt-base); the E1/E2 cells trained on the inner 80% are excluded. At per_class_5 no inner split is used.

| model | dataset | budget | best lr | epoch multiple | best accuracy | best-free | Δ |
|---|---|---|---:|---:|---:|---:|---:|
| chronos-bolt-base | Car | fraction_1.0 | 0.0001 | 1 | 0.8889 | 1.0000 | -0.1111 |
| chronos-bolt-base | Car | per_class_5 | 0.0003 | 1 | 0.6111 | 0.8889 | -0.2778 |
| chronos-bolt-base | DistalPhalanxOutlineAgeGroup | fraction_1.0 | 0.0003 | 1 | 0.8667 | 0.8750 | -0.0083 |
| chronos-bolt-base | DistalPhalanxOutlineAgeGroup | per_class_5 | 3e-05 | 1 | 0.8750 | 0.8583 | 0.0167 |
| chronos-bolt-base | ElectricDevices | fraction_1.0 | 0.0001 | 1 | 0.8752 | 0.9197 | -0.0445 |
| chronos-bolt-base | ElectricDevices | per_class_5 | 3e-05 | 1 | 0.5614 | 0.6511 | -0.0897 |
| chronos-bolt-base | FreezerRegularTrain | fraction_1.0 | 0.0003 | 1 | 1.0000 | 0.9773 | 0.0227 |
| chronos-bolt-base | FreezerRegularTrain | per_class_5 | 3e-05 | 1 | 0.7045 | 0.9773 | -0.2727 |
| chronos-bolt-base | GunPoint | fraction_1.0 | 3e-05 | 1 | 1.0000 | 1.0000 | 0.0000 |
| chronos-bolt-base | GunPoint | per_class_5 | 3e-05 | 1 | 1.0000 | 1.0000 | 0.0000 |
| chronos-bolt-base | GunPointAgeSpan | fraction_1.0 | 0.0001 | 1 | 1.0000 | 0.9750 | 0.0250 |
| chronos-bolt-base | GunPointAgeSpan | per_class_5 | 3e-05 | 1 | 0.8500 | 0.8000 | 0.0500 |
| chronos-bolt-base | HandOutlines | fraction_1.0 | 3e-05 | 3 | 0.9167 | 0.9800 | -0.0633 |
| chronos-bolt-base | HandOutlines | per_class_5 | 0.0001 | 1 | 0.8500 | 0.7800 | 0.0700 |
| chronos-bolt-base | Lightning2 | fraction_1.0 | 0.0003 | 1 | 0.9444 | 0.9444 | 0.0000 |
| chronos-bolt-base | Lightning2 | per_class_5 | 0.0001 | 1 | 0.7778 | 0.7778 | 0.0000 |
| chronos-bolt-base | MiddlePhalanxOutlineAgeGroup | fraction_1.0 | 0.0001 | 1 | 0.7983 | 0.7815 | 0.0168 |
| chronos-bolt-base | MiddlePhalanxOutlineAgeGroup | per_class_5 | 3e-05 | 1 | 0.7563 | 0.7563 | 0.0000 |
| chronos-bolt-base | MixedShapesRegularTrain | fraction_1.0 | 3e-05 | 1 | 0.9467 | 0.9933 | -0.0467 |
| chronos-bolt-base | MixedShapesRegularTrain | per_class_5 | 0.0001 | 1 | 0.8733 | 0.9133 | -0.0400 |
| chronos-bolt-base | ScreenType | fraction_1.0 | 3e-05 | 3 | 0.7544 | 0.8421 | -0.0877 |
| chronos-bolt-base | ScreenType | per_class_5 | 3e-05 | 3 | 0.5175 | 0.4825 | 0.0351 |
| chronos-bolt-base | SemgHandGenderCh2 | fraction_1.0 | 0.0001 | 3 | 0.9333 | 0.9667 | -0.0333 |
| chronos-bolt-base | SemgHandGenderCh2 | per_class_5 | 0.0003 | 3 | 0.7222 | 0.7556 | -0.0333 |
| chronos-bolt-base | SemgHandSubjectCh2 | fraction_1.0 | 0.0001 | 3 | 0.9037 | 0.9407 | -0.0370 |
| chronos-bolt-base | SemgHandSubjectCh2 | per_class_5 | 0.0001 | 1 | 0.5778 | 0.7407 | -0.1630 |
| chronos-bolt-base | ToeSegmentation2 | fraction_1.0 | 3e-05 | 1 | 0.9000 | 0.9000 | 0.0000 |
| chronos-bolt-base | ToeSegmentation2 | per_class_5 | 3e-05 | 1 | 0.8000 | 0.8000 | 0.0000 |
| chronos-bolt-base | TwoLeadECG | fraction_1.0 | 3e-05 | 1 | 0.8571 | 1.0000 | -0.1429 |
| chronos-bolt-base | TwoLeadECG | per_class_5 | 3e-05 | 1 | 0.8571 | 1.0000 | -0.1429 |
| chronos-bolt-base | TwoPatterns | fraction_1.0 | 3e-05 | 1 | 1.0000 | 1.0000 | 0.0000 |
| chronos-bolt-base | TwoPatterns | per_class_5 | 3e-05 | 1 | 0.7500 | 0.8467 | -0.0967 |
| chronos-bolt-base | UWaveGestureLibraryAll | fraction_1.0 | 0.0003 | 1 | 0.9628 | 0.9703 | -0.0074 |
| chronos-bolt-base | UWaveGestureLibraryAll | per_class_5 | 0.0003 | 1 | 0.8364 | 0.9182 | -0.0818 |
| chronos-bolt-base | UWaveGestureLibraryX | fraction_1.0 | 3e-05 | 1 | 0.8290 | 0.8810 | -0.0520 |
| chronos-bolt-base | UWaveGestureLibraryX | per_class_5 | 0.0001 | 3 | 0.6691 | 0.7472 | -0.0781 |
| chronos-bolt-base | UWaveGestureLibraryZ | fraction_1.0 | 3e-05 | 1 | 0.7472 | 0.7658 | -0.0186 |
| chronos-bolt-base | UWaveGestureLibraryZ | per_class_5 | 0.0003 | 1 | 0.6245 | 0.6766 | -0.0520 |
| chronos-bolt-base | WormsTwoClass | fraction_1.0 | 0.0001 | 1 | 0.7091 | 0.7091 | 0.0000 |
| chronos-bolt-base | WormsTwoClass | per_class_5 | 3e-05 | 1 | 0.5818 | 0.6909 | -0.1091 |
| mantisv2 | Car | fraction_1.0 | 0.0001 | 3 | 0.9444 | 1.0000 | -0.0556 |
| mantisv2 | Car | per_class_5 | 3e-05 | 1 | 0.7222 | 0.8889 | -0.1667 |
| mantisv2 | DistalPhalanxOutlineAgeGroup | fraction_1.0 | 0.0003 | 1 | 0.8500 | 0.8750 | -0.0250 |
| mantisv2 | DistalPhalanxOutlineAgeGroup | per_class_5 | 0.0003 | 1 | 0.8833 | 0.8583 | 0.0250 |
| mantisv2 | ElectricDevices | fraction_1.0 | 0.0003 | 3 | 0.9092 | 0.9197 | -0.0105 |
| mantisv2 | ElectricDevices | per_class_5 | 0.0001 | 1 | 0.5839 | 0.6511 | -0.0672 |
| mantisv2 | FreezerRegularTrain | fraction_1.0 | 3e-05 | 1 | 0.9773 | 0.9773 | 0.0000 |
| mantisv2 | FreezerRegularTrain | per_class_5 | 3e-05 | 1 | 0.8636 | 0.9773 | -0.1136 |
| mantisv2 | GunPoint | fraction_1.0 | 3e-05 | 1 | 1.0000 | 1.0000 | 0.0000 |
| mantisv2 | GunPoint | per_class_5 | 3e-05 | 1 | 1.0000 | 1.0000 | 0.0000 |
| mantisv2 | GunPointAgeSpan | fraction_1.0 | 3e-05 | 1 | 1.0000 | 0.9750 | 0.0250 |
| mantisv2 | GunPointAgeSpan | per_class_5 | 3e-05 | 1 | 0.9000 | 0.8000 | 0.1000 |
| mantisv2 | HandOutlines | fraction_1.0 | 0.0001 | 1 | 0.9667 | 0.9800 | -0.0133 |
| mantisv2 | HandOutlines | per_class_5 | 0.0003 | 3 | 0.8533 | 0.7800 | 0.0733 |
| mantisv2 | Lightning2 | fraction_1.0 | 0.0003 | 1 | 0.8889 | 0.9444 | -0.0556 |
| mantisv2 | Lightning2 | per_class_5 | 0.0001 | 1 | 0.8889 | 0.7778 | 0.1111 |
| mantisv2 | MiddlePhalanxOutlineAgeGroup | fraction_1.0 | 0.0001 | 1 | 0.8067 | 0.7815 | 0.0252 |
| mantisv2 | MiddlePhalanxOutlineAgeGroup | per_class_5 | 0.0003 | 1 | 0.7311 | 0.7563 | -0.0252 |
| mantisv2 | MixedShapesRegularTrain | fraction_1.0 | 0.0001 | 1 | 0.9733 | 0.9933 | -0.0200 |
| mantisv2 | MixedShapesRegularTrain | per_class_5 | 3e-05 | 3 | 0.8667 | 0.9133 | -0.0467 |
| mantisv2 | ScreenType | fraction_1.0 | 0.0003 | 1 | 0.6930 | 0.8421 | -0.1491 |
| mantisv2 | ScreenType | per_class_5 | 0.0001 | 3 | 0.4035 | 0.4825 | -0.0789 |
| mantisv2 | SemgHandGenderCh2 | fraction_1.0 | 0.0001 | 1 | 0.9333 | 0.9667 | -0.0333 |
| mantisv2 | SemgHandGenderCh2 | per_class_5 | 3e-05 | 3 | 0.7000 | 0.7556 | -0.0556 |
| mantisv2 | SemgHandSubjectCh2 | fraction_1.0 | 0.0003 | 1 | 0.9185 | 0.9407 | -0.0222 |
| mantisv2 | SemgHandSubjectCh2 | per_class_5 | 3e-05 | 1 | 0.5333 | 0.7407 | -0.2074 |
| mantisv2 | ToeSegmentation2 | fraction_1.0 | 3e-05 | 1 | 0.9000 | 0.9000 | 0.0000 |
| mantisv2 | ToeSegmentation2 | per_class_5 | 0.0001 | 1 | 1.0000 | 0.8000 | 0.2000 |
| mantisv2 | TwoLeadECG | fraction_1.0 | 3e-05 | 1 | 1.0000 | 1.0000 | 0.0000 |
| mantisv2 | TwoLeadECG | per_class_5 | 3e-05 | 1 | 1.0000 | 1.0000 | 0.0000 |
| mantisv2 | TwoPatterns | fraction_1.0 | 0.0001 | 1 | 1.0000 | 1.0000 | 0.0000 |
| mantisv2 | TwoPatterns | per_class_5 | 0.0001 | 3 | 0.7767 | 0.8467 | -0.0700 |
| mantisv2 | UWaveGestureLibraryAll | fraction_1.0 | 0.0003 | 3 | 0.9554 | 0.9703 | -0.0149 |
| mantisv2 | UWaveGestureLibraryAll | per_class_5 | 0.0003 | 1 | 0.7026 | 0.9182 | -0.2156 |
| mantisv2 | UWaveGestureLibraryX | fraction_1.0 | 0.0001 | 1 | 0.8476 | 0.8810 | -0.0335 |
| mantisv2 | UWaveGestureLibraryX | per_class_5 | 0.0001 | 1 | 0.6989 | 0.7472 | -0.0483 |
| mantisv2 | UWaveGestureLibraryZ | fraction_1.0 | 0.0003 | 1 | 0.7918 | 0.7658 | 0.0260 |
| mantisv2 | UWaveGestureLibraryZ | per_class_5 | 0.0003 | 3 | 0.6506 | 0.6766 | -0.0260 |
| mantisv2 | WormsTwoClass | fraction_1.0 | 0.0003 | 1 | 0.7273 | 0.7091 | 0.0182 |
| mantisv2 | WormsTwoClass | per_class_5 | 3e-05 | 1 | 0.6000 | 0.6909 | -0.0909 |
| moment-base | Car | fraction_1.0 | 3e-05 | 1 | 0.8889 | 1.0000 | -0.1111 |
| moment-base | Car | per_class_5 | 3e-05 | 1 | 0.7222 | 0.8889 | -0.1667 |
| moment-base | DistalPhalanxOutlineAgeGroup | fraction_1.0 | 3e-05 | 1 | 0.8500 | 0.8750 | -0.0250 |
| moment-base | DistalPhalanxOutlineAgeGroup | per_class_5 | 0.0001 | 1 | 0.8583 | 0.8583 | 0.0000 |
| moment-base | ElectricDevices | fraction_1.0 | 3e-05 | 1 | 0.8513 | 0.9197 | -0.0684 |
| moment-base | ElectricDevices | per_class_5 | 3e-05 | 3 | 0.5133 | 0.6511 | -0.1378 |
| moment-base | FreezerRegularTrain | fraction_1.0 | 3e-05 | 1 | 1.0000 | 0.9773 | 0.0227 |
| moment-base | FreezerRegularTrain | per_class_5 | 3e-05 | 1 | 0.9091 | 0.9773 | -0.0682 |
| moment-base | GunPoint | fraction_1.0 | 3e-05 | 1 | 1.0000 | 1.0000 | 0.0000 |
| moment-base | GunPoint | per_class_5 | 3e-05 | 1 | 1.0000 | 1.0000 | 0.0000 |
| moment-base | GunPointAgeSpan | fraction_1.0 | 3e-05 | 1 | 0.9750 | 0.9750 | 0.0000 |
| moment-base | GunPointAgeSpan | per_class_5 | 0.0001 | 1 | 0.7500 | 0.8000 | -0.0500 |
| moment-base | HandOutlines | fraction_1.0 | 3e-05 | 3 | 0.9433 | 0.9800 | -0.0367 |
| moment-base | HandOutlines | per_class_5 | 0.0001 | 1 | 0.8833 | 0.7800 | 0.1033 |
| moment-base | Lightning2 | fraction_1.0 | 0.0001 | 3 | 0.8889 | 0.9444 | -0.0556 |
| moment-base | Lightning2 | per_class_5 | 0.0003 | 1 | 0.8889 | 0.7778 | 0.1111 |
| moment-base | MiddlePhalanxOutlineAgeGroup | fraction_1.0 | 3e-05 | 1 | 0.8067 | 0.7815 | 0.0252 |
| moment-base | MiddlePhalanxOutlineAgeGroup | per_class_5 | 3e-05 | 1 | 0.7983 | 0.7563 | 0.0420 |
| moment-base | MixedShapesRegularTrain | fraction_1.0 | 3e-05 | 3 | 0.9467 | 0.9933 | -0.0467 |
| moment-base | MixedShapesRegularTrain | per_class_5 | 3e-05 | 3 | 0.8133 | 0.9133 | -0.1000 |
| moment-base | ScreenType | fraction_1.0 | 0.0001 | 1 | 0.6228 | 0.8421 | -0.2193 |
| moment-base | ScreenType | per_class_5 | 0.0003 | 1 | 0.4211 | 0.4825 | -0.0614 |
| moment-base | SemgHandGenderCh2 | fraction_1.0 | 0.0001 | 3 | 0.8778 | 0.9667 | -0.0889 |
| moment-base | SemgHandGenderCh2 | per_class_5 | 0.0003 | 1 | 0.6556 | 0.7556 | -0.1000 |
| moment-base | SemgHandSubjectCh2 | fraction_1.0 | 0.0001 | 3 | 0.8148 | 0.9407 | -0.1259 |
| moment-base | SemgHandSubjectCh2 | per_class_5 | 0.0001 | 3 | 0.5037 | 0.7407 | -0.2370 |
| moment-base | ToeSegmentation2 | fraction_1.0 | 3e-05 | 1 | 0.9000 | 0.9000 | 0.0000 |
| moment-base | ToeSegmentation2 | per_class_5 | 3e-05 | 1 | 0.9000 | 0.8000 | 0.1000 |
| moment-base | TwoLeadECG | fraction_1.0 | 3e-05 | 1 | 1.0000 | 1.0000 | 0.0000 |
| moment-base | TwoLeadECG | per_class_5 | 3e-05 | 1 | 0.8571 | 1.0000 | -0.1429 |
| moment-base | TwoPatterns | fraction_1.0 | 3e-05 | 1 | 1.0000 | 1.0000 | 0.0000 |
| moment-base | TwoPatterns | per_class_5 | 0.0003 | 3 | 0.6633 | 0.8467 | -0.1833 |
| moment-base | UWaveGestureLibraryAll | fraction_1.0 | 3e-05 | 3 | 0.9628 | 0.9703 | -0.0074 |
| moment-base | UWaveGestureLibraryAll | per_class_5 | 0.0003 | 1 | 0.6914 | 0.9182 | -0.2268 |
| moment-base | UWaveGestureLibraryX | fraction_1.0 | 0.0003 | 1 | 0.8327 | 0.8810 | -0.0483 |
| moment-base | UWaveGestureLibraryX | per_class_5 | 0.0001 | 1 | 0.7026 | 0.7472 | -0.0446 |
| moment-base | UWaveGestureLibraryZ | fraction_1.0 | 0.0001 | 3 | 0.7323 | 0.7658 | -0.0335 |
| moment-base | UWaveGestureLibraryZ | per_class_5 | 0.0001 | 1 | 0.6580 | 0.6766 | -0.0186 |
| moment-base | WormsTwoClass | fraction_1.0 | 0.0001 | 1 | 0.7455 | 0.7091 | 0.0364 |
| moment-base | WormsTwoClass | per_class_5 | 0.0001 | 1 | 0.7091 | 0.6909 | 0.0182 |
| moment-large | Car | fraction_1.0 | 0.0001 | 1 | 0.7222 | 1.0000 | -0.2778 |
| moment-large | Car | per_class_5 | 3e-05 | 1 | 0.6667 | 0.8889 | -0.2222 |
| moment-large | DistalPhalanxOutlineAgeGroup | fraction_1.0 | 0.0003 | 1 | 0.8417 | 0.8750 | -0.0333 |
| moment-large | DistalPhalanxOutlineAgeGroup | per_class_5 | 3e-05 | 3 | 0.8750 | 0.8583 | 0.0167 |
| moment-large | ElectricDevices | fraction_1.0 | 0.0001 | 1 | 0.8573 | 0.9197 | -0.0624 |
| moment-large | ElectricDevices | per_class_5 | 0.0001 | 3 | 0.5331 | 0.6511 | -0.1180 |
| moment-large | FreezerRegularTrain | fraction_1.0 | 3e-05 | 1 | 1.0000 | 0.9773 | 0.0227 |
| moment-large | FreezerRegularTrain | per_class_5 | 3e-05 | 1 | 0.8636 | 0.9773 | -0.1136 |
| moment-large | GunPoint | fraction_1.0 | 3e-05 | 1 | 1.0000 | 1.0000 | 0.0000 |
| moment-large | GunPoint | per_class_5 | 0.0003 | 1 | 1.0000 | 1.0000 | 0.0000 |
| moment-large | GunPointAgeSpan | fraction_1.0 | 0.0001 | 1 | 0.9750 | 0.9750 | 0.0000 |
| moment-large | GunPointAgeSpan | per_class_5 | 3e-05 | 1 | 0.7750 | 0.8000 | -0.0250 |
| moment-large | HandOutlines | fraction_1.0 | 3e-05 | 3 | 0.9300 | 0.9800 | -0.0500 |
| moment-large | HandOutlines | per_class_5 | 0.0001 | 1 | 0.8767 | 0.7800 | 0.0967 |
| moment-large | Lightning2 | fraction_1.0 | 3e-05 | 1 | 0.8889 | 0.9444 | -0.0556 |
| moment-large | Lightning2 | per_class_5 | 0.0003 | 1 | 0.8889 | 0.7778 | 0.1111 |
| moment-large | MiddlePhalanxOutlineAgeGroup | fraction_1.0 | 0.0001 | 3 | 0.7899 | 0.7815 | 0.0084 |
| moment-large | MiddlePhalanxOutlineAgeGroup | per_class_5 | 0.0003 | 1 | 0.7983 | 0.7563 | 0.0420 |
| moment-large | MixedShapesRegularTrain | fraction_1.0 | 3e-05 | 3 | 0.9400 | 0.9933 | -0.0533 |
| moment-large | MixedShapesRegularTrain | per_class_5 | 3e-05 | 3 | 0.8467 | 0.9133 | -0.0667 |
| moment-large | ScreenType | fraction_1.0 | 3e-05 | 3 | 0.5877 | 0.8421 | -0.2544 |
| moment-large | ScreenType | per_class_5 | 3e-05 | 3 | 0.3947 | 0.4825 | -0.0877 |
| moment-large | SemgHandGenderCh2 | fraction_1.0 | 3e-05 | 1 | 0.8889 | 0.9667 | -0.0778 |
| moment-large | SemgHandGenderCh2 | per_class_5 | 0.0003 | 1 | 0.7444 | 0.7556 | -0.0111 |
| moment-large | SemgHandSubjectCh2 | fraction_1.0 | 0.0001 | 3 | 0.8370 | 0.9407 | -0.1037 |
| moment-large | SemgHandSubjectCh2 | per_class_5 | 0.0003 | 3 | 0.5556 | 0.7407 | -0.1852 |
| moment-large | ToeSegmentation2 | fraction_1.0 | 3e-05 | 1 | 0.9000 | 0.9000 | 0.0000 |
| moment-large | ToeSegmentation2 | per_class_5 | 0.0003 | 3 | 1.0000 | 0.8000 | 0.2000 |
| moment-large | TwoLeadECG | fraction_1.0 | 3e-05 | 3 | 1.0000 | 1.0000 | 0.0000 |
| moment-large | TwoLeadECG | per_class_5 | 3e-05 | 3 | 0.8571 | 1.0000 | -0.1429 |
| moment-large | TwoPatterns | fraction_1.0 | 3e-05 | 1 | 1.0000 | 1.0000 | 0.0000 |
| moment-large | TwoPatterns | per_class_5 | 0.0003 | 1 | 0.7333 | 0.8467 | -0.1133 |
| moment-large | UWaveGestureLibraryAll | fraction_1.0 | 0.0001 | 3 | 0.9591 | 0.9703 | -0.0112 |
| moment-large | UWaveGestureLibraryAll | per_class_5 | 0.0003 | 3 | 0.8104 | 0.9182 | -0.1078 |
| moment-large | UWaveGestureLibraryX | fraction_1.0 | 0.0003 | 1 | 0.8290 | 0.8810 | -0.0520 |
| moment-large | UWaveGestureLibraryX | per_class_5 | 3e-05 | 1 | 0.6989 | 0.7472 | -0.0483 |
| moment-large | UWaveGestureLibraryZ | fraction_1.0 | 0.0003 | 1 | 0.7546 | 0.7658 | -0.0112 |
| moment-large | UWaveGestureLibraryZ | per_class_5 | 0.0003 | 1 | 0.6208 | 0.6766 | -0.0558 |
| moment-large | WormsTwoClass | fraction_1.0 | 3e-05 | 3 | 0.8000 | 0.7091 | 0.0909 |
| moment-large | WormsTwoClass | per_class_5 | 0.0003 | 3 | 0.6182 | 0.6909 | -0.0727 |
| unishape | Car | fraction_1.0 | 0.0003 | 3 | 0.8889 | 1.0000 | -0.1111 |
| unishape | Car | per_class_5 | 0.0003 | 3 | 0.7222 | 0.8889 | -0.1667 |
| unishape | DistalPhalanxOutlineAgeGroup | fraction_1.0 | 0.0001 | 1 | 0.8583 | 0.8750 | -0.0167 |
| unishape | DistalPhalanxOutlineAgeGroup | per_class_5 | 0.0001 | 1 | 0.8667 | 0.8583 | 0.0083 |
| unishape | ElectricDevices | fraction_1.0 | 0.0003 | 3 | 0.8943 | 0.9197 | -0.0254 |
| unishape | ElectricDevices | per_class_5 | 0.0001 | 1 | 0.5723 | 0.6511 | -0.0788 |
| unishape | FreezerRegularTrain | fraction_1.0 | 0.0003 | 1 | 1.0000 | 0.9773 | 0.0227 |
| unishape | FreezerRegularTrain | per_class_5 | 0.0003 | 3 | 0.9091 | 0.9773 | -0.0682 |
| unishape | GunPoint | fraction_1.0 | 3e-05 | 1 | 1.0000 | 1.0000 | 0.0000 |
| unishape | GunPoint | per_class_5 | 0.0001 | 1 | 1.0000 | 1.0000 | 0.0000 |
| unishape | GunPointAgeSpan | fraction_1.0 | 0.0001 | 1 | 1.0000 | 0.9750 | 0.0250 |
| unishape | GunPointAgeSpan | per_class_5 | 3e-05 | 1 | 0.8000 | 0.8000 | 0.0000 |
| unishape | HandOutlines | fraction_1.0 | 0.0003 | 3 | 0.9533 | 0.9800 | -0.0267 |
| unishape | HandOutlines | per_class_5 | 0.0003 | 3 | 0.7700 | 0.7800 | -0.0100 |
| unishape | Lightning2 | fraction_1.0 | 0.0003 | 3 | 0.8333 | 0.9444 | -0.1111 |
| unishape | Lightning2 | per_class_5 | 3e-05 | 1 | 0.7778 | 0.7778 | 0.0000 |
| unishape | MiddlePhalanxOutlineAgeGroup | fraction_1.0 | 0.0003 | 3 | 0.7899 | 0.7815 | 0.0084 |
| unishape | MiddlePhalanxOutlineAgeGroup | per_class_5 | 0.0001 | 1 | 0.7563 | 0.7563 | 0.0000 |
| unishape | MixedShapesRegularTrain | fraction_1.0 | 0.0003 | 3 | 0.9800 | 0.9933 | -0.0133 |
| unishape | MixedShapesRegularTrain | per_class_5 | 0.0001 | 3 | 0.8933 | 0.9133 | -0.0200 |
| unishape | ScreenType | fraction_1.0 | 0.0003 | 1 | 0.7281 | 0.8421 | -0.1140 |
| unishape | ScreenType | per_class_5 | 3e-05 | 3 | 0.4825 | 0.4825 | 0.0000 |
| unishape | SemgHandGenderCh2 | fraction_1.0 | 0.0003 | 1 | 0.9556 | 0.9667 | -0.0111 |
| unishape | SemgHandGenderCh2 | per_class_5 | 0.0001 | 1 | 0.6889 | 0.7556 | -0.0667 |
| unishape | SemgHandSubjectCh2 | fraction_1.0 | 0.0003 | 3 | 0.9556 | 0.9407 | 0.0148 |
| unishape | SemgHandSubjectCh2 | per_class_5 | 0.0003 | 3 | 0.7185 | 0.7407 | -0.0222 |
| unishape | ToeSegmentation2 | fraction_1.0 | 3e-05 | 1 | 0.9000 | 0.9000 | 0.0000 |
| unishape | ToeSegmentation2 | per_class_5 | 3e-05 | 3 | 1.0000 | 0.8000 | 0.2000 |
| unishape | TwoLeadECG | fraction_1.0 | 3e-05 | 3 | 0.8571 | 1.0000 | -0.1429 |
| unishape | TwoLeadECG | per_class_5 | 3e-05 | 3 | 0.7143 | 1.0000 | -0.2857 |
| unishape | TwoPatterns | fraction_1.0 | 0.0003 | 3 | 0.9967 | 1.0000 | -0.0033 |
| unishape | TwoPatterns | per_class_5 | 0.0003 | 3 | 0.5733 | 0.8467 | -0.2733 |
| unishape | UWaveGestureLibraryAll | fraction_1.0 | 0.0003 | 3 | 0.9665 | 0.9703 | -0.0037 |
| unishape | UWaveGestureLibraryAll | per_class_5 | 0.0003 | 3 | 0.7732 | 0.9182 | -0.1450 |
| unishape | UWaveGestureLibraryX | fraction_1.0 | 0.0003 | 1 | 0.8662 | 0.8810 | -0.0149 |
| unishape | UWaveGestureLibraryX | per_class_5 | 0.0001 | 3 | 0.6766 | 0.7472 | -0.0706 |
| unishape | UWaveGestureLibraryZ | fraction_1.0 | 0.0003 | 1 | 0.7807 | 0.7658 | 0.0149 |
| unishape | UWaveGestureLibraryZ | per_class_5 | 0.0003 | 1 | 0.6580 | 0.6766 | -0.0186 |
| unishape | WormsTwoClass | fraction_1.0 | 0.0003 | 1 | 0.7091 | 0.7091 | 0.0000 |
| unishape | WormsTwoClass | per_class_5 | 0.0001 | 1 | 0.7091 | 0.6909 | 0.0182 |

## Cost per arm

| exp | model | arm | GPU-hours | max peak GPU memory (MiB) | cells |
|---|---|---|---:|---:|---:|
| E1 | mantisv2 | grid | 3.3873 | 648.1235 | 240 |
| E1 | mantisv2 | tuned | 0.2849 | 648.1245 | 40 |
| E1 | moment-base | grid | 8.0099 | 2647.8638 | 240 |
| E1 | moment-base | tuned | 0.6964 | 2643.8823 | 40 |
| E1b | chronos-bolt-base | grid | 8.3195 | 4196.0190 | 240 |
| E1b | moment-large | grid | 7.1741 | 7319.4453 | 140 |
| E1b | unishape | grid | 2.6068 | 9867.2646 | 127 |
| E1c | mantisv2 | grid | 1.7530 | 644.0884 | 120 |
| E1c | moment-base | grid | 5.7252 | 2318.6201 | 120 |
| E1c | moment-large | grid | 17.2688 | 7326.9619 | 120 |
| E1c | unishape | grid | 9.3899 | 8948.4873 | 120 |
| E2 | moment-large | ft_tabpfn | 0.1007 | missing: unmeasured | 40 |
| E2 | moment-large | full | 2.0120 | 7326.9619 | 40 |
| E2 | moment-large | grid | 17.2933 | 8541.3325 | 120 |
| E2 | moment-large | probe | 0.3621 | 2365.8555 | 40 |
| E2 | moment-large | tuned | 1.5001 | 8544.5396 | 40 |
| E2 | unishape | ft_tabpfn | 0.0424 | missing: unmeasured | 40 |
| E2 | unishape | full | 1.1791 | 9867.2646 | 46 |
| E2 | unishape | grid | 8.7904 | 10211.9263 | 150 |
| E2 | unishape | probe | 0.1565 | 9328.1841 | 40 |
| E2 | unishape | tuned | 1.5772 | 10254.4346 | 44 |
| E2b | moment-large | ft_tabpfn | 0.2910 | missing: unmeasured | 80 |
| E2b | moment-large | full | 4.4509 | 7326.9619 | 80 |
| E2b | moment-large | head | 2.6497 | 2184.0503 | 120 |
| E2b | moment-large | lora | 5.5993 | 4276.5664 | 120 |
| E2b | moment-large | probe | 0.6424 | 2365.8555 | 80 |
| E2b | unishape | ft_tabpfn | 0.1008 | missing: unmeasured | 80 |
| E2b | unishape | full | 1.9563 | 8948.4873 | 80 |
| E2b | unishape | head | 1.0600 | 9941.4385 | 120 |
| E2b | unishape | lora | 2.1999 | 7996.5435 | 120 |
| E2b | unishape | probe | 0.1939 | 9328.1841 | 80 |
| E3 | chronos-bolt-base | probe_random | 1.4093 | 1968.9609 | 120 |
| E3 | mantisv2 | probe_random | 0.5652 | 558.4448 | 120 |
| E3 | moment-base | probe_random | 1.3199 | 1150.6890 | 120 |
| E3 | moment-large | probe_random | 1.5620 | 2366.8555 | 120 |
| E3 | unishape | probe_random | 0.3335 | 9412.9341 | 120 |

## Gate verdicts (fixed thresholds, mechanical)

- **E1:** FAIL (mean Δ -0.0805 vs threshold -0.011; 1 wins > +0.01, need 8)
- **E2:** FAIL (best mean Δ -0.0656 vs threshold -0.005)
- **E3:** PASS (gap spread 0.1354 vs +0.050; random-init probe minus mr_hydra mean -0.1243, tolerance ±0.020)
