# Signal check verdict

Exploratory pilot data. Accuracy on a held-out part of the TRAIN split only.

## Rules

- Seed spread of a pair of arms, per dataset and budget: pooled SD over seeds,
  `pooled_sd = sqrt((var_a + var_b) / 2)`, ddof=1.
- S1, per budget: `wins` = number of datasets with mean(pretrained) > mean(random);
  `gap` = mean over datasets of (mean(pretrained) - mean(random));
  `spread` = mean over datasets of pooled_sd(pretrained, random).
  S1 holds if any budget has `wins >= 4` and `gap > 2 * spread`.
- S2: for each control in (meanvar, spectrum, shuffle) and each end in (pretrained, random), count
  datasets where `|mean(control) - mean(end)| > 2 * pooled_sd(control, end)`.
  S2 holds if any count >= 3 at any budget.
- S3: effect / seed spread for each pair and budget (mean gap over datasets divided by mean pooled
  SD over datasets); no threshold.
- The thresholds 4 (S1 wins) and 3 (S2 count) are fixed. A dataset missing either arm of a pair
  (fewer than 2 seeds, or not run) is excluded from that pair and the denominator is printed.
- Verdict: S1 and S2 hold: send the plan. S1 holds, S2 fails: the decomposition is degenerate;
  rethink the control before sending. S1 fails: the decomposition angle is dead; rethink before
  sending.

## Disclosures

- TabPFN's own random_state is fixed (extra.tabpfn_random_state), so RocketPFN's seed spread covers Rocket kernels and support draws only.
- The per-class support draw index equals the seed (extra.support_draw).

- Recorded tabpfn_random_state values: [0]

## Counts

Rule: the last ok record per (dataset, budget, arm, seed) in file order wins. A failed record is excluded only if no ok record exists for its key.

- signal records read: 288
- usable ok cells (after de-duplication): 288
- duplicate ok records (last in file order wins): 0
- excluded records: 0
- superseded failures: 0
- datasets seen: 6
- S1 n_datasets (max over budgets): 6
- S2 n_datasets (max over budgets and pairs): 6

## S1

- fraction_1.0: wins 6 of 6 eligible datasets (of 6 seen); gap 0.0858; spread 0.0576; holds False
- per_class_5: wins 5 of 6 eligible datasets (of 6 seen); gap 0.0512; spread 0.0670; holds False

## S2

- fraction_1.0: meanvar vs pretrained: 2 of 6 datasets beyond 2x spread
- fraction_1.0: meanvar vs random: 1 of 6 datasets beyond 2x spread
- fraction_1.0: spectrum vs pretrained: 4 of 6 datasets beyond 2x spread
- fraction_1.0: spectrum vs random: 0 of 6 datasets beyond 2x spread
- fraction_1.0: shuffle vs pretrained: 4 of 6 datasets beyond 2x spread
- fraction_1.0: shuffle vs random: 1 of 6 datasets beyond 2x spread
- fraction_1.0: holds True
- per_class_5: meanvar vs pretrained: 1 of 6 datasets beyond 2x spread
- per_class_5: meanvar vs random: 1 of 6 datasets beyond 2x spread
- per_class_5: spectrum vs pretrained: 1 of 6 datasets beyond 2x spread
- per_class_5: spectrum vs random: 1 of 6 datasets beyond 2x spread
- per_class_5: shuffle vs pretrained: 0 of 6 datasets beyond 2x spread
- per_class_5: shuffle vs random: 0 of 6 datasets beyond 2x spread
- per_class_5: holds False

## S3 (effect / seed spread, no threshold)

- fraction_1.0: pretrained - random: 1.488
- fraction_1.0: meanvar - pretrained: -2.427
- fraction_1.0: meanvar - random: -0.060
- fraction_1.0: spectrum - pretrained: -2.185
- fraction_1.0: spectrum - random: -0.310
- fraction_1.0: shuffle - pretrained: -2.905
- fraction_1.0: shuffle - random: -0.199
- per_class_5: pretrained - random: 0.765
- per_class_5: meanvar - pretrained: -1.047
- per_class_5: meanvar - random: -0.300
- per_class_5: spectrum - pretrained: -1.285
- per_class_5: spectrum - random: -0.631
- per_class_5: shuffle - pretrained: -0.622
- per_class_5: shuffle - random: -0.062

## Per-dataset table

| dataset | budget | arm | mean | sd | n_seeds |
|---|---|---|---|---|---|
| Car | fraction_1.0 | meanvar | 0.5926 | 0.0642 | 3 |
| Car | fraction_1.0 | mr_hydra | 1.0000 | 0.0000 | 3 |
| Car | fraction_1.0 | pretrained | 0.9074 | 0.0642 | 3 |
| Car | fraction_1.0 | probe | 0.9444 | 0.0000 | 3 |
| Car | fraction_1.0 | random | 0.7037 | 0.1156 | 3 |
| Car | fraction_1.0 | rocketpfn | 0.9444 | 0.0000 | 3 |
| Car | fraction_1.0 | shuffle | 0.6481 | 0.0321 | 3 |
| Car | fraction_1.0 | spectrum | 0.5926 | 0.1156 | 3 |
| Car | per_class_5 | meanvar | 0.6111 | 0.0556 | 3 |
| Car | per_class_5 | mr_hydra | 0.9074 | 0.0321 | 3 |
| Car | per_class_5 | pretrained | 0.8148 | 0.0849 | 3 |
| Car | per_class_5 | probe | 0.8704 | 0.1398 | 3 |
| Car | per_class_5 | random | 0.6852 | 0.0321 | 3 |
| Car | per_class_5 | rocketpfn | 0.8148 | 0.0849 | 3 |
| Car | per_class_5 | shuffle | 0.5926 | 0.2245 | 3 |
| Car | per_class_5 | spectrum | 0.5000 | 0.1111 | 3 |
| DistalPhalanxOutlineAgeGroup | fraction_1.0 | meanvar | 0.8389 | 0.0173 | 3 |
| DistalPhalanxOutlineAgeGroup | fraction_1.0 | mr_hydra | 0.8750 | 0.0000 | 3 |
| DistalPhalanxOutlineAgeGroup | fraction_1.0 | pretrained | 0.8472 | 0.0048 | 3 |
| DistalPhalanxOutlineAgeGroup | fraction_1.0 | probe | 0.8500 | 0.0000 | 3 |
| DistalPhalanxOutlineAgeGroup | fraction_1.0 | random | 0.8056 | 0.0127 | 3 |
| DistalPhalanxOutlineAgeGroup | fraction_1.0 | rocketpfn | 0.8778 | 0.0048 | 3 |
| DistalPhalanxOutlineAgeGroup | fraction_1.0 | shuffle | 0.8361 | 0.0127 | 3 |
| DistalPhalanxOutlineAgeGroup | fraction_1.0 | spectrum | 0.8389 | 0.0419 | 3 |
| DistalPhalanxOutlineAgeGroup | per_class_5 | meanvar | 0.8083 | 0.0167 | 3 |
| DistalPhalanxOutlineAgeGroup | per_class_5 | mr_hydra | 0.8361 | 0.0192 | 3 |
| DistalPhalanxOutlineAgeGroup | per_class_5 | pretrained | 0.7917 | 0.0629 | 3 |
| DistalPhalanxOutlineAgeGroup | per_class_5 | probe | 0.7917 | 0.0520 | 3 |
| DistalPhalanxOutlineAgeGroup | per_class_5 | random | 0.8306 | 0.0419 | 3 |
| DistalPhalanxOutlineAgeGroup | per_class_5 | rocketpfn | 0.8139 | 0.0394 | 3 |
| DistalPhalanxOutlineAgeGroup | per_class_5 | shuffle | 0.7889 | 0.0096 | 3 |
| DistalPhalanxOutlineAgeGroup | per_class_5 | spectrum | 0.7917 | 0.0682 | 3 |
| ElectricDevices | fraction_1.0 | meanvar | 0.8862 | 0.0075 | 3 |
| ElectricDevices | fraction_1.0 | mr_hydra | 0.9132 | 0.0012 | 3 |
| ElectricDevices | fraction_1.0 | pretrained | 0.9011 | 0.0031 | 3 |
| ElectricDevices | fraction_1.0 | probe | 0.8741 | 0.0000 | 3 |
| ElectricDevices | fraction_1.0 | random | 0.8897 | 0.0051 | 3 |
| ElectricDevices | fraction_1.0 | rocketpfn | 0.9198 | 0.0006 | 3 |
| ElectricDevices | fraction_1.0 | shuffle | 0.8849 | 0.0026 | 3 |
| ElectricDevices | fraction_1.0 | spectrum | 0.8849 | 0.0030 | 3 |
| ElectricDevices | per_class_5 | meanvar | 0.5733 | 0.0167 | 3 |
| ElectricDevices | per_class_5 | mr_hydra | 0.6385 | 0.0325 | 3 |
| ElectricDevices | per_class_5 | pretrained | 0.6039 | 0.0344 | 3 |
| ElectricDevices | per_class_5 | probe | 0.5052 | 0.0038 | 3 |
| ElectricDevices | per_class_5 | random | 0.5555 | 0.0440 | 3 |
| ElectricDevices | per_class_5 | rocketpfn | 0.6425 | 0.0146 | 3 |
| ElectricDevices | per_class_5 | shuffle | 0.5876 | 0.0378 | 3 |
| ElectricDevices | per_class_5 | spectrum | 0.5694 | 0.0420 | 3 |
| Lightning2 | fraction_1.0 | meanvar | 0.8704 | 0.0642 | 3 |
| Lightning2 | fraction_1.0 | mr_hydra | 0.8333 | 0.0000 | 3 |
| Lightning2 | fraction_1.0 | pretrained | 0.9444 | 0.0000 | 3 |
| Lightning2 | fraction_1.0 | probe | 0.6111 | 0.0000 | 3 |
| Lightning2 | fraction_1.0 | random | 0.8333 | 0.1111 | 3 |
| Lightning2 | fraction_1.0 | rocketpfn | 0.9444 | 0.0000 | 3 |
| Lightning2 | fraction_1.0 | shuffle | 0.8148 | 0.0849 | 3 |
| Lightning2 | fraction_1.0 | spectrum | 0.8333 | 0.2003 | 3 |
| Lightning2 | per_class_5 | meanvar | 0.5556 | 0.1470 | 3 |
| Lightning2 | per_class_5 | mr_hydra | 0.6111 | 0.0962 | 3 |
| Lightning2 | per_class_5 | pretrained | 0.6852 | 0.1398 | 3 |
| Lightning2 | per_class_5 | probe | 0.5556 | 0.1925 | 3 |
| Lightning2 | per_class_5 | random | 0.6481 | 0.1398 | 3 |
| Lightning2 | per_class_5 | rocketpfn | 0.6296 | 0.1398 | 3 |
| Lightning2 | per_class_5 | shuffle | 0.6667 | 0.1470 | 3 |
| Lightning2 | per_class_5 | spectrum | 0.5926 | 0.0849 | 3 |
| SemgHandGenderCh2 | fraction_1.0 | meanvar | 0.8519 | 0.0756 | 3 |
| SemgHandGenderCh2 | fraction_1.0 | mr_hydra | 0.9370 | 0.0064 | 3 |
| SemgHandGenderCh2 | fraction_1.0 | pretrained | 0.9444 | 0.0111 | 3 |
| SemgHandGenderCh2 | fraction_1.0 | probe | 0.8667 | 0.0000 | 3 |
| SemgHandGenderCh2 | fraction_1.0 | random | 0.8000 | 0.2219 | 3 |
| SemgHandGenderCh2 | fraction_1.0 | rocketpfn | 0.9667 | 0.0000 | 3 |
| SemgHandGenderCh2 | fraction_1.0 | shuffle | 0.7741 | 0.1091 | 3 |
| SemgHandGenderCh2 | fraction_1.0 | spectrum | 0.7370 | 0.0463 | 3 |
| SemgHandGenderCh2 | per_class_5 | meanvar | 0.6556 | 0.0385 | 3 |
| SemgHandGenderCh2 | per_class_5 | mr_hydra | 0.6667 | 0.0949 | 3 |
| SemgHandGenderCh2 | per_class_5 | pretrained | 0.6556 | 0.0839 | 3 |
| SemgHandGenderCh2 | per_class_5 | probe | 0.6148 | 0.0339 | 3 |
| SemgHandGenderCh2 | per_class_5 | random | 0.6222 | 0.0577 | 3 |
| SemgHandGenderCh2 | per_class_5 | rocketpfn | 0.7259 | 0.0788 | 3 |
| SemgHandGenderCh2 | per_class_5 | shuffle | 0.5963 | 0.0834 | 3 |
| SemgHandGenderCh2 | per_class_5 | spectrum | 0.6148 | 0.0390 | 3 |
| TwoPatterns | fraction_1.0 | meanvar | 0.9656 | 0.0568 | 3 |
| TwoPatterns | fraction_1.0 | mr_hydra | 1.0000 | 0.0000 | 3 |
| TwoPatterns | fraction_1.0 | pretrained | 1.0000 | 0.0000 | 3 |
| TwoPatterns | fraction_1.0 | probe | 0.9533 | 0.0000 | 3 |
| TwoPatterns | fraction_1.0 | random | 0.9978 | 0.0038 | 3 |
| TwoPatterns | fraction_1.0 | rocketpfn | 1.0000 | 0.0000 | 3 |
| TwoPatterns | fraction_1.0 | shuffle | 0.9967 | 0.0033 | 3 |
| TwoPatterns | fraction_1.0 | spectrum | 0.9956 | 0.0019 | 3 |
| TwoPatterns | per_class_5 | meanvar | 0.7233 | 0.0186 | 3 |
| TwoPatterns | per_class_5 | mr_hydra | 0.7811 | 0.0280 | 3 |
| TwoPatterns | per_class_5 | pretrained | 0.7800 | 0.0418 | 3 |
| TwoPatterns | per_class_5 | probe | 0.6733 | 0.0328 | 3 |
| TwoPatterns | per_class_5 | random | 0.6822 | 0.0201 | 3 |
| TwoPatterns | per_class_5 | rocketpfn | 0.8367 | 0.0100 | 3 |
| TwoPatterns | per_class_5 | shuffle | 0.7600 | 0.0850 | 3 |
| TwoPatterns | per_class_5 | spectrum | 0.7167 | 0.0400 | 3 |

## Verdict

S1 fails: the decomposition angle is dead; rethink before sending.
