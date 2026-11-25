# Phase 1 pilot summary

Exploratory pilot data. Accuracy on a held-out 30% of the TRAIN split only. No margin or hypothesis is chosen here.

## Counts

- Pilot records read: 2401
- Ok cells with accuracy: 2400
- Ok cells without accuracy: 0
- Duplicate records removed: 1
- Grad-checkpoint retries: 0; keys ending ok: 0
- Datasets: 20 (Car, DistalPhalanxOutlineAgeGroup, ElectricDevices, FreezerRegularTrain, GunPoint, GunPointAgeSpan, HandOutlines, Lightning2, MiddlePhalanxOutlineAgeGroup, MixedShapesRegularTrain, ScreenType, SemgHandGenderCh2, SemgHandSubjectCh2, ToeSegmentation2, TwoLeadECG, TwoPatterns, UWaveGestureLibraryAll, UWaveGestureLibraryX, UWaveGestureLibraryZ, WormsTwoClass)
- Failed/missing cells by status: none recorded

## Per dataset × budget × model × arm

| dataset | budget | model | arm | mean | SD (ddof=1) | n_seeds |
|---|---|---|---|---:|---:|---:|
| Car | fraction_1.0 | chronos-bolt-base | ft_tabpfn | 0.8148 | 0.0321 | 3 |
| Car | fraction_1.0 | chronos-bolt-base | full | 0.8148 | 0.0321 | 3 |
| Car | fraction_1.0 | chronos-bolt-base | head | 0.6296 | 0.0642 | 3 |
| Car | fraction_1.0 | chronos-bolt-base | lora | 0.8148 | 0.0321 | 3 |
| Car | fraction_1.0 | chronos-bolt-base | probe | 0.7778 | 0.0000 | 3 |
| Car | fraction_1.0 | chronos-bolt-base | scratch | 0.2778 | 0.0000 | 3 |
| Car | fraction_1.0 | mantisv2 | ft_tabpfn | 0.8889 | 0.0556 | 3 |
| Car | fraction_1.0 | mantisv2 | full | 0.8889 | 0.0556 | 3 |
| Car | fraction_1.0 | mantisv2 | head | 0.8333 | 0.0000 | 3 |
| Car | fraction_1.0 | mantisv2 | lora | 0.8519 | 0.0321 | 3 |
| Car | fraction_1.0 | mantisv2 | probe | 0.9444 | 0.0000 | 3 |
| Car | fraction_1.0 | mantisv2 | scratch | 0.7407 | 0.0321 | 3 |
| Car | fraction_1.0 | moment-base | ft_tabpfn | 0.8519 | 0.0321 | 3 |
| Car | fraction_1.0 | moment-base | full | 0.8519 | 0.0321 | 3 |
| Car | fraction_1.0 | moment-base | head | 0.3889 | 0.0000 | 3 |
| Car | fraction_1.0 | moment-base | lora | 0.8148 | 0.0321 | 3 |
| Car | fraction_1.0 | moment-base | probe | 0.7222 | 0.0000 | 3 |
| Car | fraction_1.0 | moment-base | scratch | 0.7963 | 0.0642 | 3 |
| Car | fraction_1.0 | none | mr_hydra | 1.0000 | 0.0000 | 3 |
| Car | fraction_1.0 | none | rocketpfn | 0.9444 | 0.0000 | 3 |
| Car | per_class_5 | chronos-bolt-base | ft_tabpfn | 0.6667 | 0.1470 | 3 |
| Car | per_class_5 | chronos-bolt-base | full | 0.6481 | 0.1604 | 3 |
| Car | per_class_5 | chronos-bolt-base | head | 0.7037 | 0.0849 | 3 |
| Car | per_class_5 | chronos-bolt-base | lora | 0.6481 | 0.1398 | 3 |
| Car | per_class_5 | chronos-bolt-base | probe | 0.7222 | 0.0556 | 3 |
| Car | per_class_5 | chronos-bolt-base | scratch | 0.3333 | 0.0556 | 3 |
| Car | per_class_5 | mantisv2 | ft_tabpfn | 0.8148 | 0.0849 | 3 |
| Car | per_class_5 | mantisv2 | full | 0.8148 | 0.0849 | 3 |
| Car | per_class_5 | mantisv2 | head | 0.8148 | 0.1283 | 3 |
| Car | per_class_5 | mantisv2 | lora | 0.8333 | 0.0962 | 3 |
| Car | per_class_5 | mantisv2 | probe | 0.8704 | 0.1398 | 3 |
| Car | per_class_5 | mantisv2 | scratch | 0.7407 | 0.0849 | 3 |
| Car | per_class_5 | moment-base | ft_tabpfn | 0.6296 | 0.0321 | 3 |
| Car | per_class_5 | moment-base | full | 0.6667 | 0.0556 | 3 |
| Car | per_class_5 | moment-base | head | 0.2963 | 0.1156 | 3 |
| Car | per_class_5 | moment-base | lora | 0.6667 | 0.1111 | 3 |
| Car | per_class_5 | moment-base | probe | 0.7222 | 0.1111 | 3 |
| Car | per_class_5 | moment-base | scratch | 0.5556 | 0.1111 | 3 |
| Car | per_class_5 | none | mr_hydra | 0.9074 | 0.0321 | 3 |
| Car | per_class_5 | none | rocketpfn | 0.8148 | 0.0849 | 3 |
| DistalPhalanxOutlineAgeGroup | fraction_1.0 | chronos-bolt-base | ft_tabpfn | 0.8556 | 0.0048 | 3 |
| DistalPhalanxOutlineAgeGroup | fraction_1.0 | chronos-bolt-base | full | 0.8306 | 0.0048 | 3 |
| DistalPhalanxOutlineAgeGroup | fraction_1.0 | chronos-bolt-base | head | 0.8333 | 0.0000 | 3 |
| DistalPhalanxOutlineAgeGroup | fraction_1.0 | chronos-bolt-base | lora | 0.8333 | 0.0083 | 3 |
| DistalPhalanxOutlineAgeGroup | fraction_1.0 | chronos-bolt-base | probe | 0.8167 | 0.0000 | 3 |
| DistalPhalanxOutlineAgeGroup | fraction_1.0 | chronos-bolt-base | scratch | 0.8417 | 0.0167 | 3 |
| DistalPhalanxOutlineAgeGroup | fraction_1.0 | mantisv2 | ft_tabpfn | 0.8472 | 0.0192 | 3 |
| DistalPhalanxOutlineAgeGroup | fraction_1.0 | mantisv2 | full | 0.8389 | 0.0127 | 3 |
| DistalPhalanxOutlineAgeGroup | fraction_1.0 | mantisv2 | head | 0.8278 | 0.0096 | 3 |
| DistalPhalanxOutlineAgeGroup | fraction_1.0 | mantisv2 | lora | 0.8056 | 0.0048 | 3 |
| DistalPhalanxOutlineAgeGroup | fraction_1.0 | mantisv2 | probe | 0.8500 | 0.0000 | 3 |
| DistalPhalanxOutlineAgeGroup | fraction_1.0 | mantisv2 | scratch | 0.8444 | 0.0096 | 3 |
| DistalPhalanxOutlineAgeGroup | fraction_1.0 | moment-base | ft_tabpfn | 0.8222 | 0.0048 | 3 |
| DistalPhalanxOutlineAgeGroup | fraction_1.0 | moment-base | full | 0.8361 | 0.0192 | 3 |
| DistalPhalanxOutlineAgeGroup | fraction_1.0 | moment-base | head | 0.7917 | 0.0000 | 3 |
| DistalPhalanxOutlineAgeGroup | fraction_1.0 | moment-base | lora | 0.8222 | 0.0315 | 3 |
| DistalPhalanxOutlineAgeGroup | fraction_1.0 | moment-base | probe | 0.8083 | 0.0000 | 3 |
| DistalPhalanxOutlineAgeGroup | fraction_1.0 | moment-base | scratch | 0.8389 | 0.0048 | 3 |
| DistalPhalanxOutlineAgeGroup | fraction_1.0 | none | mr_hydra | 0.8750 | 0.0000 | 3 |
| DistalPhalanxOutlineAgeGroup | fraction_1.0 | none | rocketpfn | 0.8778 | 0.0048 | 3 |
| DistalPhalanxOutlineAgeGroup | per_class_5 | chronos-bolt-base | ft_tabpfn | 0.8389 | 0.0337 | 3 |
| DistalPhalanxOutlineAgeGroup | per_class_5 | chronos-bolt-base | full | 0.8389 | 0.0337 | 3 |
| DistalPhalanxOutlineAgeGroup | per_class_5 | chronos-bolt-base | head | 0.8556 | 0.0096 | 3 |
| DistalPhalanxOutlineAgeGroup | per_class_5 | chronos-bolt-base | lora | 0.8111 | 0.0411 | 3 |
| DistalPhalanxOutlineAgeGroup | per_class_5 | chronos-bolt-base | probe | 0.8028 | 0.0411 | 3 |
| DistalPhalanxOutlineAgeGroup | per_class_5 | chronos-bolt-base | scratch | 0.4861 | 0.3225 | 3 |
| DistalPhalanxOutlineAgeGroup | per_class_5 | mantisv2 | ft_tabpfn | 0.7917 | 0.0712 | 3 |
| DistalPhalanxOutlineAgeGroup | per_class_5 | mantisv2 | full | 0.7778 | 0.0647 | 3 |
| DistalPhalanxOutlineAgeGroup | per_class_5 | mantisv2 | head | 0.8028 | 0.0488 | 3 |
| DistalPhalanxOutlineAgeGroup | per_class_5 | mantisv2 | lora | 0.8083 | 0.0300 | 3 |
| DistalPhalanxOutlineAgeGroup | per_class_5 | mantisv2 | probe | 0.7917 | 0.0520 | 3 |
| DistalPhalanxOutlineAgeGroup | per_class_5 | mantisv2 | scratch | 0.8111 | 0.0293 | 3 |
| DistalPhalanxOutlineAgeGroup | per_class_5 | moment-base | ft_tabpfn | 0.8167 | 0.0167 | 3 |
| DistalPhalanxOutlineAgeGroup | per_class_5 | moment-base | full | 0.8222 | 0.0315 | 3 |
| DistalPhalanxOutlineAgeGroup | per_class_5 | moment-base | head | 0.8306 | 0.0268 | 3 |
| DistalPhalanxOutlineAgeGroup | per_class_5 | moment-base | lora | 0.8167 | 0.0220 | 3 |
| DistalPhalanxOutlineAgeGroup | per_class_5 | moment-base | probe | 0.7833 | 0.0500 | 3 |
| DistalPhalanxOutlineAgeGroup | per_class_5 | moment-base | scratch | 0.8306 | 0.0347 | 3 |
| DistalPhalanxOutlineAgeGroup | per_class_5 | none | mr_hydra | 0.8361 | 0.0192 | 3 |
| DistalPhalanxOutlineAgeGroup | per_class_5 | none | rocketpfn | 0.8139 | 0.0394 | 3 |
| ElectricDevices | fraction_1.0 | chronos-bolt-base | ft_tabpfn | 0.8699 | 0.0018 | 3 |
| ElectricDevices | fraction_1.0 | chronos-bolt-base | full | 0.8724 | 0.0021 | 3 |
| ElectricDevices | fraction_1.0 | chronos-bolt-base | head | 0.7598 | 0.0007 | 3 |
| ElectricDevices | fraction_1.0 | chronos-bolt-base | lora | 0.8669 | 0.0013 | 3 |
| ElectricDevices | fraction_1.0 | chronos-bolt-base | probe | 0.8633 | 0.0000 | 3 |
| ElectricDevices | fraction_1.0 | chronos-bolt-base | scratch | 0.7203 | 0.0047 | 3 |
| ElectricDevices | fraction_1.0 | mantisv2 | ft_tabpfn | 0.9014 | 0.0026 | 3 |
| ElectricDevices | fraction_1.0 | mantisv2 | full | 0.9013 | 0.0029 | 3 |
| ElectricDevices | fraction_1.0 | mantisv2 | head | 0.7952 | 0.0015 | 3 |
| ElectricDevices | fraction_1.0 | mantisv2 | lora | 0.8780 | 0.0056 | 3 |
| ElectricDevices | fraction_1.0 | mantisv2 | probe | 0.8741 | 0.0000 | 3 |
| ElectricDevices | fraction_1.0 | mantisv2 | scratch | 0.8823 | 0.0021 | 3 |
| ElectricDevices | fraction_1.0 | moment-base | ft_tabpfn | 0.8543 | 0.0049 | 3 |
| ElectricDevices | fraction_1.0 | moment-base | full | 0.8522 | 0.0056 | 3 |
| ElectricDevices | fraction_1.0 | moment-base | head | 0.7028 | 0.0029 | 3 |
| ElectricDevices | fraction_1.0 | moment-base | lora | 0.8351 | 0.0047 | 3 |
| ElectricDevices | fraction_1.0 | moment-base | probe | 0.7972 | 0.0000 | 3 |
| ElectricDevices | fraction_1.0 | moment-base | scratch | 0.7606 | 0.0023 | 3 |
| ElectricDevices | fraction_1.0 | none | mr_hydra | 0.9132 | 0.0012 | 3 |
| ElectricDevices | fraction_1.0 | none | rocketpfn | 0.9198 | 0.0006 | 3 |
| ElectricDevices | per_class_5 | chronos-bolt-base | ft_tabpfn | 0.5489 | 0.0394 | 3 |
| ElectricDevices | per_class_5 | chronos-bolt-base | full | 0.5511 | 0.0425 | 3 |
| ElectricDevices | per_class_5 | chronos-bolt-base | head | 0.5270 | 0.0103 | 3 |
| ElectricDevices | per_class_5 | chronos-bolt-base | lora | 0.5732 | 0.0108 | 3 |
| ElectricDevices | per_class_5 | chronos-bolt-base | probe | 0.5663 | 0.0327 | 3 |
| ElectricDevices | per_class_5 | chronos-bolt-base | scratch | 0.3303 | 0.0185 | 3 |
| ElectricDevices | per_class_5 | mantisv2 | ft_tabpfn | 0.5796 | 0.0212 | 3 |
| ElectricDevices | per_class_5 | mantisv2 | full | 0.5902 | 0.0127 | 3 |
| ElectricDevices | per_class_5 | mantisv2 | head | 0.5044 | 0.0248 | 3 |
| ElectricDevices | per_class_5 | mantisv2 | lora | 0.5514 | 0.0288 | 3 |
| ElectricDevices | per_class_5 | mantisv2 | probe | 0.5052 | 0.0038 | 3 |
| ElectricDevices | per_class_5 | mantisv2 | scratch | 0.5572 | 0.0509 | 3 |
| ElectricDevices | per_class_5 | moment-base | ft_tabpfn | 0.5266 | 0.0326 | 3 |
| ElectricDevices | per_class_5 | moment-base | full | 0.5296 | 0.0338 | 3 |
| ElectricDevices | per_class_5 | moment-base | head | 0.4865 | 0.0594 | 3 |
| ElectricDevices | per_class_5 | moment-base | lora | 0.5475 | 0.0282 | 3 |
| ElectricDevices | per_class_5 | moment-base | probe | 0.4800 | 0.0450 | 3 |
| ElectricDevices | per_class_5 | moment-base | scratch | 0.4876 | 0.0156 | 3 |
| ElectricDevices | per_class_5 | none | mr_hydra | 0.6385 | 0.0325 | 3 |
| ElectricDevices | per_class_5 | none | rocketpfn | 0.6425 | 0.0146 | 3 |
| FreezerRegularTrain | fraction_1.0 | chronos-bolt-base | ft_tabpfn | 0.9924 | 0.0131 | 3 |
| FreezerRegularTrain | fraction_1.0 | chronos-bolt-base | full | 0.9848 | 0.0262 | 3 |
| FreezerRegularTrain | fraction_1.0 | chronos-bolt-base | head | 0.7803 | 0.0131 | 3 |
| FreezerRegularTrain | fraction_1.0 | chronos-bolt-base | lora | 0.9773 | 0.0000 | 3 |
| FreezerRegularTrain | fraction_1.0 | chronos-bolt-base | probe | 0.9773 | 0.0000 | 3 |
| FreezerRegularTrain | fraction_1.0 | chronos-bolt-base | scratch | 0.8333 | 0.0262 | 3 |
| FreezerRegularTrain | fraction_1.0 | mantisv2 | ft_tabpfn | 0.9848 | 0.0131 | 3 |
| FreezerRegularTrain | fraction_1.0 | mantisv2 | full | 0.9848 | 0.0131 | 3 |
| FreezerRegularTrain | fraction_1.0 | mantisv2 | head | 0.8864 | 0.0227 | 3 |
| FreezerRegularTrain | fraction_1.0 | mantisv2 | lora | 0.9773 | 0.0000 | 3 |
| FreezerRegularTrain | fraction_1.0 | mantisv2 | probe | 0.9773 | 0.0000 | 3 |
| FreezerRegularTrain | fraction_1.0 | mantisv2 | scratch | 0.9848 | 0.0131 | 3 |
| FreezerRegularTrain | fraction_1.0 | moment-base | ft_tabpfn | 1.0000 | 0.0000 | 3 |
| FreezerRegularTrain | fraction_1.0 | moment-base | full | 1.0000 | 0.0000 | 3 |
| FreezerRegularTrain | fraction_1.0 | moment-base | head | 0.7500 | 0.0000 | 3 |
| FreezerRegularTrain | fraction_1.0 | moment-base | lora | 1.0000 | 0.0000 | 3 |
| FreezerRegularTrain | fraction_1.0 | moment-base | probe | 1.0000 | 0.0000 | 3 |
| FreezerRegularTrain | fraction_1.0 | moment-base | scratch | 0.9848 | 0.0131 | 3 |
| FreezerRegularTrain | fraction_1.0 | none | mr_hydra | 0.9773 | 0.0000 | 3 |
| FreezerRegularTrain | fraction_1.0 | none | rocketpfn | 0.9773 | 0.0000 | 3 |
| FreezerRegularTrain | per_class_5 | chronos-bolt-base | ft_tabpfn | 0.5985 | 0.0131 | 3 |
| FreezerRegularTrain | per_class_5 | chronos-bolt-base | full | 0.5985 | 0.0131 | 3 |
| FreezerRegularTrain | per_class_5 | chronos-bolt-base | head | 0.6515 | 0.0262 | 3 |
| FreezerRegularTrain | per_class_5 | chronos-bolt-base | lora | 0.6970 | 0.0347 | 3 |
| FreezerRegularTrain | per_class_5 | chronos-bolt-base | probe | 0.7045 | 0.1181 | 3 |
| FreezerRegularTrain | per_class_5 | chronos-bolt-base | scratch | 0.6894 | 0.1050 | 3 |
| FreezerRegularTrain | per_class_5 | mantisv2 | ft_tabpfn | 0.8333 | 0.0919 | 3 |
| FreezerRegularTrain | per_class_5 | mantisv2 | full | 0.8258 | 0.0798 | 3 |
| FreezerRegularTrain | per_class_5 | mantisv2 | head | 0.6742 | 0.1074 | 3 |
| FreezerRegularTrain | per_class_5 | mantisv2 | lora | 0.8258 | 0.0860 | 3 |
| FreezerRegularTrain | per_class_5 | mantisv2 | probe | 0.6894 | 0.1612 | 3 |
| FreezerRegularTrain | per_class_5 | mantisv2 | scratch | 0.7576 | 0.1332 | 3 |
| FreezerRegularTrain | per_class_5 | moment-base | ft_tabpfn | 0.8030 | 0.0919 | 3 |
| FreezerRegularTrain | per_class_5 | moment-base | full | 0.8030 | 0.0919 | 3 |
| FreezerRegularTrain | per_class_5 | moment-base | head | 0.7424 | 0.0131 | 3 |
| FreezerRegularTrain | per_class_5 | moment-base | lora | 0.8182 | 0.0787 | 3 |
| FreezerRegularTrain | per_class_5 | moment-base | probe | 0.8333 | 0.0347 | 3 |
| FreezerRegularTrain | per_class_5 | moment-base | scratch | 0.6439 | 0.1166 | 3 |
| FreezerRegularTrain | per_class_5 | none | mr_hydra | 0.9470 | 0.0347 | 3 |
| FreezerRegularTrain | per_class_5 | none | rocketpfn | 0.9773 | 0.0227 | 3 |
| GunPoint | fraction_1.0 | chronos-bolt-base | ft_tabpfn | 1.0000 | 0.0000 | 3 |
| GunPoint | fraction_1.0 | chronos-bolt-base | full | 1.0000 | 0.0000 | 3 |
| GunPoint | fraction_1.0 | chronos-bolt-base | head | 0.9333 | 0.0000 | 3 |
| GunPoint | fraction_1.0 | chronos-bolt-base | lora | 1.0000 | 0.0000 | 3 |
| GunPoint | fraction_1.0 | chronos-bolt-base | probe | 1.0000 | 0.0000 | 3 |
| GunPoint | fraction_1.0 | chronos-bolt-base | scratch | 0.4889 | 0.0385 | 3 |
| GunPoint | fraction_1.0 | mantisv2 | ft_tabpfn | 1.0000 | 0.0000 | 3 |
| GunPoint | fraction_1.0 | mantisv2 | full | 1.0000 | 0.0000 | 3 |
| GunPoint | fraction_1.0 | mantisv2 | head | 1.0000 | 0.0000 | 3 |
| GunPoint | fraction_1.0 | mantisv2 | lora | 1.0000 | 0.0000 | 3 |
| GunPoint | fraction_1.0 | mantisv2 | probe | 1.0000 | 0.0000 | 3 |
| GunPoint | fraction_1.0 | mantisv2 | scratch | 1.0000 | 0.0000 | 3 |
| GunPoint | fraction_1.0 | moment-base | ft_tabpfn | 1.0000 | 0.0000 | 3 |
| GunPoint | fraction_1.0 | moment-base | full | 1.0000 | 0.0000 | 3 |
| GunPoint | fraction_1.0 | moment-base | head | 1.0000 | 0.0000 | 3 |
| GunPoint | fraction_1.0 | moment-base | lora | 1.0000 | 0.0000 | 3 |
| GunPoint | fraction_1.0 | moment-base | probe | 1.0000 | 0.0000 | 3 |
| GunPoint | fraction_1.0 | moment-base | scratch | 1.0000 | 0.0000 | 3 |
| GunPoint | fraction_1.0 | none | mr_hydra | 1.0000 | 0.0000 | 3 |
| GunPoint | fraction_1.0 | none | rocketpfn | 1.0000 | 0.0000 | 3 |
| GunPoint | per_class_5 | chronos-bolt-base | ft_tabpfn | 0.9111 | 0.0385 | 3 |
| GunPoint | per_class_5 | chronos-bolt-base | full | 0.9111 | 0.0385 | 3 |
| GunPoint | per_class_5 | chronos-bolt-base | head | 0.9333 | 0.0667 | 3 |
| GunPoint | per_class_5 | chronos-bolt-base | lora | 0.9333 | 0.0667 | 3 |
| GunPoint | per_class_5 | chronos-bolt-base | probe | 0.9778 | 0.0385 | 3 |
| GunPoint | per_class_5 | chronos-bolt-base | scratch | 0.7333 | 0.1155 | 3 |
| GunPoint | per_class_5 | mantisv2 | ft_tabpfn | 1.0000 | 0.0000 | 3 |
| GunPoint | per_class_5 | mantisv2 | full | 1.0000 | 0.0000 | 3 |
| GunPoint | per_class_5 | mantisv2 | head | 1.0000 | 0.0000 | 3 |
| GunPoint | per_class_5 | mantisv2 | lora | 1.0000 | 0.0000 | 3 |
| GunPoint | per_class_5 | mantisv2 | probe | 1.0000 | 0.0000 | 3 |
| GunPoint | per_class_5 | mantisv2 | scratch | 1.0000 | 0.0000 | 3 |
| GunPoint | per_class_5 | moment-base | ft_tabpfn | 0.9556 | 0.0770 | 3 |
| GunPoint | per_class_5 | moment-base | full | 0.9556 | 0.0770 | 3 |
| GunPoint | per_class_5 | moment-base | head | 0.6444 | 0.2037 | 3 |
| GunPoint | per_class_5 | moment-base | lora | 1.0000 | 0.0000 | 3 |
| GunPoint | per_class_5 | moment-base | probe | 0.9111 | 0.0385 | 3 |
| GunPoint | per_class_5 | moment-base | scratch | 0.8444 | 0.0385 | 3 |
| GunPoint | per_class_5 | none | mr_hydra | 1.0000 | 0.0000 | 3 |
| GunPoint | per_class_5 | none | rocketpfn | 0.9556 | 0.0385 | 3 |
| GunPointAgeSpan | fraction_1.0 | chronos-bolt-base | ft_tabpfn | 0.9917 | 0.0144 | 3 |
| GunPointAgeSpan | fraction_1.0 | chronos-bolt-base | full | 0.9917 | 0.0144 | 3 |
| GunPointAgeSpan | fraction_1.0 | chronos-bolt-base | head | 0.9250 | 0.0250 | 3 |
| GunPointAgeSpan | fraction_1.0 | chronos-bolt-base | lora | 1.0000 | 0.0000 | 3 |
| GunPointAgeSpan | fraction_1.0 | chronos-bolt-base | probe | 0.9750 | 0.0000 | 3 |
| GunPointAgeSpan | fraction_1.0 | chronos-bolt-base | scratch | 0.5750 | 0.0000 | 3 |
| GunPointAgeSpan | fraction_1.0 | mantisv2 | ft_tabpfn | 1.0000 | 0.0000 | 3 |
| GunPointAgeSpan | fraction_1.0 | mantisv2 | full | 1.0000 | 0.0000 | 3 |
| GunPointAgeSpan | fraction_1.0 | mantisv2 | head | 0.9750 | 0.0000 | 3 |
| GunPointAgeSpan | fraction_1.0 | mantisv2 | lora | 1.0000 | 0.0000 | 3 |
| GunPointAgeSpan | fraction_1.0 | mantisv2 | probe | 1.0000 | 0.0000 | 3 |
| GunPointAgeSpan | fraction_1.0 | mantisv2 | scratch | 1.0000 | 0.0000 | 3 |
| GunPointAgeSpan | fraction_1.0 | moment-base | ft_tabpfn | 0.9500 | 0.0000 | 3 |
| GunPointAgeSpan | fraction_1.0 | moment-base | full | 0.9500 | 0.0000 | 3 |
| GunPointAgeSpan | fraction_1.0 | moment-base | head | 0.7250 | 0.0000 | 3 |
| GunPointAgeSpan | fraction_1.0 | moment-base | lora | 0.9500 | 0.0000 | 3 |
| GunPointAgeSpan | fraction_1.0 | moment-base | probe | 0.9750 | 0.0000 | 3 |
| GunPointAgeSpan | fraction_1.0 | moment-base | scratch | 0.8250 | 0.0250 | 3 |
| GunPointAgeSpan | fraction_1.0 | none | mr_hydra | 0.9750 | 0.0000 | 3 |
| GunPointAgeSpan | fraction_1.0 | none | rocketpfn | 0.9750 | 0.0000 | 3 |
| GunPointAgeSpan | per_class_5 | chronos-bolt-base | ft_tabpfn | 0.7833 | 0.0946 | 3 |
| GunPointAgeSpan | per_class_5 | chronos-bolt-base | full | 0.7833 | 0.0946 | 3 |
| GunPointAgeSpan | per_class_5 | chronos-bolt-base | head | 0.8000 | 0.0750 | 3 |
| GunPointAgeSpan | per_class_5 | chronos-bolt-base | lora | 0.9000 | 0.0750 | 3 |
| GunPointAgeSpan | per_class_5 | chronos-bolt-base | probe | 0.8667 | 0.0804 | 3 |
| GunPointAgeSpan | per_class_5 | chronos-bolt-base | scratch | 0.6250 | 0.1323 | 3 |
| GunPointAgeSpan | per_class_5 | mantisv2 | ft_tabpfn | 0.8917 | 0.0382 | 3 |
| GunPointAgeSpan | per_class_5 | mantisv2 | full | 0.8833 | 0.0520 | 3 |
| GunPointAgeSpan | per_class_5 | mantisv2 | head | 0.8750 | 0.0661 | 3 |
| GunPointAgeSpan | per_class_5 | mantisv2 | lora | 0.9167 | 0.0520 | 3 |
| GunPointAgeSpan | per_class_5 | mantisv2 | probe | 0.9167 | 0.0629 | 3 |
| GunPointAgeSpan | per_class_5 | mantisv2 | scratch | 0.9250 | 0.0433 | 3 |
| GunPointAgeSpan | per_class_5 | moment-base | ft_tabpfn | 0.7667 | 0.0289 | 3 |
| GunPointAgeSpan | per_class_5 | moment-base | full | 0.7667 | 0.0289 | 3 |
| GunPointAgeSpan | per_class_5 | moment-base | head | 0.6500 | 0.0661 | 3 |
| GunPointAgeSpan | per_class_5 | moment-base | lora | 0.8000 | 0.0901 | 3 |
| GunPointAgeSpan | per_class_5 | moment-base | probe | 0.7167 | 0.0382 | 3 |
| GunPointAgeSpan | per_class_5 | moment-base | scratch | 0.7667 | 0.1041 | 3 |
| GunPointAgeSpan | per_class_5 | none | mr_hydra | 0.7917 | 0.0382 | 3 |
| GunPointAgeSpan | per_class_5 | none | rocketpfn | 0.8417 | 0.0946 | 3 |
| HandOutlines | fraction_1.0 | chronos-bolt-base | ft_tabpfn | 0.9100 | 0.0033 | 3 |
| HandOutlines | fraction_1.0 | chronos-bolt-base | full | 0.8944 | 0.0069 | 3 |
| HandOutlines | fraction_1.0 | chronos-bolt-base | head | 0.6522 | 0.0038 | 3 |
| HandOutlines | fraction_1.0 | chronos-bolt-base | lora | 0.8189 | 0.1233 | 3 |
| HandOutlines | fraction_1.0 | chronos-bolt-base | probe | 0.8933 | 0.0000 | 3 |
| HandOutlines | fraction_1.0 | chronos-bolt-base | scratch | 0.6367 | 0.0000 | 3 |
| HandOutlines | fraction_1.0 | mantisv2 | ft_tabpfn | 0.9500 | 0.0067 | 3 |
| HandOutlines | fraction_1.0 | mantisv2 | full | 0.9633 | 0.0058 | 3 |
| HandOutlines | fraction_1.0 | mantisv2 | head | 0.8489 | 0.0102 | 3 |
| HandOutlines | fraction_1.0 | mantisv2 | lora | 0.9456 | 0.0084 | 3 |
| HandOutlines | fraction_1.0 | mantisv2 | probe | 0.9300 | 0.0000 | 3 |
| HandOutlines | fraction_1.0 | mantisv2 | scratch | 0.9322 | 0.0051 | 3 |
| HandOutlines | fraction_1.0 | moment-base | ft_tabpfn | 0.9267 | 0.0088 | 3 |
| HandOutlines | fraction_1.0 | moment-base | full | 0.9156 | 0.0019 | 3 |
| HandOutlines | fraction_1.0 | moment-base | head | 0.6778 | 0.0019 | 3 |
| HandOutlines | fraction_1.0 | moment-base | lora | 0.8711 | 0.0084 | 3 |
| HandOutlines | fraction_1.0 | moment-base | probe | 0.9400 | 0.0000 | 3 |
| HandOutlines | fraction_1.0 | moment-base | scratch | 0.8611 | 0.0019 | 3 |
| HandOutlines | fraction_1.0 | none | mr_hydra | 0.9711 | 0.0019 | 3 |
| HandOutlines | fraction_1.0 | none | rocketpfn | 0.9778 | 0.0019 | 3 |
| HandOutlines | per_class_5 | chronos-bolt-base | ft_tabpfn | 0.7789 | 0.0828 | 3 |
| HandOutlines | per_class_5 | chronos-bolt-base | full | 0.7756 | 0.0830 | 3 |
| HandOutlines | per_class_5 | chronos-bolt-base | head | 0.7256 | 0.0398 | 3 |
| HandOutlines | per_class_5 | chronos-bolt-base | lora | 0.8011 | 0.0501 | 3 |
| HandOutlines | per_class_5 | chronos-bolt-base | probe | 0.7733 | 0.0208 | 3 |
| HandOutlines | per_class_5 | chronos-bolt-base | scratch | 0.6811 | 0.0631 | 3 |
| HandOutlines | per_class_5 | mantisv2 | ft_tabpfn | 0.8122 | 0.0443 | 3 |
| HandOutlines | per_class_5 | mantisv2 | full | 0.8056 | 0.0448 | 3 |
| HandOutlines | per_class_5 | mantisv2 | head | 0.7900 | 0.0546 | 3 |
| HandOutlines | per_class_5 | mantisv2 | lora | 0.7944 | 0.0760 | 3 |
| HandOutlines | per_class_5 | mantisv2 | probe | 0.7711 | 0.0617 | 3 |
| HandOutlines | per_class_5 | mantisv2 | scratch | 0.7511 | 0.0536 | 3 |
| HandOutlines | per_class_5 | moment-base | ft_tabpfn | 0.8467 | 0.0458 | 3 |
| HandOutlines | per_class_5 | moment-base | full | 0.8433 | 0.0437 | 3 |
| HandOutlines | per_class_5 | moment-base | head | 0.7644 | 0.0252 | 3 |
| HandOutlines | per_class_5 | moment-base | lora | 0.8300 | 0.0467 | 3 |
| HandOutlines | per_class_5 | moment-base | probe | 0.8011 | 0.0386 | 3 |
| HandOutlines | per_class_5 | moment-base | scratch | 0.8078 | 0.0703 | 3 |
| HandOutlines | per_class_5 | none | mr_hydra | 0.7911 | 0.0530 | 3 |
| HandOutlines | per_class_5 | none | rocketpfn | 0.8222 | 0.0372 | 3 |
| Lightning2 | fraction_1.0 | chronos-bolt-base | ft_tabpfn | 0.8519 | 0.0321 | 3 |
| Lightning2 | fraction_1.0 | chronos-bolt-base | full | 0.8519 | 0.0321 | 3 |
| Lightning2 | fraction_1.0 | chronos-bolt-base | head | 0.8333 | 0.0000 | 3 |
| Lightning2 | fraction_1.0 | chronos-bolt-base | lora | 0.9259 | 0.0321 | 3 |
| Lightning2 | fraction_1.0 | chronos-bolt-base | probe | 0.7778 | 0.0000 | 3 |
| Lightning2 | fraction_1.0 | chronos-bolt-base | scratch | 0.7593 | 0.0321 | 3 |
| Lightning2 | fraction_1.0 | mantisv2 | ft_tabpfn | 0.8333 | 0.0962 | 3 |
| Lightning2 | fraction_1.0 | mantisv2 | full | 0.8519 | 0.0849 | 3 |
| Lightning2 | fraction_1.0 | mantisv2 | head | 0.6481 | 0.0642 | 3 |
| Lightning2 | fraction_1.0 | mantisv2 | lora | 0.7222 | 0.0556 | 3 |
| Lightning2 | fraction_1.0 | mantisv2 | probe | 0.6111 | 0.0000 | 3 |
| Lightning2 | fraction_1.0 | mantisv2 | scratch | 0.7778 | 0.0556 | 3 |
| Lightning2 | fraction_1.0 | moment-base | ft_tabpfn | 0.7778 | 0.0962 | 3 |
| Lightning2 | fraction_1.0 | moment-base | full | 0.7778 | 0.0962 | 3 |
| Lightning2 | fraction_1.0 | moment-base | head | 0.8148 | 0.0321 | 3 |
| Lightning2 | fraction_1.0 | moment-base | lora | 0.7963 | 0.0642 | 3 |
| Lightning2 | fraction_1.0 | moment-base | probe | 0.8333 | 0.0000 | 3 |
| Lightning2 | fraction_1.0 | moment-base | scratch | 0.7407 | 0.1604 | 3 |
| Lightning2 | fraction_1.0 | none | mr_hydra | 0.8333 | 0.0000 | 3 |
| Lightning2 | fraction_1.0 | none | rocketpfn | 0.9444 | 0.0000 | 3 |
| Lightning2 | per_class_5 | chronos-bolt-base | ft_tabpfn | 0.6111 | 0.2003 | 3 |
| Lightning2 | per_class_5 | chronos-bolt-base | full | 0.6111 | 0.2003 | 3 |
| Lightning2 | per_class_5 | chronos-bolt-base | head | 0.6852 | 0.1156 | 3 |
| Lightning2 | per_class_5 | chronos-bolt-base | lora | 0.7407 | 0.0849 | 3 |
| Lightning2 | per_class_5 | chronos-bolt-base | probe | 0.7037 | 0.0849 | 3 |
| Lightning2 | per_class_5 | chronos-bolt-base | scratch | 0.6296 | 0.1697 | 3 |
| Lightning2 | per_class_5 | mantisv2 | ft_tabpfn | 0.6667 | 0.1925 | 3 |
| Lightning2 | per_class_5 | mantisv2 | full | 0.6481 | 0.2103 | 3 |
| Lightning2 | per_class_5 | mantisv2 | head | 0.5370 | 0.1697 | 3 |
| Lightning2 | per_class_5 | mantisv2 | lora | 0.6111 | 0.1111 | 3 |
| Lightning2 | per_class_5 | mantisv2 | probe | 0.5556 | 0.1925 | 3 |
| Lightning2 | per_class_5 | mantisv2 | scratch | 0.6667 | 0.1470 | 3 |
| Lightning2 | per_class_5 | moment-base | ft_tabpfn | 0.6852 | 0.0849 | 3 |
| Lightning2 | per_class_5 | moment-base | full | 0.6667 | 0.0556 | 3 |
| Lightning2 | per_class_5 | moment-base | head | 0.4815 | 0.0642 | 3 |
| Lightning2 | per_class_5 | moment-base | lora | 0.6852 | 0.1156 | 3 |
| Lightning2 | per_class_5 | moment-base | probe | 0.5926 | 0.1697 | 3 |
| Lightning2 | per_class_5 | moment-base | scratch | 0.5185 | 0.1604 | 3 |
| Lightning2 | per_class_5 | none | mr_hydra | 0.6111 | 0.0962 | 3 |
| Lightning2 | per_class_5 | none | rocketpfn | 0.6296 | 0.1398 | 3 |
| MiddlePhalanxOutlineAgeGroup | fraction_1.0 | chronos-bolt-base | ft_tabpfn | 0.7703 | 0.0128 | 3 |
| MiddlePhalanxOutlineAgeGroup | fraction_1.0 | chronos-bolt-base | full | 0.7787 | 0.0257 | 3 |
| MiddlePhalanxOutlineAgeGroup | fraction_1.0 | chronos-bolt-base | head | 0.8095 | 0.0049 | 3 |
| MiddlePhalanxOutlineAgeGroup | fraction_1.0 | chronos-bolt-base | lora | 0.7955 | 0.0128 | 3 |
| MiddlePhalanxOutlineAgeGroup | fraction_1.0 | chronos-bolt-base | probe | 0.7563 | 0.0000 | 3 |
| MiddlePhalanxOutlineAgeGroup | fraction_1.0 | chronos-bolt-base | scratch | 0.7479 | 0.0000 | 3 |
| MiddlePhalanxOutlineAgeGroup | fraction_1.0 | mantisv2 | ft_tabpfn | 0.7927 | 0.0211 | 3 |
| MiddlePhalanxOutlineAgeGroup | fraction_1.0 | mantisv2 | full | 0.7983 | 0.0084 | 3 |
| MiddlePhalanxOutlineAgeGroup | fraction_1.0 | mantisv2 | head | 0.7759 | 0.0194 | 3 |
| MiddlePhalanxOutlineAgeGroup | fraction_1.0 | mantisv2 | lora | 0.7815 | 0.0222 | 3 |
| MiddlePhalanxOutlineAgeGroup | fraction_1.0 | mantisv2 | probe | 0.8067 | 0.0000 | 3 |
| MiddlePhalanxOutlineAgeGroup | fraction_1.0 | mantisv2 | scratch | 0.8039 | 0.0211 | 3 |
| MiddlePhalanxOutlineAgeGroup | fraction_1.0 | moment-base | ft_tabpfn | 0.7703 | 0.0128 | 3 |
| MiddlePhalanxOutlineAgeGroup | fraction_1.0 | moment-base | full | 0.7703 | 0.0175 | 3 |
| MiddlePhalanxOutlineAgeGroup | fraction_1.0 | moment-base | head | 0.6471 | 0.0084 | 3 |
| MiddlePhalanxOutlineAgeGroup | fraction_1.0 | moment-base | lora | 0.7871 | 0.0128 | 3 |
| MiddlePhalanxOutlineAgeGroup | fraction_1.0 | moment-base | probe | 0.7143 | 0.0000 | 3 |
| MiddlePhalanxOutlineAgeGroup | fraction_1.0 | moment-base | scratch | 0.7479 | 0.0000 | 3 |
| MiddlePhalanxOutlineAgeGroup | fraction_1.0 | none | mr_hydra | 0.7871 | 0.0097 | 3 |
| MiddlePhalanxOutlineAgeGroup | fraction_1.0 | none | rocketpfn | 0.7759 | 0.0049 | 3 |
| MiddlePhalanxOutlineAgeGroup | per_class_5 | chronos-bolt-base | ft_tabpfn | 0.7087 | 0.0974 | 3 |
| MiddlePhalanxOutlineAgeGroup | per_class_5 | chronos-bolt-base | full | 0.6835 | 0.1447 | 3 |
| MiddlePhalanxOutlineAgeGroup | per_class_5 | chronos-bolt-base | head | 0.7143 | 0.0445 | 3 |
| MiddlePhalanxOutlineAgeGroup | per_class_5 | chronos-bolt-base | lora | 0.7199 | 0.0415 | 3 |
| MiddlePhalanxOutlineAgeGroup | per_class_5 | chronos-bolt-base | probe | 0.7003 | 0.0906 | 3 |
| MiddlePhalanxOutlineAgeGroup | per_class_5 | chronos-bolt-base | scratch | 0.6947 | 0.1314 | 3 |
| MiddlePhalanxOutlineAgeGroup | per_class_5 | mantisv2 | ft_tabpfn | 0.7059 | 0.0688 | 3 |
| MiddlePhalanxOutlineAgeGroup | per_class_5 | mantisv2 | full | 0.6947 | 0.0875 | 3 |
| MiddlePhalanxOutlineAgeGroup | per_class_5 | mantisv2 | head | 0.6975 | 0.0366 | 3 |
| MiddlePhalanxOutlineAgeGroup | per_class_5 | mantisv2 | lora | 0.7031 | 0.0295 | 3 |
| MiddlePhalanxOutlineAgeGroup | per_class_5 | mantisv2 | probe | 0.6947 | 0.0388 | 3 |
| MiddlePhalanxOutlineAgeGroup | per_class_5 | mantisv2 | scratch | 0.7115 | 0.0340 | 3 |
| MiddlePhalanxOutlineAgeGroup | per_class_5 | moment-base | ft_tabpfn | 0.7087 | 0.0899 | 3 |
| MiddlePhalanxOutlineAgeGroup | per_class_5 | moment-base | full | 0.7143 | 0.0802 | 3 |
| MiddlePhalanxOutlineAgeGroup | per_class_5 | moment-base | head | 0.7339 | 0.0340 | 3 |
| MiddlePhalanxOutlineAgeGroup | per_class_5 | moment-base | lora | 0.7031 | 0.1216 | 3 |
| MiddlePhalanxOutlineAgeGroup | per_class_5 | moment-base | probe | 0.6975 | 0.1022 | 3 |
| MiddlePhalanxOutlineAgeGroup | per_class_5 | moment-base | scratch | 0.6863 | 0.1147 | 3 |
| MiddlePhalanxOutlineAgeGroup | per_class_5 | none | mr_hydra | 0.7227 | 0.0511 | 3 |
| MiddlePhalanxOutlineAgeGroup | per_class_5 | none | rocketpfn | 0.7171 | 0.0608 | 3 |
| MixedShapesRegularTrain | fraction_1.0 | chronos-bolt-base | ft_tabpfn | 0.9556 | 0.0102 | 3 |
| MixedShapesRegularTrain | fraction_1.0 | chronos-bolt-base | full | 0.9533 | 0.0133 | 3 |
| MixedShapesRegularTrain | fraction_1.0 | chronos-bolt-base | head | 0.8800 | 0.0067 | 3 |
| MixedShapesRegularTrain | fraction_1.0 | chronos-bolt-base | lora | 0.9333 | 0.0067 | 3 |
| MixedShapesRegularTrain | fraction_1.0 | chronos-bolt-base | probe | 0.9533 | 0.0000 | 3 |
| MixedShapesRegularTrain | fraction_1.0 | chronos-bolt-base | scratch | 0.4867 | 0.0115 | 3 |
| MixedShapesRegularTrain | fraction_1.0 | mantisv2 | ft_tabpfn | 0.9689 | 0.0168 | 3 |
| MixedShapesRegularTrain | fraction_1.0 | mantisv2 | full | 0.9622 | 0.0102 | 3 |
| MixedShapesRegularTrain | fraction_1.0 | mantisv2 | head | 0.8978 | 0.0154 | 3 |
| MixedShapesRegularTrain | fraction_1.0 | mantisv2 | lora | 0.9489 | 0.0102 | 3 |
| MixedShapesRegularTrain | fraction_1.0 | mantisv2 | probe | 0.9067 | 0.0000 | 3 |
| MixedShapesRegularTrain | fraction_1.0 | mantisv2 | scratch | 0.9489 | 0.0038 | 3 |
| MixedShapesRegularTrain | fraction_1.0 | moment-base | ft_tabpfn | 0.9356 | 0.0102 | 3 |
| MixedShapesRegularTrain | fraction_1.0 | moment-base | full | 0.9289 | 0.0077 | 3 |
| MixedShapesRegularTrain | fraction_1.0 | moment-base | head | 0.8044 | 0.0038 | 3 |
| MixedShapesRegularTrain | fraction_1.0 | moment-base | lora | 0.9200 | 0.0000 | 3 |
| MixedShapesRegularTrain | fraction_1.0 | moment-base | probe | 0.8867 | 0.0000 | 3 |
| MixedShapesRegularTrain | fraction_1.0 | moment-base | scratch | 0.8689 | 0.0139 | 3 |
| MixedShapesRegularTrain | fraction_1.0 | none | mr_hydra | 0.9933 | 0.0000 | 3 |
| MixedShapesRegularTrain | fraction_1.0 | none | rocketpfn | 0.9711 | 0.0038 | 3 |
| MixedShapesRegularTrain | per_class_5 | chronos-bolt-base | ft_tabpfn | 0.8289 | 0.0713 | 3 |
| MixedShapesRegularTrain | per_class_5 | chronos-bolt-base | full | 0.8289 | 0.0770 | 3 |
| MixedShapesRegularTrain | per_class_5 | chronos-bolt-base | head | 0.7689 | 0.0654 | 3 |
| MixedShapesRegularTrain | per_class_5 | chronos-bolt-base | lora | 0.7933 | 0.1235 | 3 |
| MixedShapesRegularTrain | per_class_5 | chronos-bolt-base | probe | 0.8311 | 0.0743 | 3 |
| MixedShapesRegularTrain | per_class_5 | chronos-bolt-base | scratch | 0.4333 | 0.0521 | 3 |
| MixedShapesRegularTrain | per_class_5 | mantisv2 | ft_tabpfn | 0.8267 | 0.0702 | 3 |
| MixedShapesRegularTrain | per_class_5 | mantisv2 | full | 0.8244 | 0.0758 | 3 |
| MixedShapesRegularTrain | per_class_5 | mantisv2 | head | 0.7933 | 0.0503 | 3 |
| MixedShapesRegularTrain | per_class_5 | mantisv2 | lora | 0.8467 | 0.0467 | 3 |
| MixedShapesRegularTrain | per_class_5 | mantisv2 | probe | 0.8022 | 0.0336 | 3 |
| MixedShapesRegularTrain | per_class_5 | mantisv2 | scratch | 0.8222 | 0.0707 | 3 |
| MixedShapesRegularTrain | per_class_5 | moment-base | ft_tabpfn | 0.7911 | 0.0749 | 3 |
| MixedShapesRegularTrain | per_class_5 | moment-base | full | 0.7933 | 0.0677 | 3 |
| MixedShapesRegularTrain | per_class_5 | moment-base | head | 0.7356 | 0.0518 | 3 |
| MixedShapesRegularTrain | per_class_5 | moment-base | lora | 0.7644 | 0.0454 | 3 |
| MixedShapesRegularTrain | per_class_5 | moment-base | probe | 0.7867 | 0.0462 | 3 |
| MixedShapesRegularTrain | per_class_5 | moment-base | scratch | 0.7156 | 0.0605 | 3 |
| MixedShapesRegularTrain | per_class_5 | none | mr_hydra | 0.8844 | 0.0391 | 3 |
| MixedShapesRegularTrain | per_class_5 | none | rocketpfn | 0.8711 | 0.0444 | 3 |
| ScreenType | fraction_1.0 | chronos-bolt-base | ft_tabpfn | 0.7485 | 0.0221 | 3 |
| ScreenType | fraction_1.0 | chronos-bolt-base | full | 0.7485 | 0.0332 | 3 |
| ScreenType | fraction_1.0 | chronos-bolt-base | head | 0.6170 | 0.0134 | 3 |
| ScreenType | fraction_1.0 | chronos-bolt-base | lora | 0.6988 | 0.0253 | 3 |
| ScreenType | fraction_1.0 | chronos-bolt-base | probe | 0.6667 | 0.0000 | 3 |
| ScreenType | fraction_1.0 | chronos-bolt-base | scratch | 0.4561 | 0.0402 | 3 |
| ScreenType | fraction_1.0 | mantisv2 | ft_tabpfn | 0.6404 | 0.0175 | 3 |
| ScreenType | fraction_1.0 | mantisv2 | full | 0.6287 | 0.0203 | 3 |
| ScreenType | fraction_1.0 | mantisv2 | head | 0.5906 | 0.0183 | 3 |
| ScreenType | fraction_1.0 | mantisv2 | lora | 0.5848 | 0.0203 | 3 |
| ScreenType | fraction_1.0 | mantisv2 | probe | 0.6404 | 0.0000 | 3 |
| ScreenType | fraction_1.0 | mantisv2 | scratch | 0.5702 | 0.0088 | 3 |
| ScreenType | fraction_1.0 | moment-base | ft_tabpfn | 0.6257 | 0.0282 | 3 |
| ScreenType | fraction_1.0 | moment-base | full | 0.6316 | 0.0088 | 3 |
| ScreenType | fraction_1.0 | moment-base | head | 0.5322 | 0.0051 | 3 |
| ScreenType | fraction_1.0 | moment-base | lora | 0.5994 | 0.0433 | 3 |
| ScreenType | fraction_1.0 | moment-base | probe | 0.5000 | 0.0000 | 3 |
| ScreenType | fraction_1.0 | moment-base | scratch | 0.4620 | 0.0051 | 3 |
| ScreenType | fraction_1.0 | none | mr_hydra | 0.6901 | 0.0134 | 3 |
| ScreenType | fraction_1.0 | none | rocketpfn | 0.8363 | 0.0101 | 3 |
| ScreenType | per_class_5 | chronos-bolt-base | ft_tabpfn | 0.4211 | 0.0088 | 3 |
| ScreenType | per_class_5 | chronos-bolt-base | full | 0.4269 | 0.0183 | 3 |
| ScreenType | per_class_5 | chronos-bolt-base | head | 0.3772 | 0.0614 | 3 |
| ScreenType | per_class_5 | chronos-bolt-base | lora | 0.4678 | 0.0396 | 3 |
| ScreenType | per_class_5 | chronos-bolt-base | probe | 0.4006 | 0.0415 | 3 |
| ScreenType | per_class_5 | chronos-bolt-base | scratch | 0.3567 | 0.0101 | 3 |
| ScreenType | per_class_5 | mantisv2 | ft_tabpfn | 0.3947 | 0.0175 | 3 |
| ScreenType | per_class_5 | mantisv2 | full | 0.4152 | 0.0514 | 3 |
| ScreenType | per_class_5 | mantisv2 | head | 0.3626 | 0.0597 | 3 |
| ScreenType | per_class_5 | mantisv2 | lora | 0.3567 | 0.0183 | 3 |
| ScreenType | per_class_5 | mantisv2 | probe | 0.3830 | 0.0268 | 3 |
| ScreenType | per_class_5 | mantisv2 | scratch | 0.4357 | 0.0332 | 3 |
| ScreenType | per_class_5 | moment-base | ft_tabpfn | 0.4415 | 0.0506 | 3 |
| ScreenType | per_class_5 | moment-base | full | 0.4386 | 0.0456 | 3 |
| ScreenType | per_class_5 | moment-base | head | 0.3860 | 0.0928 | 3 |
| ScreenType | per_class_5 | moment-base | lora | 0.4591 | 0.0221 | 3 |
| ScreenType | per_class_5 | moment-base | probe | 0.4766 | 0.0355 | 3 |
| ScreenType | per_class_5 | moment-base | scratch | 0.3830 | 0.0913 | 3 |
| ScreenType | per_class_5 | none | mr_hydra | 0.4269 | 0.1047 | 3 |
| ScreenType | per_class_5 | none | rocketpfn | 0.4912 | 0.0662 | 3 |
| SemgHandGenderCh2 | fraction_1.0 | chronos-bolt-base | ft_tabpfn | 0.9296 | 0.0064 | 3 |
| SemgHandGenderCh2 | fraction_1.0 | chronos-bolt-base | full | 0.9222 | 0.0000 | 3 |
| SemgHandGenderCh2 | fraction_1.0 | chronos-bolt-base | head | 0.7889 | 0.0111 | 3 |
| SemgHandGenderCh2 | fraction_1.0 | chronos-bolt-base | lora | 0.8259 | 0.0128 | 3 |
| SemgHandGenderCh2 | fraction_1.0 | chronos-bolt-base | probe | 0.8556 | 0.0000 | 3 |
| SemgHandGenderCh2 | fraction_1.0 | chronos-bolt-base | scratch | 0.6741 | 0.0339 | 3 |
| SemgHandGenderCh2 | fraction_1.0 | mantisv2 | ft_tabpfn | 0.9370 | 0.0064 | 3 |
| SemgHandGenderCh2 | fraction_1.0 | mantisv2 | full | 0.9407 | 0.0128 | 3 |
| SemgHandGenderCh2 | fraction_1.0 | mantisv2 | head | 0.7926 | 0.0064 | 3 |
| SemgHandGenderCh2 | fraction_1.0 | mantisv2 | lora | 0.9111 | 0.0192 | 3 |
| SemgHandGenderCh2 | fraction_1.0 | mantisv2 | probe | 0.8667 | 0.0000 | 3 |
| SemgHandGenderCh2 | fraction_1.0 | mantisv2 | scratch | 0.9111 | 0.0111 | 3 |
| SemgHandGenderCh2 | fraction_1.0 | moment-base | ft_tabpfn | 0.8074 | 0.0449 | 3 |
| SemgHandGenderCh2 | fraction_1.0 | moment-base | full | 0.7963 | 0.0339 | 3 |
| SemgHandGenderCh2 | fraction_1.0 | moment-base | head | 0.6333 | 0.0000 | 3 |
| SemgHandGenderCh2 | fraction_1.0 | moment-base | lora | 0.7963 | 0.0513 | 3 |
| SemgHandGenderCh2 | fraction_1.0 | moment-base | probe | 0.7222 | 0.0000 | 3 |
| SemgHandGenderCh2 | fraction_1.0 | moment-base | scratch | 0.7963 | 0.0321 | 3 |
| SemgHandGenderCh2 | fraction_1.0 | none | mr_hydra | 0.9370 | 0.0064 | 3 |
| SemgHandGenderCh2 | fraction_1.0 | none | rocketpfn | 0.9667 | 0.0000 | 3 |
| SemgHandGenderCh2 | per_class_5 | chronos-bolt-base | ft_tabpfn | 0.6889 | 0.0333 | 3 |
| SemgHandGenderCh2 | per_class_5 | chronos-bolt-base | full | 0.6852 | 0.0390 | 3 |
| SemgHandGenderCh2 | per_class_5 | chronos-bolt-base | head | 0.5741 | 0.0170 | 3 |
| SemgHandGenderCh2 | per_class_5 | chronos-bolt-base | lora | 0.6667 | 0.0484 | 3 |
| SemgHandGenderCh2 | per_class_5 | chronos-bolt-base | probe | 0.6222 | 0.0192 | 3 |
| SemgHandGenderCh2 | per_class_5 | chronos-bolt-base | scratch | 0.6148 | 0.0501 | 3 |
| SemgHandGenderCh2 | per_class_5 | mantisv2 | ft_tabpfn | 0.6593 | 0.0670 | 3 |
| SemgHandGenderCh2 | per_class_5 | mantisv2 | full | 0.6444 | 0.0619 | 3 |
| SemgHandGenderCh2 | per_class_5 | mantisv2 | head | 0.6704 | 0.0559 | 3 |
| SemgHandGenderCh2 | per_class_5 | mantisv2 | lora | 0.6370 | 0.0321 | 3 |
| SemgHandGenderCh2 | per_class_5 | mantisv2 | probe | 0.6148 | 0.0339 | 3 |
| SemgHandGenderCh2 | per_class_5 | mantisv2 | scratch | 0.6519 | 0.0280 | 3 |
| SemgHandGenderCh2 | per_class_5 | moment-base | ft_tabpfn | 0.5815 | 0.0390 | 3 |
| SemgHandGenderCh2 | per_class_5 | moment-base | full | 0.5704 | 0.0357 | 3 |
| SemgHandGenderCh2 | per_class_5 | moment-base | head | 0.6222 | 0.0000 | 3 |
| SemgHandGenderCh2 | per_class_5 | moment-base | lora | 0.6444 | 0.0333 | 3 |
| SemgHandGenderCh2 | per_class_5 | moment-base | probe | 0.6741 | 0.0231 | 3 |
| SemgHandGenderCh2 | per_class_5 | moment-base | scratch | 0.6815 | 0.0064 | 3 |
| SemgHandGenderCh2 | per_class_5 | none | mr_hydra | 0.6667 | 0.0949 | 3 |
| SemgHandGenderCh2 | per_class_5 | none | rocketpfn | 0.7259 | 0.0788 | 3 |
| SemgHandSubjectCh2 | fraction_1.0 | chronos-bolt-base | ft_tabpfn | 0.8765 | 0.0421 | 3 |
| SemgHandSubjectCh2 | fraction_1.0 | chronos-bolt-base | full | 0.8691 | 0.0350 | 3 |
| SemgHandSubjectCh2 | fraction_1.0 | chronos-bolt-base | head | 0.6889 | 0.0000 | 3 |
| SemgHandSubjectCh2 | fraction_1.0 | chronos-bolt-base | lora | 0.8840 | 0.0260 | 3 |
| SemgHandSubjectCh2 | fraction_1.0 | chronos-bolt-base | probe | 0.8148 | 0.0000 | 3 |
| SemgHandSubjectCh2 | fraction_1.0 | chronos-bolt-base | scratch | 0.5210 | 0.0086 | 3 |
| SemgHandSubjectCh2 | fraction_1.0 | mantisv2 | ft_tabpfn | 0.8864 | 0.0238 | 3 |
| SemgHandSubjectCh2 | fraction_1.0 | mantisv2 | full | 0.8889 | 0.0323 | 3 |
| SemgHandSubjectCh2 | fraction_1.0 | mantisv2 | head | 0.7111 | 0.0128 | 3 |
| SemgHandSubjectCh2 | fraction_1.0 | mantisv2 | lora | 0.8790 | 0.0043 | 3 |
| SemgHandSubjectCh2 | fraction_1.0 | mantisv2 | probe | 0.7407 | 0.0000 | 3 |
| SemgHandSubjectCh2 | fraction_1.0 | mantisv2 | scratch | 0.9210 | 0.0186 | 3 |
| SemgHandSubjectCh2 | fraction_1.0 | moment-base | ft_tabpfn | 0.7901 | 0.0260 | 3 |
| SemgHandSubjectCh2 | fraction_1.0 | moment-base | full | 0.7901 | 0.0260 | 3 |
| SemgHandSubjectCh2 | fraction_1.0 | moment-base | head | 0.5432 | 0.0043 | 3 |
| SemgHandSubjectCh2 | fraction_1.0 | moment-base | lora | 0.7333 | 0.0128 | 3 |
| SemgHandSubjectCh2 | fraction_1.0 | moment-base | probe | 0.7037 | 0.0000 | 3 |
| SemgHandSubjectCh2 | fraction_1.0 | moment-base | scratch | 0.8444 | 0.0412 | 3 |
| SemgHandSubjectCh2 | fraction_1.0 | none | mr_hydra | 0.8938 | 0.0043 | 3 |
| SemgHandSubjectCh2 | fraction_1.0 | none | rocketpfn | 0.9358 | 0.0043 | 3 |
| SemgHandSubjectCh2 | per_class_5 | chronos-bolt-base | ft_tabpfn | 0.6173 | 0.0704 | 3 |
| SemgHandSubjectCh2 | per_class_5 | chronos-bolt-base | full | 0.6074 | 0.0606 | 3 |
| SemgHandSubjectCh2 | per_class_5 | chronos-bolt-base | head | 0.5852 | 0.0534 | 3 |
| SemgHandSubjectCh2 | per_class_5 | chronos-bolt-base | lora | 0.5827 | 0.0373 | 3 |
| SemgHandSubjectCh2 | per_class_5 | chronos-bolt-base | probe | 0.6296 | 0.0323 | 3 |
| SemgHandSubjectCh2 | per_class_5 | chronos-bolt-base | scratch | 0.4123 | 0.0816 | 3 |
| SemgHandSubjectCh2 | per_class_5 | mantisv2 | ft_tabpfn | 0.5506 | 0.0380 | 3 |
| SemgHandSubjectCh2 | per_class_5 | mantisv2 | full | 0.5506 | 0.0504 | 3 |
| SemgHandSubjectCh2 | per_class_5 | mantisv2 | head | 0.5284 | 0.0526 | 3 |
| SemgHandSubjectCh2 | per_class_5 | mantisv2 | lora | 0.6074 | 0.0841 | 3 |
| SemgHandSubjectCh2 | per_class_5 | mantisv2 | probe | 0.5407 | 0.0534 | 3 |
| SemgHandSubjectCh2 | per_class_5 | mantisv2 | scratch | 0.6691 | 0.0493 | 3 |
| SemgHandSubjectCh2 | per_class_5 | moment-base | ft_tabpfn | 0.5136 | 0.0113 | 3 |
| SemgHandSubjectCh2 | per_class_5 | moment-base | full | 0.5136 | 0.0380 | 3 |
| SemgHandSubjectCh2 | per_class_5 | moment-base | head | 0.4790 | 0.0260 | 3 |
| SemgHandSubjectCh2 | per_class_5 | moment-base | lora | 0.5210 | 0.0731 | 3 |
| SemgHandSubjectCh2 | per_class_5 | moment-base | probe | 0.4346 | 0.0446 | 3 |
| SemgHandSubjectCh2 | per_class_5 | moment-base | scratch | 0.5284 | 0.0350 | 3 |
| SemgHandSubjectCh2 | per_class_5 | none | mr_hydra | 0.6667 | 0.0074 | 3 |
| SemgHandSubjectCh2 | per_class_5 | none | rocketpfn | 0.6642 | 0.0712 | 3 |
| ToeSegmentation2 | fraction_1.0 | chronos-bolt-base | ft_tabpfn | 0.9000 | 0.0000 | 3 |
| ToeSegmentation2 | fraction_1.0 | chronos-bolt-base | full | 0.9000 | 0.0000 | 3 |
| ToeSegmentation2 | fraction_1.0 | chronos-bolt-base | head | 0.8000 | 0.0000 | 3 |
| ToeSegmentation2 | fraction_1.0 | chronos-bolt-base | lora | 0.8000 | 0.0000 | 3 |
| ToeSegmentation2 | fraction_1.0 | chronos-bolt-base | probe | 0.9000 | 0.0000 | 3 |
| ToeSegmentation2 | fraction_1.0 | chronos-bolt-base | scratch | 0.9000 | 0.1000 | 3 |
| ToeSegmentation2 | fraction_1.0 | mantisv2 | ft_tabpfn | 0.9333 | 0.0577 | 3 |
| ToeSegmentation2 | fraction_1.0 | mantisv2 | full | 0.9333 | 0.0577 | 3 |
| ToeSegmentation2 | fraction_1.0 | mantisv2 | head | 0.9000 | 0.0000 | 3 |
| ToeSegmentation2 | fraction_1.0 | mantisv2 | lora | 0.9000 | 0.0000 | 3 |
| ToeSegmentation2 | fraction_1.0 | mantisv2 | probe | 0.9000 | 0.0000 | 3 |
| ToeSegmentation2 | fraction_1.0 | mantisv2 | scratch | 0.8667 | 0.0577 | 3 |
| ToeSegmentation2 | fraction_1.0 | moment-base | ft_tabpfn | 0.9000 | 0.0000 | 3 |
| ToeSegmentation2 | fraction_1.0 | moment-base | full | 0.9000 | 0.0000 | 3 |
| ToeSegmentation2 | fraction_1.0 | moment-base | head | 0.9000 | 0.0000 | 3 |
| ToeSegmentation2 | fraction_1.0 | moment-base | lora | 0.9000 | 0.0000 | 3 |
| ToeSegmentation2 | fraction_1.0 | moment-base | probe | 0.9000 | 0.0000 | 3 |
| ToeSegmentation2 | fraction_1.0 | moment-base | scratch | 0.6667 | 0.0577 | 3 |
| ToeSegmentation2 | fraction_1.0 | none | mr_hydra | 0.9000 | 0.0000 | 3 |
| ToeSegmentation2 | fraction_1.0 | none | rocketpfn | 0.9000 | 0.0000 | 3 |
| ToeSegmentation2 | per_class_5 | chronos-bolt-base | ft_tabpfn | 0.7667 | 0.0577 | 3 |
| ToeSegmentation2 | per_class_5 | chronos-bolt-base | full | 0.7667 | 0.0577 | 3 |
| ToeSegmentation2 | per_class_5 | chronos-bolt-base | head | 0.7667 | 0.0577 | 3 |
| ToeSegmentation2 | per_class_5 | chronos-bolt-base | lora | 0.7333 | 0.1528 | 3 |
| ToeSegmentation2 | per_class_5 | chronos-bolt-base | probe | 0.8000 | 0.0000 | 3 |
| ToeSegmentation2 | per_class_5 | chronos-bolt-base | scratch | 0.8333 | 0.1155 | 3 |
| ToeSegmentation2 | per_class_5 | mantisv2 | ft_tabpfn | 0.9333 | 0.0577 | 3 |
| ToeSegmentation2 | per_class_5 | mantisv2 | full | 0.9333 | 0.0577 | 3 |
| ToeSegmentation2 | per_class_5 | mantisv2 | head | 0.9000 | 0.0000 | 3 |
| ToeSegmentation2 | per_class_5 | mantisv2 | lora | 0.8667 | 0.0577 | 3 |
| ToeSegmentation2 | per_class_5 | mantisv2 | probe | 0.9333 | 0.0577 | 3 |
| ToeSegmentation2 | per_class_5 | mantisv2 | scratch | 0.8667 | 0.0577 | 3 |
| ToeSegmentation2 | per_class_5 | moment-base | ft_tabpfn | 0.9000 | 0.0000 | 3 |
| ToeSegmentation2 | per_class_5 | moment-base | full | 0.9000 | 0.0000 | 3 |
| ToeSegmentation2 | per_class_5 | moment-base | head | 0.8667 | 0.0577 | 3 |
| ToeSegmentation2 | per_class_5 | moment-base | lora | 0.9333 | 0.0577 | 3 |
| ToeSegmentation2 | per_class_5 | moment-base | probe | 0.9000 | 0.0000 | 3 |
| ToeSegmentation2 | per_class_5 | moment-base | scratch | 0.6333 | 0.0577 | 3 |
| ToeSegmentation2 | per_class_5 | none | mr_hydra | 0.7667 | 0.0577 | 3 |
| ToeSegmentation2 | per_class_5 | none | rocketpfn | 0.8000 | 0.0000 | 3 |
| TwoLeadECG | fraction_1.0 | chronos-bolt-base | ft_tabpfn | 0.8571 | 0.0000 | 3 |
| TwoLeadECG | fraction_1.0 | chronos-bolt-base | full | 0.8571 | 0.0000 | 3 |
| TwoLeadECG | fraction_1.0 | chronos-bolt-base | head | 0.8571 | 0.0000 | 3 |
| TwoLeadECG | fraction_1.0 | chronos-bolt-base | lora | 0.8571 | 0.0000 | 3 |
| TwoLeadECG | fraction_1.0 | chronos-bolt-base | probe | 1.0000 | 0.0000 | 3 |
| TwoLeadECG | fraction_1.0 | chronos-bolt-base | scratch | 0.5714 | 0.0000 | 3 |
| TwoLeadECG | fraction_1.0 | mantisv2 | ft_tabpfn | 1.0000 | 0.0000 | 3 |
| TwoLeadECG | fraction_1.0 | mantisv2 | full | 1.0000 | 0.0000 | 3 |
| TwoLeadECG | fraction_1.0 | mantisv2 | head | 0.9048 | 0.1650 | 3 |
| TwoLeadECG | fraction_1.0 | mantisv2 | lora | 1.0000 | 0.0000 | 3 |
| TwoLeadECG | fraction_1.0 | mantisv2 | probe | 1.0000 | 0.0000 | 3 |
| TwoLeadECG | fraction_1.0 | mantisv2 | scratch | 0.9048 | 0.0825 | 3 |
| TwoLeadECG | fraction_1.0 | moment-base | ft_tabpfn | 0.9524 | 0.0825 | 3 |
| TwoLeadECG | fraction_1.0 | moment-base | full | 0.9524 | 0.0825 | 3 |
| TwoLeadECG | fraction_1.0 | moment-base | head | 0.8095 | 0.0825 | 3 |
| TwoLeadECG | fraction_1.0 | moment-base | lora | 0.9048 | 0.0825 | 3 |
| TwoLeadECG | fraction_1.0 | moment-base | probe | 0.8571 | 0.0000 | 3 |
| TwoLeadECG | fraction_1.0 | moment-base | scratch | 0.5714 | 0.0000 | 3 |
| TwoLeadECG | fraction_1.0 | none | mr_hydra | 0.8571 | 0.0000 | 3 |
| TwoLeadECG | fraction_1.0 | none | rocketpfn | 1.0000 | 0.0000 | 3 |
| TwoLeadECG | per_class_5 | chronos-bolt-base | ft_tabpfn | 0.8571 | 0.1429 | 3 |
| TwoLeadECG | per_class_5 | chronos-bolt-base | full | 0.8571 | 0.1429 | 3 |
| TwoLeadECG | per_class_5 | chronos-bolt-base | head | 0.9048 | 0.0825 | 3 |
| TwoLeadECG | per_class_5 | chronos-bolt-base | lora | 0.8095 | 0.0825 | 3 |
| TwoLeadECG | per_class_5 | chronos-bolt-base | probe | 0.8571 | 0.1429 | 3 |
| TwoLeadECG | per_class_5 | chronos-bolt-base | scratch | 0.6667 | 0.2182 | 3 |
| TwoLeadECG | per_class_5 | mantisv2 | ft_tabpfn | 1.0000 | 0.0000 | 3 |
| TwoLeadECG | per_class_5 | mantisv2 | full | 1.0000 | 0.0000 | 3 |
| TwoLeadECG | per_class_5 | mantisv2 | head | 0.8571 | 0.2474 | 3 |
| TwoLeadECG | per_class_5 | mantisv2 | lora | 1.0000 | 0.0000 | 3 |
| TwoLeadECG | per_class_5 | mantisv2 | probe | 0.8571 | 0.2474 | 3 |
| TwoLeadECG | per_class_5 | mantisv2 | scratch | 0.8571 | 0.0000 | 3 |
| TwoLeadECG | per_class_5 | moment-base | ft_tabpfn | 0.9048 | 0.0825 | 3 |
| TwoLeadECG | per_class_5 | moment-base | full | 0.9048 | 0.0825 | 3 |
| TwoLeadECG | per_class_5 | moment-base | head | 0.7619 | 0.1650 | 3 |
| TwoLeadECG | per_class_5 | moment-base | lora | 0.8571 | 0.1429 | 3 |
| TwoLeadECG | per_class_5 | moment-base | probe | 0.8571 | 0.0000 | 3 |
| TwoLeadECG | per_class_5 | moment-base | scratch | 0.6190 | 0.0825 | 3 |
| TwoLeadECG | per_class_5 | none | mr_hydra | 0.9524 | 0.0825 | 3 |
| TwoLeadECG | per_class_5 | none | rocketpfn | 1.0000 | 0.0000 | 3 |
| TwoPatterns | fraction_1.0 | chronos-bolt-base | ft_tabpfn | 0.9989 | 0.0019 | 3 |
| TwoPatterns | fraction_1.0 | chronos-bolt-base | full | 0.9978 | 0.0038 | 3 |
| TwoPatterns | fraction_1.0 | chronos-bolt-base | head | 0.8833 | 0.0033 | 3 |
| TwoPatterns | fraction_1.0 | chronos-bolt-base | lora | 1.0000 | 0.0000 | 3 |
| TwoPatterns | fraction_1.0 | chronos-bolt-base | probe | 0.9667 | 0.0000 | 3 |
| TwoPatterns | fraction_1.0 | chronos-bolt-base | scratch | 0.7333 | 0.0088 | 3 |
| TwoPatterns | fraction_1.0 | mantisv2 | ft_tabpfn | 1.0000 | 0.0000 | 3 |
| TwoPatterns | fraction_1.0 | mantisv2 | full | 1.0000 | 0.0000 | 3 |
| TwoPatterns | fraction_1.0 | mantisv2 | head | 0.8944 | 0.0069 | 3 |
| TwoPatterns | fraction_1.0 | mantisv2 | lora | 1.0000 | 0.0000 | 3 |
| TwoPatterns | fraction_1.0 | mantisv2 | probe | 0.9533 | 0.0000 | 3 |
| TwoPatterns | fraction_1.0 | mantisv2 | scratch | 0.9956 | 0.0038 | 3 |
| TwoPatterns | fraction_1.0 | moment-base | ft_tabpfn | 1.0000 | 0.0000 | 3 |
| TwoPatterns | fraction_1.0 | moment-base | full | 1.0000 | 0.0000 | 3 |
| TwoPatterns | fraction_1.0 | moment-base | head | 0.6511 | 0.0051 | 3 |
| TwoPatterns | fraction_1.0 | moment-base | lora | 0.9978 | 0.0038 | 3 |
| TwoPatterns | fraction_1.0 | moment-base | probe | 0.9800 | 0.0000 | 3 |
| TwoPatterns | fraction_1.0 | moment-base | scratch | 0.9367 | 0.0067 | 3 |
| TwoPatterns | fraction_1.0 | none | mr_hydra | 1.0000 | 0.0000 | 3 |
| TwoPatterns | fraction_1.0 | none | rocketpfn | 1.0000 | 0.0000 | 3 |
| TwoPatterns | per_class_5 | chronos-bolt-base | ft_tabpfn | 0.6044 | 0.0778 | 3 |
| TwoPatterns | per_class_5 | chronos-bolt-base | full | 0.6056 | 0.0740 | 3 |
| TwoPatterns | per_class_5 | chronos-bolt-base | head | 0.5444 | 0.0212 | 3 |
| TwoPatterns | per_class_5 | chronos-bolt-base | lora | 0.7256 | 0.1203 | 3 |
| TwoPatterns | per_class_5 | chronos-bolt-base | probe | 0.6267 | 0.0260 | 3 |
| TwoPatterns | per_class_5 | chronos-bolt-base | scratch | 0.3622 | 0.0320 | 3 |
| TwoPatterns | per_class_5 | mantisv2 | ft_tabpfn | 0.7644 | 0.0486 | 3 |
| TwoPatterns | per_class_5 | mantisv2 | full | 0.7467 | 0.0481 | 3 |
| TwoPatterns | per_class_5 | mantisv2 | head | 0.6511 | 0.0505 | 3 |
| TwoPatterns | per_class_5 | mantisv2 | lora | 0.7656 | 0.0398 | 3 |
| TwoPatterns | per_class_5 | mantisv2 | probe | 0.6733 | 0.0328 | 3 |
| TwoPatterns | per_class_5 | mantisv2 | scratch | 0.6978 | 0.0267 | 3 |
| TwoPatterns | per_class_5 | moment-base | ft_tabpfn | 0.6667 | 0.0546 | 3 |
| TwoPatterns | per_class_5 | moment-base | full | 0.6678 | 0.0444 | 3 |
| TwoPatterns | per_class_5 | moment-base | head | 0.4956 | 0.0448 | 3 |
| TwoPatterns | per_class_5 | moment-base | lora | 0.6778 | 0.0386 | 3 |
| TwoPatterns | per_class_5 | moment-base | probe | 0.5689 | 0.0568 | 3 |
| TwoPatterns | per_class_5 | moment-base | scratch | 0.4344 | 0.0336 | 3 |
| TwoPatterns | per_class_5 | none | mr_hydra | 0.7811 | 0.0280 | 3 |
| TwoPatterns | per_class_5 | none | rocketpfn | 0.8367 | 0.0100 | 3 |
| UWaveGestureLibraryAll | fraction_1.0 | chronos-bolt-base | ft_tabpfn | 0.9603 | 0.0043 | 3 |
| UWaveGestureLibraryAll | fraction_1.0 | chronos-bolt-base | full | 0.9591 | 0.0074 | 3 |
| UWaveGestureLibraryAll | fraction_1.0 | chronos-bolt-base | head | 0.8699 | 0.0037 | 3 |
| UWaveGestureLibraryAll | fraction_1.0 | chronos-bolt-base | lora | 0.9653 | 0.0021 | 3 |
| UWaveGestureLibraryAll | fraction_1.0 | chronos-bolt-base | probe | 0.9480 | 0.0000 | 3 |
| UWaveGestureLibraryAll | fraction_1.0 | chronos-bolt-base | scratch | 0.3333 | 0.0191 | 3 |
| UWaveGestureLibraryAll | fraction_1.0 | mantisv2 | ft_tabpfn | 0.9455 | 0.0183 | 3 |
| UWaveGestureLibraryAll | fraction_1.0 | mantisv2 | full | 0.9504 | 0.0141 | 3 |
| UWaveGestureLibraryAll | fraction_1.0 | mantisv2 | head | 0.7918 | 0.0037 | 3 |
| UWaveGestureLibraryAll | fraction_1.0 | mantisv2 | lora | 0.9480 | 0.0037 | 3 |
| UWaveGestureLibraryAll | fraction_1.0 | mantisv2 | probe | 0.8364 | 0.0000 | 3 |
| UWaveGestureLibraryAll | fraction_1.0 | mantisv2 | scratch | 0.9480 | 0.0000 | 3 |
| UWaveGestureLibraryAll | fraction_1.0 | moment-base | ft_tabpfn | 0.9504 | 0.0077 | 3 |
| UWaveGestureLibraryAll | fraction_1.0 | moment-base | full | 0.9480 | 0.0112 | 3 |
| UWaveGestureLibraryAll | fraction_1.0 | moment-base | head | 0.5985 | 0.0098 | 3 |
| UWaveGestureLibraryAll | fraction_1.0 | moment-base | lora | 0.9380 | 0.0077 | 3 |
| UWaveGestureLibraryAll | fraction_1.0 | moment-base | probe | 0.9145 | 0.0000 | 3 |
| UWaveGestureLibraryAll | fraction_1.0 | moment-base | scratch | 0.9343 | 0.0150 | 3 |
| UWaveGestureLibraryAll | fraction_1.0 | none | mr_hydra | 0.9703 | 0.0000 | 3 |
| UWaveGestureLibraryAll | fraction_1.0 | none | rocketpfn | 0.9603 | 0.0021 | 3 |
| UWaveGestureLibraryAll | per_class_5 | chronos-bolt-base | ft_tabpfn | 0.8005 | 0.0281 | 3 |
| UWaveGestureLibraryAll | per_class_5 | chronos-bolt-base | full | 0.7955 | 0.0290 | 3 |
| UWaveGestureLibraryAll | per_class_5 | chronos-bolt-base | head | 0.7274 | 0.0284 | 3 |
| UWaveGestureLibraryAll | per_class_5 | chronos-bolt-base | lora | 0.8129 | 0.0264 | 3 |
| UWaveGestureLibraryAll | per_class_5 | chronos-bolt-base | probe | 0.8340 | 0.0300 | 3 |
| UWaveGestureLibraryAll | per_class_5 | chronos-bolt-base | scratch | 0.1945 | 0.0205 | 3 |
| UWaveGestureLibraryAll | per_class_5 | mantisv2 | ft_tabpfn | 0.6406 | 0.0239 | 3 |
| UWaveGestureLibraryAll | per_class_5 | mantisv2 | full | 0.6506 | 0.0162 | 3 |
| UWaveGestureLibraryAll | per_class_5 | mantisv2 | head | 0.5353 | 0.0324 | 3 |
| UWaveGestureLibraryAll | per_class_5 | mantisv2 | lora | 0.6159 | 0.0150 | 3 |
| UWaveGestureLibraryAll | per_class_5 | mantisv2 | probe | 0.5626 | 0.0351 | 3 |
| UWaveGestureLibraryAll | per_class_5 | mantisv2 | scratch | 0.7522 | 0.0459 | 3 |
| UWaveGestureLibraryAll | per_class_5 | moment-base | ft_tabpfn | 0.7051 | 0.0646 | 3 |
| UWaveGestureLibraryAll | per_class_5 | moment-base | full | 0.7138 | 0.0651 | 3 |
| UWaveGestureLibraryAll | per_class_5 | moment-base | head | 0.5341 | 0.0183 | 3 |
| UWaveGestureLibraryAll | per_class_5 | moment-base | lora | 0.6332 | 0.0558 | 3 |
| UWaveGestureLibraryAll | per_class_5 | moment-base | probe | 0.6431 | 0.0318 | 3 |
| UWaveGestureLibraryAll | per_class_5 | moment-base | scratch | 0.7299 | 0.0431 | 3 |
| UWaveGestureLibraryAll | per_class_5 | none | mr_hydra | 0.9219 | 0.0207 | 3 |
| UWaveGestureLibraryAll | per_class_5 | none | rocketpfn | 0.7906 | 0.0633 | 3 |
| UWaveGestureLibraryX | fraction_1.0 | chronos-bolt-base | ft_tabpfn | 0.8067 | 0.0074 | 3 |
| UWaveGestureLibraryX | fraction_1.0 | chronos-bolt-base | full | 0.8005 | 0.0057 | 3 |
| UWaveGestureLibraryX | fraction_1.0 | chronos-bolt-base | head | 0.6741 | 0.0021 | 3 |
| UWaveGestureLibraryX | fraction_1.0 | chronos-bolt-base | lora | 0.8005 | 0.0141 | 3 |
| UWaveGestureLibraryX | fraction_1.0 | chronos-bolt-base | probe | 0.7807 | 0.0000 | 3 |
| UWaveGestureLibraryX | fraction_1.0 | chronos-bolt-base | scratch | 0.5551 | 0.0218 | 3 |
| UWaveGestureLibraryX | fraction_1.0 | mantisv2 | ft_tabpfn | 0.8377 | 0.0107 | 3 |
| UWaveGestureLibraryX | fraction_1.0 | mantisv2 | full | 0.8476 | 0.0112 | 3 |
| UWaveGestureLibraryX | fraction_1.0 | mantisv2 | head | 0.7708 | 0.0057 | 3 |
| UWaveGestureLibraryX | fraction_1.0 | mantisv2 | lora | 0.8352 | 0.0227 | 3 |
| UWaveGestureLibraryX | fraction_1.0 | mantisv2 | probe | 0.7472 | 0.0000 | 3 |
| UWaveGestureLibraryX | fraction_1.0 | mantisv2 | scratch | 0.8166 | 0.0086 | 3 |
| UWaveGestureLibraryX | fraction_1.0 | moment-base | ft_tabpfn | 0.8191 | 0.0094 | 3 |
| UWaveGestureLibraryX | fraction_1.0 | moment-base | full | 0.8240 | 0.0086 | 3 |
| UWaveGestureLibraryX | fraction_1.0 | moment-base | head | 0.6753 | 0.0043 | 3 |
| UWaveGestureLibraryX | fraction_1.0 | moment-base | lora | 0.8055 | 0.0239 | 3 |
| UWaveGestureLibraryX | fraction_1.0 | moment-base | probe | 0.8104 | 0.0000 | 3 |
| UWaveGestureLibraryX | fraction_1.0 | moment-base | scratch | 0.7336 | 0.0141 | 3 |
| UWaveGestureLibraryX | fraction_1.0 | none | mr_hydra | 0.8773 | 0.0064 | 3 |
| UWaveGestureLibraryX | fraction_1.0 | none | rocketpfn | 0.8736 | 0.0000 | 3 |
| UWaveGestureLibraryX | per_class_5 | chronos-bolt-base | ft_tabpfn | 0.6716 | 0.0527 | 3 |
| UWaveGestureLibraryX | per_class_5 | chronos-bolt-base | full | 0.6704 | 0.0539 | 3 |
| UWaveGestureLibraryX | per_class_5 | chronos-bolt-base | head | 0.5341 | 0.0218 | 3 |
| UWaveGestureLibraryX | per_class_5 | chronos-bolt-base | lora | 0.6109 | 0.0187 | 3 |
| UWaveGestureLibraryX | per_class_5 | chronos-bolt-base | probe | 0.5700 | 0.0408 | 3 |
| UWaveGestureLibraryX | per_class_5 | chronos-bolt-base | scratch | 0.2255 | 0.0281 | 3 |
| UWaveGestureLibraryX | per_class_5 | mantisv2 | ft_tabpfn | 0.6506 | 0.0579 | 3 |
| UWaveGestureLibraryX | per_class_5 | mantisv2 | full | 0.6617 | 0.0464 | 3 |
| UWaveGestureLibraryX | per_class_5 | mantisv2 | head | 0.5626 | 0.0120 | 3 |
| UWaveGestureLibraryX | per_class_5 | mantisv2 | lora | 0.6047 | 0.0408 | 3 |
| UWaveGestureLibraryX | per_class_5 | mantisv2 | probe | 0.5787 | 0.0205 | 3 |
| UWaveGestureLibraryX | per_class_5 | mantisv2 | scratch | 0.6258 | 0.0269 | 3 |
| UWaveGestureLibraryX | per_class_5 | moment-base | ft_tabpfn | 0.6803 | 0.0304 | 3 |
| UWaveGestureLibraryX | per_class_5 | moment-base | full | 0.6877 | 0.0359 | 3 |
| UWaveGestureLibraryX | per_class_5 | moment-base | head | 0.5923 | 0.0264 | 3 |
| UWaveGestureLibraryX | per_class_5 | moment-base | lora | 0.6729 | 0.0226 | 3 |
| UWaveGestureLibraryX | per_class_5 | moment-base | probe | 0.6419 | 0.0176 | 3 |
| UWaveGestureLibraryX | per_class_5 | moment-base | scratch | 0.5960 | 0.0345 | 3 |
| UWaveGestureLibraryX | per_class_5 | none | mr_hydra | 0.7138 | 0.0290 | 3 |
| UWaveGestureLibraryX | per_class_5 | none | rocketpfn | 0.7138 | 0.0268 | 3 |
| UWaveGestureLibraryZ | fraction_1.0 | chronos-bolt-base | ft_tabpfn | 0.7410 | 0.0057 | 3 |
| UWaveGestureLibraryZ | fraction_1.0 | chronos-bolt-base | full | 0.7385 | 0.0057 | 3 |
| UWaveGestureLibraryZ | fraction_1.0 | chronos-bolt-base | head | 0.6642 | 0.0021 | 3 |
| UWaveGestureLibraryZ | fraction_1.0 | chronos-bolt-base | lora | 0.7348 | 0.0021 | 3 |
| UWaveGestureLibraryZ | fraction_1.0 | chronos-bolt-base | probe | 0.7138 | 0.0000 | 3 |
| UWaveGestureLibraryZ | fraction_1.0 | chronos-bolt-base | scratch | 0.4201 | 0.0193 | 3 |
| UWaveGestureLibraryZ | fraction_1.0 | mantisv2 | ft_tabpfn | 0.7658 | 0.0112 | 3 |
| UWaveGestureLibraryZ | fraction_1.0 | mantisv2 | full | 0.7708 | 0.0150 | 3 |
| UWaveGestureLibraryZ | fraction_1.0 | mantisv2 | head | 0.7162 | 0.0094 | 3 |
| UWaveGestureLibraryZ | fraction_1.0 | mantisv2 | lora | 0.7423 | 0.0057 | 3 |
| UWaveGestureLibraryZ | fraction_1.0 | mantisv2 | probe | 0.6840 | 0.0000 | 3 |
| UWaveGestureLibraryZ | fraction_1.0 | mantisv2 | scratch | 0.7361 | 0.0149 | 3 |
| UWaveGestureLibraryZ | fraction_1.0 | moment-base | ft_tabpfn | 0.7150 | 0.0021 | 3 |
| UWaveGestureLibraryZ | fraction_1.0 | moment-base | full | 0.7200 | 0.0114 | 3 |
| UWaveGestureLibraryZ | fraction_1.0 | moment-base | head | 0.5576 | 0.0037 | 3 |
| UWaveGestureLibraryZ | fraction_1.0 | moment-base | lora | 0.6914 | 0.0149 | 3 |
| UWaveGestureLibraryZ | fraction_1.0 | moment-base | probe | 0.7175 | 0.0000 | 3 |
| UWaveGestureLibraryZ | fraction_1.0 | moment-base | scratch | 0.6902 | 0.0141 | 3 |
| UWaveGestureLibraryZ | fraction_1.0 | none | mr_hydra | 0.7596 | 0.0077 | 3 |
| UWaveGestureLibraryZ | fraction_1.0 | none | rocketpfn | 0.7646 | 0.0021 | 3 |
| UWaveGestureLibraryZ | per_class_5 | chronos-bolt-base | ft_tabpfn | 0.5849 | 0.0176 | 3 |
| UWaveGestureLibraryZ | per_class_5 | chronos-bolt-base | full | 0.5923 | 0.0274 | 3 |
| UWaveGestureLibraryZ | per_class_5 | chronos-bolt-base | head | 0.5291 | 0.0114 | 3 |
| UWaveGestureLibraryZ | per_class_5 | chronos-bolt-base | lora | 0.5551 | 0.0312 | 3 |
| UWaveGestureLibraryZ | per_class_5 | chronos-bolt-base | probe | 0.5836 | 0.0074 | 3 |
| UWaveGestureLibraryZ | per_class_5 | chronos-bolt-base | scratch | 0.2069 | 0.0248 | 3 |
| UWaveGestureLibraryZ | per_class_5 | mantisv2 | ft_tabpfn | 0.5812 | 0.0279 | 3 |
| UWaveGestureLibraryZ | per_class_5 | mantisv2 | full | 0.5874 | 0.0318 | 3 |
| UWaveGestureLibraryZ | per_class_5 | mantisv2 | head | 0.4944 | 0.0717 | 3 |
| UWaveGestureLibraryZ | per_class_5 | mantisv2 | lora | 0.5539 | 0.0366 | 3 |
| UWaveGestureLibraryZ | per_class_5 | mantisv2 | probe | 0.5366 | 0.0909 | 3 |
| UWaveGestureLibraryZ | per_class_5 | mantisv2 | scratch | 0.5502 | 0.0162 | 3 |
| UWaveGestureLibraryZ | per_class_5 | moment-base | ft_tabpfn | 0.6097 | 0.0451 | 3 |
| UWaveGestureLibraryZ | per_class_5 | moment-base | full | 0.6121 | 0.0397 | 3 |
| UWaveGestureLibraryZ | per_class_5 | moment-base | head | 0.5762 | 0.0324 | 3 |
| UWaveGestureLibraryZ | per_class_5 | moment-base | lora | 0.5985 | 0.0452 | 3 |
| UWaveGestureLibraryZ | per_class_5 | moment-base | probe | 0.5985 | 0.0170 | 3 |
| UWaveGestureLibraryZ | per_class_5 | moment-base | scratch | 0.5056 | 0.0074 | 3 |
| UWaveGestureLibraryZ | per_class_5 | none | mr_hydra | 0.6444 | 0.0465 | 3 |
| UWaveGestureLibraryZ | per_class_5 | none | rocketpfn | 0.6171 | 0.0244 | 3 |
| WormsTwoClass | fraction_1.0 | chronos-bolt-base | ft_tabpfn | 0.6909 | 0.0182 | 3 |
| WormsTwoClass | fraction_1.0 | chronos-bolt-base | full | 0.6848 | 0.0105 | 3 |
| WormsTwoClass | fraction_1.0 | chronos-bolt-base | head | 0.6364 | 0.0182 | 3 |
| WormsTwoClass | fraction_1.0 | chronos-bolt-base | lora | 0.7091 | 0.0481 | 3 |
| WormsTwoClass | fraction_1.0 | chronos-bolt-base | probe | 0.6909 | 0.0000 | 3 |
| WormsTwoClass | fraction_1.0 | chronos-bolt-base | scratch | 0.4606 | 0.0584 | 3 |
| WormsTwoClass | fraction_1.0 | mantisv2 | ft_tabpfn | 0.7212 | 0.0525 | 3 |
| WormsTwoClass | fraction_1.0 | mantisv2 | full | 0.7273 | 0.0481 | 3 |
| WormsTwoClass | fraction_1.0 | mantisv2 | head | 0.6242 | 0.0105 | 3 |
| WormsTwoClass | fraction_1.0 | mantisv2 | lora | 0.7394 | 0.0688 | 3 |
| WormsTwoClass | fraction_1.0 | mantisv2 | probe | 0.6909 | 0.0000 | 3 |
| WormsTwoClass | fraction_1.0 | mantisv2 | scratch | 0.7030 | 0.0278 | 3 |
| WormsTwoClass | fraction_1.0 | moment-base | ft_tabpfn | 0.7212 | 0.0278 | 3 |
| WormsTwoClass | fraction_1.0 | moment-base | full | 0.7212 | 0.0278 | 3 |
| WormsTwoClass | fraction_1.0 | moment-base | head | 0.6909 | 0.0000 | 3 |
| WormsTwoClass | fraction_1.0 | moment-base | lora | 0.6970 | 0.0105 | 3 |
| WormsTwoClass | fraction_1.0 | moment-base | probe | 0.7091 | 0.0000 | 3 |
| WormsTwoClass | fraction_1.0 | moment-base | scratch | 0.7515 | 0.0555 | 3 |
| WormsTwoClass | fraction_1.0 | none | mr_hydra | 0.7030 | 0.0278 | 3 |
| WormsTwoClass | fraction_1.0 | none | rocketpfn | 0.7152 | 0.0105 | 3 |
| WormsTwoClass | per_class_5 | chronos-bolt-base | ft_tabpfn | 0.6485 | 0.1001 | 3 |
| WormsTwoClass | per_class_5 | chronos-bolt-base | full | 0.6485 | 0.1001 | 3 |
| WormsTwoClass | per_class_5 | chronos-bolt-base | head | 0.4788 | 0.0105 | 3 |
| WormsTwoClass | per_class_5 | chronos-bolt-base | lora | 0.6121 | 0.0757 | 3 |
| WormsTwoClass | per_class_5 | chronos-bolt-base | probe | 0.6000 | 0.0945 | 3 |
| WormsTwoClass | per_class_5 | chronos-bolt-base | scratch | 0.4303 | 0.0210 | 3 |
| WormsTwoClass | per_class_5 | mantisv2 | ft_tabpfn | 0.6424 | 0.1169 | 3 |
| WormsTwoClass | per_class_5 | mantisv2 | full | 0.6545 | 0.0793 | 3 |
| WormsTwoClass | per_class_5 | mantisv2 | head | 0.5939 | 0.0584 | 3 |
| WormsTwoClass | per_class_5 | mantisv2 | lora | 0.6788 | 0.0105 | 3 |
| WormsTwoClass | per_class_5 | mantisv2 | probe | 0.6485 | 0.0859 | 3 |
| WormsTwoClass | per_class_5 | mantisv2 | scratch | 0.6424 | 0.0278 | 3 |
| WormsTwoClass | per_class_5 | moment-base | ft_tabpfn | 0.6788 | 0.0688 | 3 |
| WormsTwoClass | per_class_5 | moment-base | full | 0.6788 | 0.0688 | 3 |
| WormsTwoClass | per_class_5 | moment-base | head | 0.6121 | 0.0897 | 3 |
| WormsTwoClass | per_class_5 | moment-base | lora | 0.6182 | 0.1012 | 3 |
| WormsTwoClass | per_class_5 | moment-base | probe | 0.6303 | 0.0735 | 3 |
| WormsTwoClass | per_class_5 | moment-base | scratch | 0.5030 | 0.0210 | 3 |
| WormsTwoClass | per_class_5 | none | mr_hydra | 0.6909 | 0.0315 | 3 |
| WormsTwoClass | per_class_5 | none | rocketpfn | 0.6788 | 0.0210 | 3 |

## Comparisons to model-free references

Seed spread is pooled SD, `sqrt((var_arm + var_reference) / 2)`, ddof=1; mean seed SD averages eligible dataset-level pooled SDs.

| model | arm | budget | reference | mean Δ | across-dataset SD (ddof=1) | mean seed SD | n datasets |
|---|---|---|---|---:|---:|---:|---:|
| chronos-bolt-base | ft_tabpfn | fraction_1.0 | mr_hydra | -0.0196 | 0.0484 | 0.0094 | 20 |
| chronos-bolt-base | ft_tabpfn | fraction_1.0 | rocketpfn | -0.0397 | 0.0463 | 0.0086 | 20 |
| chronos-bolt-base | ft_tabpfn | per_class_5 | mr_hydra | -0.0713 | 0.0924 | 0.0631 | 20 |
| chronos-bolt-base | ft_tabpfn | per_class_5 | rocketpfn | -0.0734 | 0.0930 | 0.0638 | 20 |
| chronos-bolt-base | full | fraction_1.0 | mr_hydra | -0.0232 | 0.0495 | 0.0105 | 20 |
| chronos-bolt-base | full | fraction_1.0 | rocketpfn | -0.0433 | 0.0467 | 0.0095 | 20 |
| chronos-bolt-base | full | per_class_5 | mr_hydra | -0.0738 | 0.0936 | 0.0652 | 20 |
| chronos-bolt-base | full | per_class_5 | rocketpfn | -0.0759 | 0.0927 | 0.0660 | 20 |
| chronos-bolt-base | head | fraction_1.0 | mr_hydra | -0.1199 | 0.1010 | 0.0077 | 20 |
| chronos-bolt-base | head | fraction_1.0 | rocketpfn | -0.1400 | 0.0910 | 0.0068 | 20 |
| chronos-bolt-base | head | per_class_5 | mr_hydra | -0.0987 | 0.0970 | 0.0480 | 20 |
| chronos-bolt-base | head | per_class_5 | rocketpfn | -0.1009 | 0.0965 | 0.0488 | 20 |
| chronos-bolt-base | lora | fraction_1.0 | mr_hydra | -0.0336 | 0.0652 | 0.0131 | 20 |
| chronos-bolt-base | lora | fraction_1.0 | rocketpfn | -0.0537 | 0.0607 | 0.0126 | 20 |
| chronos-bolt-base | lora | per_class_5 | mr_hydra | -0.0583 | 0.0968 | 0.0596 | 20 |
| chronos-bolt-base | lora | per_class_5 | rocketpfn | -0.0605 | 0.0870 | 0.0613 | 20 |
| chronos-bolt-base | probe | fraction_1.0 | mr_hydra | -0.0393 | 0.0661 | 0.0028 | 20 |
| chronos-bolt-base | probe | fraction_1.0 | rocketpfn | -0.0594 | 0.0601 | 0.0016 | 20 |
| chronos-bolt-base | probe | per_class_5 | mr_hydra | -0.0594 | 0.0813 | 0.0536 | 20 |
| chronos-bolt-base | probe | per_class_5 | rocketpfn | -0.0616 | 0.0854 | 0.0546 | 20 |
| chronos-bolt-base | scratch | fraction_1.0 | mr_hydra | -0.2961 | 0.1952 | 0.0164 | 20 |
| chronos-bolt-base | scratch | fraction_1.0 | rocketpfn | -0.3162 | 0.1849 | 0.0160 | 20 |
| chronos-bolt-base | scratch | per_class_5 | mr_hydra | -0.2711 | 0.2077 | 0.0754 | 20 |
| chronos-bolt-base | scratch | per_class_5 | rocketpfn | -0.2732 | 0.1762 | 0.0761 | 20 |
| mantisv2 | ft_tabpfn | fraction_1.0 | mr_hydra | -0.0040 | 0.0466 | 0.0159 | 20 |
| mantisv2 | ft_tabpfn | fraction_1.0 | rocketpfn | -0.0241 | 0.0519 | 0.0154 | 20 |
| mantisv2 | ft_tabpfn | per_class_5 | mr_hydra | -0.0311 | 0.0915 | 0.0551 | 20 |
| mantisv2 | ft_tabpfn | per_class_5 | rocketpfn | -0.0332 | 0.0688 | 0.0559 | 20 |
| mantisv2 | full | fraction_1.0 | mr_hydra | -0.0018 | 0.0477 | 0.0151 | 20 |
| mantisv2 | full | fraction_1.0 | rocketpfn | -0.0219 | 0.0530 | 0.0146 | 20 |
| mantisv2 | full | per_class_5 | mr_hydra | -0.0326 | 0.0884 | 0.0550 | 20 |
| mantisv2 | full | per_class_5 | rocketpfn | -0.0347 | 0.0668 | 0.0555 | 20 |
| mantisv2 | head | fraction_1.0 | mr_hydra | -0.0864 | 0.0689 | 0.0147 | 20 |
| mantisv2 | head | fraction_1.0 | rocketpfn | -0.1065 | 0.0834 | 0.0139 | 20 |
| mantisv2 | head | per_class_5 | mr_hydra | -0.0858 | 0.1141 | 0.0599 | 20 |
| mantisv2 | head | per_class_5 | rocketpfn | -0.0880 | 0.0996 | 0.0617 | 20 |
| mantisv2 | lora | fraction_1.0 | mr_hydra | -0.0232 | 0.0603 | 0.0107 | 20 |
| mantisv2 | lora | fraction_1.0 | rocketpfn | -0.0433 | 0.0732 | 0.0104 | 20 |
| mantisv2 | lora | per_class_5 | mr_hydra | -0.0392 | 0.0891 | 0.0484 | 20 |
| mantisv2 | lora | per_class_5 | rocketpfn | -0.0413 | 0.0696 | 0.0490 | 20 |
| mantisv2 | probe | fraction_1.0 | mr_hydra | -0.0477 | 0.0773 | 0.0028 | 20 |
| mantisv2 | probe | fraction_1.0 | rocketpfn | -0.0678 | 0.0909 | 0.0016 | 20 |
| mantisv2 | probe | per_class_5 | mr_hydra | -0.0718 | 0.1126 | 0.0637 | 20 |
| mantisv2 | probe | per_class_5 | rocketpfn | -0.0739 | 0.1023 | 0.0661 | 20 |
| mantisv2 | scratch | fraction_1.0 | mr_hydra | -0.0313 | 0.0653 | 0.0143 | 20 |
| mantisv2 | scratch | fraction_1.0 | rocketpfn | -0.0514 | 0.0767 | 0.0138 | 20 |
| mantisv2 | scratch | per_class_5 | mr_hydra | -0.0435 | 0.0839 | 0.0501 | 20 |
| mantisv2 | scratch | per_class_5 | rocketpfn | -0.0456 | 0.0743 | 0.0506 | 20 |
| moment-base | ft_tabpfn | fraction_1.0 | mr_hydra | -0.0372 | 0.0549 | 0.0150 | 20 |
| moment-base | ft_tabpfn | fraction_1.0 | rocketpfn | -0.0573 | 0.0656 | 0.0144 | 20 |
| moment-base | ft_tabpfn | per_class_5 | mr_hydra | -0.0575 | 0.0969 | 0.0511 | 20 |
| moment-base | ft_tabpfn | per_class_5 | rocketpfn | -0.0596 | 0.0812 | 0.0531 | 20 |
| moment-base | full | fraction_1.0 | mr_hydra | -0.0374 | 0.0559 | 0.0148 | 20 |
| moment-base | full | fraction_1.0 | rocketpfn | -0.0575 | 0.0659 | 0.0142 | 20 |
| moment-base | full | per_class_5 | mr_hydra | -0.0556 | 0.0908 | 0.0515 | 20 |
| moment-base | full | per_class_5 | rocketpfn | -0.0578 | 0.0781 | 0.0526 | 20 |
| moment-base | head | fraction_1.0 | mr_hydra | -0.2010 | 0.1550 | 0.0079 | 20 |
| moment-base | head | fraction_1.0 | rocketpfn | -0.2211 | 0.1415 | 0.0068 | 20 |
| moment-base | head | per_class_5 | mr_hydra | -0.1535 | 0.1616 | 0.0579 | 20 |
| moment-base | head | per_class_5 | rocketpfn | -0.1556 | 0.1380 | 0.0605 | 20 |
| moment-base | lora | fraction_1.0 | mr_hydra | -0.0527 | 0.0618 | 0.0153 | 20 |
| moment-base | lora | fraction_1.0 | rocketpfn | -0.0728 | 0.0741 | 0.0147 | 20 |
| moment-base | lora | per_class_5 | mr_hydra | -0.0557 | 0.1040 | 0.0575 | 20 |
| moment-base | lora | per_class_5 | rocketpfn | -0.0578 | 0.0827 | 0.0594 | 20 |
| moment-base | probe | fraction_1.0 | mr_hydra | -0.0711 | 0.0859 | 0.0028 | 20 |
| moment-base | probe | fraction_1.0 | rocketpfn | -0.0912 | 0.0984 | 0.0016 | 20 |
| moment-base | probe | per_class_5 | mr_hydra | -0.0806 | 0.0990 | 0.0516 | 20 |
| moment-base | probe | per_class_5 | rocketpfn | -0.0827 | 0.0840 | 0.0500 | 20 |
| moment-base | scratch | fraction_1.0 | mr_hydra | -0.1051 | 0.0885 | 0.0197 | 20 |
| moment-base | scratch | fraction_1.0 | rocketpfn | -0.1252 | 0.1194 | 0.0192 | 20 |
| moment-base | scratch | per_class_5 | mr_hydra | -0.1445 | 0.1170 | 0.0574 | 20 |
| moment-base | scratch | per_class_5 | rocketpfn | -0.1466 | 0.1160 | 0.0582 | 20 |
| none | mr_hydra | fraction_1.0 | rocketpfn | -0.0201 | 0.0527 | 0.0035 | 20 |
| none | mr_hydra | per_class_5 | rocketpfn | -0.0021 | 0.0504 | 0.0499 | 20 |
| none | rocketpfn | fraction_1.0 | mr_hydra | 0.0201 | 0.0527 | 0.0035 | 20 |
| none | rocketpfn | per_class_5 | mr_hydra | 0.0021 | 0.0504 | 0.0499 | 20 |

## Cost per model × arm

| model | arm | GPU-hours | CPU core-hours | max peak GPU memory (MiB) | total hours |
|---|---|---:|---:|---:|---:|
| chronos-bolt-base | ft_tabpfn | 0.6129 | 0.0000 | missing: unmeasured | 0.6129 |
| chronos-bolt-base | full | 2.1629 | 0.0000 | 4536.9756 | 2.1629 |
| chronos-bolt-base | head | 0.9739 | 0.0000 | 1674.4907 | 0.9739 |
| chronos-bolt-base | lora | 2.1706 | 0.0000 | 2646.5786 | 2.1706 |
| chronos-bolt-base | probe | 0.7800 | 0.0000 | 1968.2109 | 0.7800 |
| chronos-bolt-base | scratch | 2.5711 | 0.0000 | 4536.9756 | 2.5711 |
| mantisv2 | ft_tabpfn | 0.4584 | 0.0000 | missing: unmeasured | 0.4584 |
| mantisv2 | full | 1.0260 | 0.0000 | 1881.2554 | 1.0260 |
| mantisv2 | head | 0.6418 | 0.0000 | 558.4653 | 0.6418 |
| mantisv2 | lora | 1.0563 | 0.0000 | 559.2954 | 1.0563 |
| mantisv2 | probe | 0.2998 | 0.0000 | 550.1948 | 0.2998 |
| mantisv2 | scratch | 0.9547 | 0.0000 | 648.1245 | 0.9547 |
| moment-base | ft_tabpfn | 0.5275 | 0.0000 | missing: unmeasured | 0.5275 |
| moment-base | full | 2.9636 | 0.0000 | 3516.2910 | 2.9636 |
| moment-base | head | 1.5566 | 0.0000 | 1031.9917 | 1.5566 |
| moment-base | lora | 3.1022 | 0.0000 | 1433.4624 | 3.1022 |
| moment-base | probe | 0.9916 | 0.0000 | 1150.5640 | 0.9916 |
| moment-base | scratch | 2.8309 | 0.0000 | 2643.8823 | 2.8309 |
| none | mr_hydra | 0.0000 | 57.3131 | missing: unmeasured | 57.3131 |
| none | rocketpfn | 7.8607 | 0.0000 | 3198.1367 | 7.8607 |

## Initial-loss sanity (descriptive; no threshold verdict)

Fraction of ok fine-tuning cells whose `extra.initial_loss` is within a factor 1.5 of `ln(n_classes)`. Missing or invalid values are not counted as within.

| model | mode | within fraction | ok fine-tuning cells | failing cells by key |
|---|---|---:|---:|---|
| chronos-bolt-base | full | 117/120 (97.5%) | 120 | chronos-bolt-base/ElectricDevices/fraction_1.0/full/0, chronos-bolt-base/ElectricDevices/fraction_1.0/full/1, chronos-bolt-base/ElectricDevices/fraction_1.0/full/2 |
| chronos-bolt-base | head | 120/120 (100.0%) | 120 | none |
| chronos-bolt-base | lora | 118/120 (98.3%) | 120 | chronos-bolt-base/ElectricDevices/fraction_1.0/lora/0, chronos-bolt-base/ElectricDevices/fraction_1.0/lora/2 |
| chronos-bolt-base | scratch | 120/120 (100.0%) | 120 | none |
| mantisv2 | full | 118/120 (98.3%) | 120 | mantisv2/ElectricDevices/fraction_1.0/full/1, mantisv2/ElectricDevices/fraction_1.0/full/2 |
| mantisv2 | head | 120/120 (100.0%) | 120 | none |
| mantisv2 | lora | 119/120 (99.2%) | 120 | mantisv2/DistalPhalanxOutlineAgeGroup/fraction_1.0/lora/0 |
| mantisv2 | scratch | 120/120 (100.0%) | 120 | none |
| moment-base | full | 117/120 (97.5%) | 120 | moment-base/ElectricDevices/fraction_1.0/full/0, moment-base/ElectricDevices/fraction_1.0/full/1, moment-base/ElectricDevices/fraction_1.0/full/2 |
| moment-base | head | 120/120 (100.0%) | 120 | none |
| moment-base | lora | 117/120 (97.5%) | 120 | moment-base/ElectricDevices/fraction_1.0/lora/0, moment-base/ElectricDevices/fraction_1.0/lora/1, moment-base/ElectricDevices/fraction_1.0/lora/2 |
| moment-base | scratch | 120/120 (100.0%) | 120 | none |
