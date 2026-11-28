# Pilot dry-run summary — `kind: "pilot"` records

Source: `runs/runlog.jsonl`, all records with `"kind": "pilot"` — 40 records, the dry run
(dataset ElectricDevices, seed 0, budgets `per_class_5` and `fraction_1.0`; git commit
`9ed1340e03d4bf73cc3a9b88816a574bd5d05dbb+dirty`). Written 2026-11-25 after run process
283741 exited. No accuracy values are reported in this file.

## Counts by status

| status | count |
|---|---|
| ok | 40 |

Total: 40 records. No other status occurs (no `oom`, no `error`).

## Per-record table (runlog order; wall_s = `cost.wall_s`)

| model | arm | budget | status | wall_s | peak_gpu_mem_mib | grad_ckpt | recipe epochs | initial_loss | n_classes | n_train |
|---|---|---|---|---|---|---|---|---|---|---|
| mantisv2 | probe | per_class_5 | ok | 6.341883514076471 | 550.19482421875 | false | missing | missing | 7 | 35 |
| mantisv2 | head | per_class_5 | ok | 9.312242913991213 | 558.34228515625 | false | 100 | 2.2111618518829346 | 7 | 35 |
| mantisv2 | scratch | per_class_5 | ok | 15.286880187690258 | 581.943359375 | false | 100 | 2.1488051414489746 | 7 | 35 |
| mantisv2 | lora | per_class_5 | ok | 20.8387447334826 | 559.04541015625 | false | 100 | 2.0601701736450195 | 7 | 35 |
| mantisv2 | full | per_class_5 | ok | 31.59507867693901 | 808.3896484375 | false | 100 | 2.198498487472534 | 7 | 35 |
| mantisv2 | ft_tabpfn | per_class_5 | ok | 14.9909239821136 | missing | false | missing | missing | missing | missing |
| moment-base | head | per_class_5 | ok | 43.21852922067046 | 1031.99169921875 | false | 100 | 1.9886440890175956 | 7 | 35 |
| moment-base | probe | per_class_5 | ok | 40.84062336757779 | 1149.93896484375 | false | missing | missing | 7 | 35 |
| moment-base | scratch | per_class_5 | ok | 67.93262543156743 | 2623.85595703125 | false | 100 | 2.052406542641776 | 7 | 35 |
| chronos-bolt-base | head | per_class_5 | ok | 46.75610788911581 | 412.82080078125 | false | 100 | 1.9607119628361294 | 7 | 35 |
| moment-base | full | per_class_5 | ok | 94.46216278523207 | 2623.85595703125 | false | 100 | 1.9731919765472412 | 7 | 35 |
| moment-base | ft_tabpfn | per_class_5 | ok | 20.710959769785404 | missing | false | missing | missing | missing | missing |
| chronos-bolt-base | probe | per_class_5 | ok | 16.20627587288618 | 857.89453125 | false | missing | missing | 7 | 35 |
| moment-base | lora | per_class_5 | ok | 119.75994490459561 | 1425.43603515625 | false | 100 | 1.93339193548475 | 7 | 35 |
| chronos-bolt-base | lora | per_class_5 | ok | 79.98649402335286 | 619.6015625 | false | 100 | 1.9172246422086443 | 7 | 35 |
| chronos-bolt-base | full | per_class_5 | ok | 75.41376427933574 | 1703.796875 | false | 100 | 1.9594890253884452 | 7 | 35 |
| chronos-bolt-base | ft_tabpfn | per_class_5 | ok | 29.91871400922537 | missing | false | missing | missing | missing | missing |
| none | mr_hydra | per_class_5 | ok | 34.785478457808495 | missing | false | missing | missing | 7 | 35 |
| chronos-bolt-base | scratch | per_class_5 | ok | 67.53936414793134 | 1703.796875 | false | 100 | 1.9476593460355487 | 7 | 35 |
| mantisv2 | head | fraction_1.0 | ok | 44.89033196866512 | 558.34228515625 | false | 11 | 1.8170733859318127 | 7 | 6249 |
| mantisv2 | lora | fraction_1.0 | ok | 73.50358902290463 | 559.29541015625 | false | 11 | 1.6203360384531948 | 7 | 6249 |
| mantisv2 | probe | fraction_1.0 | ok | 97.09346994012594 | 550.19482421875 | false | missing | missing | 7 | 6249 |
| mantisv2 | scratch | fraction_1.0 | ok | 124.72975270450115 | 648.12451171875 | false | 11 | 1.5106603649830432 | 7 | 6249 |
| mantisv2 | full | fraction_1.0 | ok | 186.26548824086785 | 1881.25537109375 | false | 11 | 1.4132575175632074 | 7 | 6249 |
| mantisv2 | ft_tabpfn | fraction_1.0 | ok | 99.05915301293135 | missing | false | missing | missing | missing | missing |
| moment-base | head | fraction_1.0 | ok | 272.1994934566319 | 1031.99169921875 | false | 10 | 1.5057637251211293 | 7 | 6249 |
| none | rocketpfn | per_class_5 | ok | 372.9821063876152 | 1273.76513671875 | false | missing | missing | 7 | 35 |
| chronos-bolt-base | head | fraction_1.0 | ok | 84.80348324775696 | 413.5322265625 | false | 10 | 1.5961112107328652 | 7 | 6249 |
| moment-base | probe | fraction_1.0 | ok | 410.94934994727373 | 1149.93896484375 | false | missing | missing | 7 | 6249 |
| chronos-bolt-base | lora | fraction_1.0 | ok | 336.2132393270731 | 622.87060546875 | false | 10 | 1.2951079839648276 | 7 | 6249 |
| moment-base | lora | fraction_1.0 | ok | 900.2134609408677 | 1433.46240234375 | false | 10 | 1.1772032663724503 | 7 | 6249 |
| chronos-bolt-base | full | fraction_1.0 | ok | 539.7271313108504 | 3509.873046875 | false | 10 | 1.0944057620416776 | 7 | 6249 |
| chronos-bolt-base | ft_tabpfn | fraction_1.0 | ok | 224.96379020437598 | missing | false | missing | missing | missing | missing |
| moment-base | scratch | fraction_1.0 | ok | 913.3520839512348 | 2643.88232421875 | false | 10 | 1.4218797483793697 | 7 | 6249 |
| chronos-bolt-base | probe | fraction_1.0 | ok | 484.55755082145333 | 857.89453125 | false | missing | missing | 7 | 6249 |
| chronos-bolt-base | scratch | fraction_1.0 | ok | 556.9129921346903 | 1707.75341796875 | false | 10 | 1.7986323542548364 | 7 | 6249 |
| moment-base | full | fraction_1.0 | ok | 1135.4141700305045 | 3516.291015625 | false | 10 | 0.9962288857908473 | 7 | 6249 |
| moment-base | ft_tabpfn | fraction_1.0 | ok | 277.7615045122802 | missing | false | missing | missing | missing | missing |
| none | mr_hydra | fraction_1.0 | ok | 626.3759716227651 | missing | false | missing | missing | 7 | 6249 |
| none | rocketpfn | fraction_1.0 | ok | 1898.5787103176117 | 3198.13671875 | false | missing | missing | 7 | 6249 |

Missing-value rendering: `missing` = field absent or null in the record. In particular:
`peak_gpu_mem_mib` is null for the CPU-only `mr_hydra` arm and absent from the minimal
`ft_tabpfn` cost blocks (bare `wall_s`); `recipe`/`initial_loss` exist only for the training
arms (`head`, `lora`, `scratch`, `full`); `ft_tabpfn` records carry no `n_classes`/`n_train`
of their own (their parent `full` records do).

## Totals

- GPU arms: 9835.282171189785 s = **2.7320228253304957 h**
  - device "cuda" cells (`probe`, `head`, `lora`, `scratch`, `full`, `rocketpfn`; 32 records):
    9167.877125699073 s = 2.546632534916409 h
  - `ft_tabpfn` (6 records; cost block records no device): 667.4050454907119 s =
    0.18539029041408664 h
- CPU arms (`mr_hydra`, device "cpu"; 2 records): 661.1614500805736 s =
  **0.18365595835571488 h**
- Longest single cell: **1898.5787103176117 s** (0.5273829750882255 h); key:
  `pilot-ElectricDevices-fraction_1.0-rocketpfn-0-1795557823641` (ElectricDevices, budget
  `fraction_1.0`, arm `rocketpfn`, model `none`, seed 0)

Notes on the totals:

- Bucketing follows `extra.device` ("cuda" → GPU, "cpu" → CPU; only `mr_hydra` is "cpu"). The
  `ft_tabpfn` records record no device; per `experiments/specs/phase1-pilot.md` (§Algorithm),
  `ft_tabpfn` runs inside the `full` cell — a GPU arm — so its `wall_s` is bucketed under GPU
  here. The sub-totals above allow re-bucketing.
- Double-count caveat: per `experiments/reviews/phase1-pilot_r6.md`, the `full` record's
  `wall_s` already includes the TabPFN portion, and the derived `ft_tabpfn` record re-reports
  the same span (checked: the nested `extra.ft_tabpfn.wall_s` equals the linked record's
  `wall_s`, e.g. 99.05915301293135 for
  `pilot-ElectricDevices-fraction_1.0-full-0-1795556836103`). The GPU total above is the plain
  sum over GPU-arm records as instructed, so the TabPFN portion (667.4050454907119 s) is
  counted twice; the device-"cuda"-only sum (9167.877125699073 s = 2.546632534916409 h)
  excludes the linked duplicates.

## Non-ok records

None. All 40 records have status "ok"; no record contains an `extra.error`.

## Last 20 lines of `experiments/logs/pilot-dry.log` — warnings/errors only

The log has 29 lines; the last 20 are lines 10–29. Condensed to warnings/errors:

- 6 identical `UserWarning` occurrences (each followed by a `warnings.warn(...)` continuation
  line) from
  `/mnt5/home/hadar/envs/tor/lib/python3.11/site-packages/momentfm/models/moment.py:174`:

  > moment.py:174: UserWarning: Only reconstruction head is pre-trained. Classification and
  > forecasting heads must be fine-tuned.

- No ERROR lines and no other warnings in those 20 lines (the rest are "Loading weights"
  progress-bar lines and the final status line `{'ok': 40}`).
