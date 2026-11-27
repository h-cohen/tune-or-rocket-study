# signal2 diagnosis 2 — the "156 non-ok latest cells" after the E1c chain

Date: 2026-11-27. Read-only diagnosis. Sources: `runs/runlog.jsonl` (kind signal2, 2754
records), `experiments/results.jsonl`, the four E1c logs (`experiments/logs/e1c.log`,
`e1c-accum.log`, `e1c-pass2.log`, `e1c-chain.log` — the chain log is empty), the E1b
logs, `tor/signal/signal2.py`, `tor/gpu.py`, `tor/cost.py`, lock files in
`/mnt5/home/hadar/tor-cache/locks/`, and live `nvidia-smi`. No code modified, no jobs
launched, no processes touched, no secrets read.

## Headline correction

The "156 signal2 cells with a non-ok latest record (152 oom, 4 error)" count is a
**keying artifact**: it counts every raw record (run_id, which is unique per attempt
because it carries a timestamp suffix) as its own "cell". Under the project's own cell
key — `_config_key` in `tor/signal/signal2.py` (full config minus `grad_ckpt`), the same
key `oom_retry_cells`/`oom_accum_retry_cells` and the report dedup use — **only 2 cells
remain non-ok**: E2/unishape `tuned` on HandOutlines at both budgets
(`signal2-HandOutlines-fraction_1.0-tuned-lr0.0003-e228-0` and
`signal2-HandOutlines-per_class_5-tuned-lr0.0003-e228-0`, both oom at 2026-11-27
12:32/12:33 UTC). Every other oom record was superseded by a later ok record for the
same cell, and all 4 error records were superseded by ok records.

## 1. The 152 oom records (raw census)

Status counts over all 2754 signal2 records: ok 2598, oom 152, error 4 — the 152+4 in
the claim are exactly the raw record counts.

By experiment x model (raw oom records):

| experiment | model | oom records | which attempts |
|---|---|---:|---|
| E2 | unishape | 71 | 48 original first-pass events 11-25/26 (matches diag1's census incl. 6 grad-ckpt retries) + 21 re-attempts on 11-27 by the chain accum stage (7 cells x k=2,4,8) + 2 tuned pass2 attempts |
| E1c | unishape | 48 | 30 first-pass ooms (e1c.log summary `{'ok': 450, 'oom': 30}`) + 18 accum-stage attempts (6 cells x k=2,4,8) |
| E1b | unishape | 13 | E1b chain night 11-26 21:40 -> 11-27 03:16 UTC |
| E1b | moment-large | 20 | same window, all with co-tenant pids (see §2) |

By dataset: HandOutlines 75, SemgHandSubjectCh2 18, SemgHandGenderCh2 15,
UWaveGestureLibraryAll 15, MixedShapesRegularTrain 15, WormsTwoClass 5, TwoLeadECG 2,
and 1 each for Lightning2, ToeSegmentation2, GunPointAgeSpan, UWaveGestureLibraryX,
UWaveGestureLibraryZ, MiddlePhalanxOutlineAgeGroup, GunPoint.

**Are they E1c cells?** Only 48/152 are E1c cells; 104/152 are older E1b/E2 cells —
either their original first-pass ooms (11-26 and earlier) or re-attempts made on 11-27
by the E1c chain's OOM-recovery stages, whose selectors (`oom_retry_cells`,
`oom_accum_retry_cells`) are deliberately NOT experiment-filtered: they pull every
latest-oom signal2 cell regardless of experiment. After those stages, 13 cells were
rescued at k=16 (E1c 6, E2 7), 30 E1c cells at k=2/k=16 overall, 6 E1b cells at k=2 —
which is why the config-keyed view leaves only the 2 tuned cells.

**Which GPU each ran on: not recoverable from the artifacts.** No signal2 record stores
a GPU index: the runlog `cost` dict has `gpu_model` only, `results.jsonl`'s `gpu` field is
the model name ("NVIDIA GeForce RTX 2080 Ti" — all 8 cards identical), and the CUDA
allocator warnings say "device 0", which is the per-process ordinal under
`CUDA_VISIBLE_DEVICES` pinning, not a physical index. Lock files in
`/mnt5/home/hadar/tor-cache/locks/` show our jobs have leased GPUs {0,1,2,4,5,6,7} over
the project's life (no gpu3.lock; GPUs 3 and 5 are NVML-broken) but flock leases leave
no per-run history. What IS recorded per record is co-tenancy evidence (`tor/cost.py`
`measure`): 120/152 oom records show no foreign pid at start or end; 32 show foreign
pids on the same physical GPU (all in the E1b-chain window; see §2).

## 2. Why OOM

**Not two of our own jobs on one GPU.** The lease path is sound: `_attempt` serialises
count+acquire under a `pick.mutex` flock, takes an exclusive flock per physical index
(`gpu<i>.lock`), and only leases GPUs passing `is_idle` (<1024 MiB used, 0% util), with
`jobs` clamped to `TOR_MAX_GPUS` (default 2 on this host). The runlog timeline also
excludes self-collision: the E1b chain (records 11-26 21:40 -> 11-27 03:16 UTC) and the
E1c chain (06:24 -> 12:33 UTC) ran sequentially, never concurrently; within a chain,
concurrent cells hold distinct leases. Decisive counter-evidence: the co-tenant pid
clusters seen on one GPU (e.g. 454068/454070/454075 at 00:50-00:56 UTC; 525872/525874/
525875 at 01:36-01:58 UTC) are 3-4 concurrent processes — more than our cap of 2
concurrent cells, so they cannot be our siblings.

**Two distinct causes instead:**

(a) **Self-OOM, 120/152 records.** Peak memory held by the failing process itself:
median 9478 MiB, max 10254 MiB of the 10.57 GiB card. The runlog error texts say it
directly ("Including non-PyTorch memory, this process has 10.17-10.4 GiB memory in
use"). The "~355 MB free of 11 GB" line the PI saw is
`e1c-pass2.log` 14:33:09 IST: "allocating 3766484992 bytes (free: 355532800)" — the
E2 HandOutlines per_class_5 tuned cell, whose own record says "this process has
10.24 GiB memory in use". These cells (unishape full-data on HandOutlines/Semg/UWave/
MixedShapes, moment-large grid) simply do not fit an 11 GB 2080 Ti at default batching.
No other tenant was involved in these.

(b) **Co-tenant OOM, 32/152 records**, all during the E1b chain night (11-26 23:55 ->
11-27 03:14 UTC): 20 E1b/moment-large, 9 E1b/unishape, 3 E2/unishape (re-attempts).
Their own peak was small (median 2535 MiB) while foreign pids held the rest of the
card. The co-tenants are processes OUTSIDE the measuring child's process tree
(`tor/cost.py::_other_pids` excludes own descendants and the chain parent holds no
CUDA): other jobs on this shared node. Live confirmation while writing this report:
five processes of the account's OTHER project
(`.../minirocket-incremental-learning/gpu/.venv/bin/python -m src.x26_run ...`) had
just claimed GPUs 0,1,2,4,6 — exactly the kind of tenant that lands on a leased GPU
after our `is_idle` gate passes and eats the headroom a moment-large cell needs.

**Did the --oom-retry-accum stage run, and at which k did it fail?** Yes, on these very
cells: `e1c-accum.log` ends `{'ok': 30, 'oom': 18}`. The runlog shows the ladder
attempted k=2, 4, 8 and FAILING at each, then SUCCEEDING at k=16 for all 13 cells that
reached it (E1c 6 cells, E2 7 cells; allocation sizes halve per k: 3766484992 -> 1883242496
-> 941621248 bytes). 24 further E1c cells succeeded already at k=2, and 6 E1b cells at
k=2 (e1b-accum stage). No k=32/64 attempts exist because no cell needed them.

**Did pass 2 run?** Yes: `e1c-pass2.log` ends `{'oom': 2}` (14:32-14:33 IST = 12:32-12:33
UTC). It re-ran the two E2 HandOutlines tuned cells PLAIN (no grad_ckpt, no oom_accum —
k is None in their records) and both self-OOM'd (7.52 GiB self-usage, 3.05 GiB free,
3.51 GiB alloc; and 10.24 GiB self-usage, 339 MiB free). These two are the only cells
still oom-latest; no grad-ckpt or accum recovery has been attempted on them since.
The remaining 150 oom records in the raw count are superseded history (first attempts
and failed ladder rungs later rescued at k<=16).

## 3. The 4 UniShape probe errors: STALE, not a regression

All 4 error records are the pre-fix records from 2026-11-25 18:16-18:44 UTC, written at
git commit `68f34cf` — before the device fix c93d8c4 (committed 2026-11-25 19:35 UTC),
whose message is exactly this failure ("UniShape probe device mismatch ... mat2 is on
cpu"). Each has a superseding ok record for the identical config at commit `0cfcfa6f`
on 2026-11-26 (02:01-03:50 UTC):

| stale error record (11-25) | superseded by ok (11-26) |
|---|---|
| signal2-ElectricDevices-fraction_1.0-probe-0-1795630572646 | ...probe-0-1795658516454, acc 0.8495 |
| signal2-ElectricDevices-per_class_5-probe-0-1795630618969 | ...probe-0-1795658553480, acc 0.4759 |
| signal2-ElectricDevices-fraction_1.0-probe_random-0-1795632290137 | ...probe_random-0-1795665011008, acc 0.7116 |
| signal2-ElectricDevices-per_class_5-probe_random-0-1795632297920 | ...probe_random-0-1795665028976, acc 0.4942 |

There are zero error records after the fix; c93d8c4 did NOT regress. They surface as
"latest" only because the counting keyed by run_id (unique per attempt) instead of the
config key; under `_config_key` latest they vanish.

## 4. Current GPU state (2026-11-27 ~13:00-15:00 IST, two snapshots minutes apart — the node is volatile)

The global `nvidia-smi` query fails (exit 255, NVML "Unable to determine the device
handle" for GPU0000:61:00.0 and GPU0000:B2:00.0); per-index or healthy-subset queries
work.

| GPU | snapshot A | snapshot B (minutes later) | tenant (from compute-apps) |
|---|---|---|---|
| 0 | 1 MiB, 0% | 1536 MiB, 5% | pid 1517964 (other project) |
| 1 | 1 MiB, 0% | 4712 MiB, 7% | pid 1510242 x26_run |
| 2 | 1 MiB, 0% | 5272 MiB, 100% | pid 1510243 x26_run |
| 3 | NVML broken | NVML broken | unusable |
| 4 | 1 MiB, 0% | 1536 MiB, 1% | pid 1518121 |
| 5 | NVML broken | NVML broken | unusable |
| 6 | 1 MiB, 0% | 2036 MiB, 5% | pid 1510245 x26_run |
| 7 | 1 MiB, 0% | 362 MiB, 0% | pid 1516405 (358 MiB) |

At the last check only **GPU 7** passes the project's idle gate (<1024 MiB and 0% util),
and even it carries a 358 MiB tenant. GPUs 3 and 5 are not usable at all (NVML errors;
the lease code's healthy-index fallback also never lists them). GPUs 0/1/2/4/6 were
idle at the start of this diagnosis and were claimed within minutes by jobs of the
account's other project — the same co-tenancy pattern that produced the 32 shared-oom
records.

## Recommended next actions (for the PI, no action taken)

1. Re-key the "latest record per cell" summary to `_config_key` (config minus
   grad_ckpt) so superseded oom/error attempts stop appearing as missing cells; the
   true outstanding set is 2 cells, not 156.
2. For the 2 remaining cells (E2 HandOutlines tuned, both budgets): run the existing
   `--oom-retry-accum` (their k is untried) and/or a grad-ckpt retry; k=16 rescued all
   13 comparable grid cells, so these are expected to fit too.
3. GPU state must be re-checked immediately before any launch (the other project grabs
   cards within minutes), and the E1b-night lesson stands: moment-large cells fit an
   11 GB card only when it is genuinely exclusive.
