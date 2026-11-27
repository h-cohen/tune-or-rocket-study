# signal2 fix round 4 — diagnosing the surviving unishape/HandOutlines OOMs

Date: 2026-11-27. Fixer: opencode-go/glm-5.3 (branch `phase1-pilot`). No secrets read or
printed; probing scripts live under `/tmp` (not committed); no full cell was run (PI gates
the relaunch). GPU: RTX 2080 Ti, 10.57 GiB usable, CUDA_VISIBLE_DEVICES=0 (idle per
`torch.cuda.mem_get_info`: 10667 MiB free of 10825; `nvidia-smi` NVML is broken on this
host for two of six cards, so idleness was checked via torch).

## 1. Where the OOM happens (measured, exact production step)

Setup: unishape, HandOutlines, `fraction_1.0`, seed 0 (`n_train=700`, logical batch 512,
series length 2709, 677 shape tokens + 1 class token = 678 transformer positions), mode
`full`, `grad_ckpt=True`, autocast bf16 — i.e. the exact `_train_and_score` recovery
configuration that produced the OOM records (run_id
`signal2-HandOutlines-fraction_1.0-full-0-1795749334232`, k=8, peak 9478 MiB, "Tried to
allocate 898.00 MiB", 8.23 GiB already allocated by PyTorch + 1.53 GiB reserved-unallocated).

Stage-by-stage peak/retained memory of one `_split_backward` step, per k (512//k rows per
micro-batch; MiB, `torch.cuda.memory_allocated` deltas, peak = `max_memory_allocated`):

| stage (accum_stages order) | k=8 | k=16 | k=32 | k=64 |
|---|---|---|---|---|
| embed (chunked, `unit` token generator) | retained 2950 | 2940 | 3045 | 2941 |
| seed (FULL-BATCH pre-transformer, InceptionModule tokens + dropout) | retained +2130 → 5079 | +2130 → 5070 | +2130 → 5174 | +2130 → 5070 |
| transformer (chunked, 6-layer encoder, ckpt-wrapped blocks) | **OOM** | +1914 → 6984 | +1922 → 7096 | +1922 → 6985 |
| head (full-batch, the only BatchNorm1d) | +1.1 | +1.1 | +1.1 | +1.1 |
| loss+backward (single full-batch backward) | — | peak +1913 | +1036 | +604 |
| **whole-step peak (allocated)** | **8544 (aborted)** | **8921** | **8195** | **7651** |
| optimiser state (AdamW moments+grads) | — | +30 | +10 | +10 |

**Where:** at k=8 the OOM is inside the CHUNKED transformer stage — the per-micro-batch
attention `dots`+softmax over 678 positions for a 64-row chunk (softmax output alone is
898 MiB fp32; traceback pinned to `F.softmax` in the attention block). It matches the
runlog OOM byte-for-byte (898.00 MiB). The per-micro-batch attention transient scales at
~14 MiB/row and is the only part of the step that shrinks with k: the embed chunks'
conv/LayerNorm activations (~2.95 GiB) and the full-batch pre-transformer stage (~2.13 GiB)
are retained for the single backward regardless of k, so ~5.1 GiB is already resident
before the transformer's transient lands. The e1b-accum.log ladder failures are the same
site at bigger micro-batches: 3.77 GiB (k=2, micro 256) and 1.88 GiB (k=4, micro 128).

**Not the bottleneck (measured):** the full-batch head/BN stage (+1.1 MiB), the optimiser
state (+30 MiB), and the eval/embedding passes (no-grad, batch 256//k: 626/315/160 MiB for
k=16/32/64; probe/probe_random arms already completed with peaks 9.3-9.4 GiB at batch 256).
The fused single-shot batch (k=1) needs a 3.6 GiB allocation and cannot run at all.
Fragments: at the k=8 OOM, 1.53-1.62 GiB was reserved-but-unallocated (allocator
fragmentation near capacity), which is why k=16 (peak 8921 MiB + fragments) is borderline
and k=32/64 are comfortable.

**Conclusion:** the binding constraint is a per-row (chunked) stage's transient, NOT a
batch-coupled full-batch stage — the full-batch pre-transformer (2.13 GiB) and head fit
easily, so no recipe change and no additional checkpointing of full-batch stages is needed.
The k ladder simply stopped one rung too low.

## 2. Fix

`ACCUM_KS = (2, 4, 8)` → `(2, 4, 8, 16, 32, 64)` in `tor/signal/signal2.py` (plus the
`--oom-retry-accum` help text and the `run_oom_accum` docstring). Nothing else changes:
the recovery already keeps the exact original recipe (same logical batch 512, same
schedule, full-batch BN statistics, one optimiser step; stage-split exactness was verified
in fix round 3), and `oom_accum_retry_cells` only offers `k > 8`, so the 7 unresolved cells
(6 E2 grid + 1 `full`, all unishape/HandOutlines/fraction_1.0, seed 0) will rerun with
ks=[16, 32, 64] on their original configs, escalating on OOM.

## 3. Verification

- TDD: tests updated first and confirmed red, then green after the change:
  `test_oom_accum_batches_shrink_training_and_eval_batches` (ladder + `_accum_batches`
  for k=16/32/64: (16,32,16), (32,16,8), (64,8,4)),
  `test_oom_accum_retry_cells_only_latest_oom` (a k=8 cell now yields ks=[16,32,64]; a
  new k=64 cell is exhausted and excluded).
- Fast suite: `TOR_CACHE=/mnt5/home/hadar/tor-cache ... -m pytest -m "not slow and not
  network" -q` — **281 passed / 281** (85 deselected).
- Driver plan check on the real `runs/runlog.jsonl` (read-only):
  `oom_accum_retry_cells` returns exactly the 7 unresolved cells, each with
  `ks=[16, 32, 64]` and the original (grad_ckpt=False) config, so the recovery record
  supersedes the OOM record in the report dedup.
- Production-path smoke on the idle GPU (2 epochs only, NOT the full cell; the cell runs
  100): `train_epochs(..., accum_steps=16, micro_batch=32)` with the exact full-arm recipe
  — losses finite and decreasing (0.7102, 0.6958), whole-step peak 8948.5 MiB including
  optimizer state and the eval pass at batch 16 (300 heldout rows predicted). k=32/64 peak
  lower (8195/7651 MiB) if the ladder must escalate.

## 4. Notes for the PI (launch, not code)

- The relaunch (`--oom-retry-accum`) will try k=16 first; its 8948 MiB peak plus ~1.5 GiB
  worst-case fragmentation is borderline on a 10.57 GiB card if anything else holds VRAM.
  The ladder self-heals (an OOM record is appended, then k=32/64 runs), but a clean idle
  GPU matters — the earlier k=8 probe OOMed with a foreign 866 MiB process on the card.
- Optional, not required by the numbers: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
  at launch would shave the fragmentation component.
- Cost: k=16/32/64 forward+recompute work grows roughly linearly in k per chunked stage;
  expect the 7 cells to be minutes-to-a-few-hours each, not recipe-changing.

Provenance: every number above is from the probing scripts' measured output (this file)
or from `runs/runlog.jsonl` records; no number was estimated.
