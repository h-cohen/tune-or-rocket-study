# Task 15 report: portability to Geoffrey

Status: DONE. Fast suite: 134 passed, 81 deselected (baseline 121 passed + 1 red; +12 new tests).
Command: `TOR_CACHE=/mnt5/home/hadar/tor-cache /mnt5/home/hadar/envs/tor/bin/python -m pytest -q -p no:cacheprovider -m "not slow and not network"`.

## Commits
1. A+B `gpu: tolerate a broken GPU ...`
2. C `Configurable GPU/core cap via TOR_MAX_GPUS and TOR_MAX_CORES`
3. D+E `Hardware-scoped resume (--gpu-model) ...`
4. F+G scripts, docs, this report.

## A. Broken-GPU tolerance (`tor/gpu.py`)
`_smi` runs the query; on CalledProcessError it runs `nvidia-smi -L` (exit code ignored), parses `^GPU (\d+): `
and retries with `-i <comma list>`; if no GPU is listed it re-raises the original error. `query_gpus` therefore
returns only healthy GPUs. The two pre-existing tests now pass unchanged (`test_query_gpus_skips_broken_gpu`
was red at the base commit; I did not save its failing output, it failed because `_smi` had no retry).

## B. Device binding
`GpuState.uuid` (default ""), filled by `query_gpus`. `GpuLease(index, fh, uuid="")` sets
`CUDA_VISIBLE_DEVICES=<uuid>` (integer index only if uuid is empty) and `TOR_GPU_INDEX=<index>`; release
restores both to previous values or removes them. TOR_GPU_INDEX is read first in `memtime._probe`,
`smoke._smoke`, and `cost._torch_device` (returns 0 when it is set, as the visible set is one device).
Changed assertions in `tests/test_gpu.py`:
- `test_acquire_picks_idle_unlocked_gpu`: `CUDA_VISIBLE_DEVICES == "4"` became `"GPU-u4"` plus
  `TOR_GPU_INDEX == "4"`; after release both are absent. Reason: new contract (UUID + physical index). The `_fake`
  helper now gives GpuState a uuid `GPU-u<i>`.
- `test_restores_previous_cuda_visible_devices`: inside the lease `"0"` became `"GPU-u0"` and TOR_GPU_INDEX `"0"`;
  after release both previous values ("7") are restored (TOR_GPU_INDEX preset to 7 to test its restore).
New tests: index fallback without uuid, uuid filled from smi, `_torch_device`, cap from settings.

## C. Configurable cap
`Settings.max_gpus/max_cores` from `TOR_MAX_GPUS` (2) / `TOR_MAX_CORES` (16); invalid or <=0 raises ValueError.
Changed: `acquire_gpu(max_ours=None)` uses settings; memtime/smoke `main` (`limit_threads(max_cores)`, jobs clamped
to [1, max_gpus], child threads `max(1, max_cores // jobs)`, help text) and both `run_plan` jobs clamps;
`baselines --threads` default max_cores, `ap.error` above it.
Deliberately left: `threads: int = 16` defaults in `baselines.py` function signatures, `tabpfn_arms.py`,
`memtime._child_main/isolated_runner` and `cost.limit_threads(n=16)` (explicit-argument defaults, always
passed by the CLIs); `16` literals in `runlog.py` (hash length), models (heads, patch sizes, LoRA alpha); smoke
`--jobs` default stays 1. Tests: config parsing, memtime CLI cap, baselines refusal, acquire cap=3.

## D. Hardware-scoped resume
`--gpu-model NAME` on memtime and smoke CLIs and both `run_plan(gpu_model=...)`: only done records with
`cost.gpu_model == NAME` count for skip and `--rerun-shared`; static not_run records unaffected. Tests: an ok
"A6000" record runs under the 2080 Ti filter, second invocation skips, rerun_shared respects the scope, static
records unaffected (memtime and smoke).

## E. Report filter
`report.filter_gpu_model` + `render_report(gpu_model=)` + CLI `--gpu-model` (also applied to the grid CSV).
Section 1 states the filter and counts of excluded probe/smoke records, counted from the log. Decision: static
not_run records (mode unsupported / no grad ckpt support) are kept; other probe/smoke records lacking
`cost.gpu_model` (timeouts, which carry no cost) are excluded and the statement says so. Test covers counts,
kept set, no-filter identity, and absence of the line when unfiltered.

## F. `scripts/run_phase0.sh`
JOBS/THREADS/GPU_MODEL from env; `--jobs $JOBS` and optional `--gpu-model` on every memtime/smoke step;
`--threads $THREADS` on baselines; Geoffrey usage in the header. New first step: FITS-only loop over all
non-Reverso adapters, then Reverso/reverso-small FITS (5400 s), smoke, baselines, hosted, `--rerun-shared`
step (scoped by GPU_MODEL), grid loop. Not run; `bash -n` passes.

## G. Docs
`constraints.md` cap line and CLAUDE.md "Compute rules" updated (also the `--jobs 2 (8 threads)` sentence made
cap-relative).

## Concerns
- No real nvidia-smi/GPU was exercised (fakes only), per instructions.
- Timeout records are excluded from a filtered report (no gpu_model); a timeout on Geoffrey will appear only in
  the excluded count. Consider recording gpu_model on timeout records if that matters.

## Fix round 1
1. Report filter vs. timeouts/errors/no-idle-GPU: the runner now tags these records with `extra["gpu_model"]`.
   The child writes the leased GPU's `torch.cuda.get_device_name(0)` into the started-marker file; the parent
   reads it for timeout and crashed-child records (`_marker_gpu_model`). A no-idle-GPU record gets
   `tor.gpu.node_gpu_model()` (nvidia-smi names via the broken-GPU-tolerant `_smi`; None if unknown or mixed).
   CPU-device runs record None. `report.record_gpu_model` = `cost.gpu_model` or `extra.gpu_model`;
   `filter_gpu_model` uses it, and records with no model are excluded and counted separately; the report line
   states "of which N have no recorded GPU model". Tests: Geoffrey timeout survives and renders as `timeout`,
   A6000 timeout and ok records are excluded, unattributed count; marker round trip; no-idle record tagged;
   CPU timeout has the key; `node_gpu_model`.
2. `STATIC_NOT_RUN` now lives in `tor/runlog.py` and is used by report, memtime and smoke.
3. `run_phase0.sh` exits 1 at the top if THREADS > TOR_MAX_CORES (default 16) or JOBS > TOR_MAX_GPUS (default 2);
   verified by running it with THREADS=9 TOR_MAX_CORES=8 (rc=1, message printed).
4. memtime `emit` adds a new DONE record to `done_recs` only when its gpu_model matches (test `test_gpu_model_emit_scoped`).
Fast suite: 140 passed, 81 deselected.
