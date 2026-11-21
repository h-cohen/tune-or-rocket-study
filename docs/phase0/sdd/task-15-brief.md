# Task 15 — portability to machine Geoffrey (session 2)

Read first: `docs/phase0/sdd/implementer-common.md` (rules) and `docs/phase0/sdd/constraints.md`.
Path overrides for this machine (they replace the paths in those files):
- Repo: /mnt5/home/hadar/tune-or-rocket (also reachable as /home/hadar/tune-or-rocket), branch `phase0-harness`.
- Python: `/mnt5/home/hadar/envs/tor/bin/python` (uv venv, py 3.11). Tests:
  `TOR_CACHE=/mnt5/home/hadar/tor-cache /mnt5/home/hadar/envs/tor/bin/python -m pytest -q -p no:cacheprovider -m "not slow and not network"`
  (fast suite takes ~3.5 min; baseline before this task: 121 passed + 1 red test described below).
- Constraints file: `docs/phase0/sdd/constraints.md` (the `.superpowers/` copy does not exist here).
- There is NO commit-msg hook on this machine: write plain commit messages, no trailers of any kind.
- Do not run real GPU workloads; use monkeypatch/fakes. Do not run the slow suite.

## Machine facts (verified by the controller)
- 8x RTX 2080 Ti; GPU 3 (PCI 0000:61:00.0) is broken. Every `nvidia-smi --query-*` and `nvidia-smi -L`
  exits 255 and prints `Unable to determine the device handle for GPU0000:61:00.0: Unknown Error`
  on stdout among the good lines. `nvidia-smi -i 0,1,2,4,5,6,7 --query-...` exits 0 with correct rows
  (both `--query-gpu` and `--query-compute-apps`). `nvidia-smi -L` stdout still lists the healthy GPUs as
  `GPU <idx>: <name> (UUID: GPU-<uuid>)`.
- torch/CUDA enumerates only the 7 healthy GPUs, so an integer CUDA_VISIBLE_DEVICES is SHIFTED after
  the broken GPU: `CUDA_VISIBLE_DEVICES=4` runs on physical GPU 5. CUDA accepts UUIDs in
  CUDA_VISIBLE_DEVICES (`GPU-21b34dcc-...`), which are unambiguous.
- User rulings: compute cap on Geoffrey is 6 GPUs and 36 CPU cores of ours at once (hpc-node9 was
  2 / 16). Re-run ALL probes on Geoffrey; the report must use only RTX 2080 Ti records (the A6000
  records stay in runs/runlog.jsonl, untouched).

## Requirements
A. `tor/gpu.py` broken-GPU tolerance. `_smi` (or `query_gpus`): when an nvidia-smi query fails
   (CalledProcessError), discover healthy indices from `nvidia-smi -L` stdout (ignore its exit code;
   parse `^GPU (\d+): `) and retry the query with `-i <comma list>`; if none are listed, re-raise the
   original error. Two tests already exist at the end of `tests/test_gpu.py`
   (`test_query_gpus_skips_broken_gpu` is RED, `test_query_gpus_raises_when_no_gpu_listed`); make them
   pass without weakening them. Keep `query_gpus` returning only healthy GPUs (never the broken one).
B. Correct device binding. `GpuState` gains `uuid: str` (default "" is acceptable for backward-compatible
   construction in tests). `GpuLease` sets `CUDA_VISIBLE_DEVICES` to the leased GPU's UUID (fall back to
   the integer index only if the uuid is empty) and sets `TOR_GPU_INDEX=<physical index>`; release
   restores both env vars to their previous values (or removes them). Every place that derives the
   physical index from CUDA_VISIBLE_DEVICES (`tor/probes/memtime.py` `_probe`, `tor/probes/smoke.py`
   `_smoke`, and check `tor/cost.py` `_torch_device`) must use TOR_GPU_INDEX first. Update existing
   tests in tests/test_gpu.py that assert `CUDA_VISIBLE_DEVICES == "4"` etc. to the new contract
   (UUID + TOR_GPU_INDEX) — say in the report exactly which assertions changed and why.
C. Configurable cap. `tor/config.py` Settings gains `max_gpus: int` and `max_cores: int`, from env
   `TOR_MAX_GPUS` (default 2) and `TOR_MAX_CORES` (default 16); invalid/non-positive values raise
   ValueError. Replace the hard-coded cap everywhere it appears: `acquire_gpu(max_ours=...)` default
   comes from settings; memtime and smoke `main`: `limit_threads(max_cores)`, jobs clamped to
   `[1, max_gpus]` (help text updated), child threads `max_cores // jobs`; baselines `--threads`
   default = max_cores and must refuse (argparse error) a value above max_cores; `cost.limit_threads`
   default stays harmless (it is called explicitly). Grep for other literals 2/16 tied to the cap
   (`grep -rn "16\b\|max 2" tor`) and list what you changed or deliberately left.
D. Hardware-scoped resume. `tor.probes.memtime` and `tor.probes.smoke` CLIs (and their `run_plan`)
   get `--gpu-model NAME` (default None = current behaviour). When set, an existing done record counts
   (for skip and for `--rerun-shared`) only if `rec.cost.get("gpu_model") == NAME`; static `not_run`
   records (e.g. "unsupported mode") are unaffected. This makes a full re-run on Geoffrey resumable
   without `--force`. Test: a log with an ok A6000 record for a cell → with `--gpu-model "NVIDIA
   GeForce RTX 2080 Ti"` the cell runs; a second invocation skips it.
E. Report filter. `tor/report.py` CLI gets `--gpu-model NAME`: probe and smoke records whose
   `cost.gpu_model` is not NAME are excluded before `pick`; the report states the filter and how many
   probe/smoke records it excluded (counts from the log, not estimates). Non-GPU records (baselines,
   availability, TabPFN) are unaffected. Test it.
F. `scripts/run_phase0.sh`: read `JOBS` (default 2) and `THREADS` (default 16) and `GPU_MODEL`
   (optional) from the environment; pass `--jobs $JOBS` and, if set, `--gpu-model "$GPU_MODEL"` to every
   memtime/smoke step, `--threads $THREADS` to baselines. Export TOR_MAX_GPUS/TOR_MAX_CORES are the
   caller's job; document usage for Geoffrey in the header comment:
   `TOR_MAX_GPUS=6 TOR_MAX_CORES=36 JOBS=6 THREADS=36 GPU_MODEL="NVIDIA GeForce RTX 2080 Ti"`.
   Replace step 5 (`--rerun-shared`) so it still re-measures shared cells but within GPU_MODEL. Put
   Reverso/reverso-small FITS after the non-Reverso FITS step: add a first step that runs FITS-only for
   all non-Reverso adapters (`--model` loop), since on Geoffrey no FITS cell exists yet.
   Keep every step resumable. Do not run the script.
G. Docs: update `docs/phase0/sdd/constraints.md` cap line to say "2 GPUs/16 cores on hpc-node9;
   6 GPUs/36 cores on Geoffrey (user ruling 2026-11-20), configured via TOR_MAX_GPUS/TOR_MAX_CORES",
   and CLAUDE.md "Compute rules" likewise (keep everything else in CLAUDE.md unchanged).

Commit in logical commits (A+B, C, D+E, F+G is fine). Full fast suite green before the last commit.
Report path: `docs/phase0/sdd/task-15-report.md` (commit it with the last commit).
