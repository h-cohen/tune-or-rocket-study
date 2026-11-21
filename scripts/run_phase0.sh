#!/bin/bash
# Phase 0 run driver. Runs the measurement steps ONE CLI AT A TIME.
# Caps (set the same numbers in TOR_MAX_GPUS / TOR_MAX_CORES, which tor.gpu and the CLIs enforce):
#   hpc-node9: 2 GPUs / 16 cores (defaults): JOBS=2 THREADS=16
#   Geoffrey:  6 GPUs / 36 cores (user ruling 2026-11-20):
#     TOR_MAX_GPUS=6 TOR_MAX_CORES=36 JOBS=6 THREADS=36 GPU_MODEL="NVIDIA GeForce RTX 2080 Ti" \
#       PY=... TOR_CACHE=... LOGS=... nohup bash scripts/run_phase0.sh > "$LOGS/driver.out" 2>&1 &
# JOBS (default 2) = concurrent GPU children; each child gets TOR_MAX_CORES/JOBS threads.
# THREADS (default 16) = CPU threads for the training-free baselines (must be <= TOR_MAX_CORES).
# GPU_MODEL (optional) = only records measured on that GPU model count for resume/skip, so a full
#   re-run on a new machine needs no --force and older records from other GPUs stay untouched.
# Every step is resumable: cells with ok/oom/diverged records (on GPU_MODEL, if set) are skipped;
# timeouts/errors are retried.
# Run it outside Claude Code's background-shell reaper (see the nohup line above).
cd "$(dirname "$0")/.."
PY="${PY:?set PY to the environment python}"
export TOR_CACHE="${TOR_CACHE:?set TOR_CACHE}"
JOBS="${JOBS:-2}"; THREADS="${THREADS:-16}"
if [ "$THREADS" -gt "${TOR_MAX_CORES:-16}" ] || [ "$JOBS" -gt "${TOR_MAX_GPUS:-2}" ]; then
  echo "THREADS=$THREADS must be <= TOR_MAX_CORES=${TOR_MAX_CORES:-16} and JOBS=$JOBS <= TOR_MAX_GPUS=${TOR_MAX_GPUS:-2}" >&2
  exit 1
fi
GM=(); [ -n "${GPU_MODEL:-}" ] && GM=(--gpu-model "$GPU_MODEL")
L="${LOGS:-$TOR_CACHE/logs}"; mkdir -p "$L"
step(){ echo "== $* $(date -u +%FT%TZ)"; "$@"; echo "exit $? $(date -u +%FT%TZ)"; }
NON_REVERSO="mantis8m mantisv2 nutime unishape inceptiontime moment-small moment-base chronos-bolt-small chronos-bolt-base chronos2 timesfm25 toto moment-large"

# 1. FITS cells of every non-Reverso adapter (default timeout).
for m in $NON_REVERSO; do
  step $PY -m tor.probes.memtime --model $m --fits-only --jobs $JOBS "${GM[@]}" >> $L/d-fits-$m.log 2>&1
done
# 2. Reverso FITS cells. Reverso models use a 5400 s timeout (ruling: a LoRA epoch takes ~650 s on an A6000).
step $PY -m tor.probes.memtime --model reverso --fits-only --jobs $JOBS --timeout 5400 "${GM[@]}" >> $L/d-reverso.log 2>&1
step $PY -m tor.probes.memtime --model reverso-small --fits-only --jobs $JOBS --timeout 5400 "${GM[@]}" >> $L/d-reverso-small.log 2>&1
# 3. Smoke runs (ShapeletSim training split, declared pilot-exposed).
step $PY -m tor.probes.smoke --model all --jobs $JOBS "${GM[@]}" >> $L/d-smoke.log 2>&1
# 4. Training-free timing (CPU; nothing else may run concurrently) and TabPFN limits.
step $PY -m tor.baselines --which all --shapes fits,p50 --threads $THREADS >> $L/d-baselines.log 2>&1
# 5. Hosted TabPFN (user-approved; synthetic data only in Phase 0).
step $PY -m tor.baselines --which rocketpfn --shapes fits,p50 --hosted --threads $THREADS >> $L/d-hosted.log 2>&1
step $PY -m tor.baselines --which masht --shapes fits,p50 --hosted --threads $THREADS >> $L/d-hosted.log 2>&1
# 6. Re-measure FITS cells whose records on GPU_MODEL (all records if unset) were taken on a
#    shared/unmeasured GPU.
step $PY -m tor.probes.memtime --model all --jobs $JOBS --rerun-shared --fits-only "${GM[@]}" >> $L/d-rerun-shared.log 2>&1
# 7. Rest of the probe grid, non-Reverso models (Reverso grid only if time allows, with --timeout 5400).
for m in $NON_REVERSO; do
  step $PY -m tor.probes.memtime --model $m --jobs $JOBS "${GM[@]}" >> $L/d-grid-$m.log 2>&1
done
