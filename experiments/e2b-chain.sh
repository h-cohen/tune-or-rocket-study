#!/bin/bash
# E2b chain (E1b/E1c pattern): primary -> accum retry -> accum retry with 6h timeout.
# Every invocation carries --only E2b (binding review mandate, phase1-signal2_r7):
# the derived ft_tabpfn split fires only on E2b-post runs, including OOM recovery.
# Stops after the first stage with no missing cells. Writes a status line at the end.
# Never commits, never regenerates assets, never runs signal2_report.
set -u
cd /mnt5/home/hadar/tune-or-rocket
export TOR_CACHE=/mnt5/home/hadar/tor-cache
PY=/mnt5/home/hadar/envs/tor/bin/python
LOG=experiments/logs/e2b-chain.log
STATUS=experiments/logs/e2b-chain.status
banner() { echo "=== $1 $(date -u '+%Y-%m-%dT%H:%M:%SZ') ===" >> "$LOG"; }

banner "STAGE 1 primary: --only E2b --timeout 7200"
$PY -m tor.signal.signal2 --only E2b --timeout 7200
rc=$?
banner "STAGE 1 exit rc=$rc"
if [ "$rc" -eq 0 ]; then
  banner "chain complete after stage 1"
  echo "ok" > "$STATUS"
  exit 0
fi

banner "STAGE 2 oom-retry-accum: --only E2b --oom-retry-accum"
$PY -m tor.signal.signal2 --only E2b --oom-retry-accum
rc=$?
banner "STAGE 2 exit rc=$rc"
if [ "$rc" -eq 0 ]; then
  banner "chain complete after stage 2"
  echo "ok" > "$STATUS"
  exit 0
fi

banner "STAGE 3 oom-retry-accum+6h: --only E2b --oom-retry-accum --timeout 21600"
$PY -m tor.signal.signal2 --only E2b --oom-retry-accum --timeout 21600
rc=$?
banner "STAGE 3 exit rc=$rc"
if [ "$rc" -eq 0 ]; then
  banner "chain complete after stage 3"
  echo "ok" > "$STATUS"
else
  banner "chain incomplete: stage 3 rc=$rc"
  echo "incomplete: stage 3 rc=$rc (missing cells; see $LOG and runs/runlog.jsonl)" > "$STATUS"
fi
