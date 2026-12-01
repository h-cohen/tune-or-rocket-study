#!/bin/bash
# E2c chain: E2b recovery (r8-approved retry path) -> E2c full seed-0 rerun -> verification.
# Modeled on experiments/e2b-chain.sh but with exit-code-independent verification:
# main() always returns 0, so stage gating uses read-only runlog queries + dry-run plans
# (review phase1-signal2_r8, point 8; the query is the one reproduced in its Residual notes).
# Every invocation carries --only (never bare); --oom-retry-accum is FORBIDDEN here (its
# selector ignores --only, r8 residual concern 2). Never commits, never regenerates assets.
# TOR_CACHE is mandatory: the earlier rerun without it silently lost checkpoints and wrote
# bogus `error` records.
set -u
cd /mnt5/home/hadar/tune-or-rocket
export TOR_CACHE=/mnt5/home/hadar/tor-cache
export TOR_MAX_GPUS=6
export TOR_MAX_CORES=36
PY=/mnt5/home/hadar/envs/tor/bin/python
LOG=experiments/logs/e2c-chain.log
STATUS=experiments/logs/e2c-chain.status
banner() { echo "=== $1 $(date -u '+%Y-%m-%dT%H:%M:%SZ') ===" >> "$LOG"; }
note() { echo "$1" | tee -a "$LOG" >> "$STATUS"; }

# Read-only completeness counts over runs/runlog.jsonl (r8 Residual-notes query):
# latest record per grad-ckpt-agnostic config key. Wants: e2b primary 800 (incl. probe)
# + derived 160; e2c full seed-0 80 + derived seed-0 80.
verify() { $PY - "$1" <<'EOF'
import json, sys
from collections import defaultdict
def key(cfg): return json.dumps({k: v for k, v in cfg.items() if k != "grad_ckpt"}, sort_keys=True)
groups = defaultdict(list)
with open(sys.argv[1]) as fh:
    for line in fh:
        try: rec = json.loads(line)
        except json.JSONDecodeError: continue
        if rec.get("kind") != "signal2": continue
        groups[key(rec.get("config", {}))].append(rec)
latest = {k: max(v, key=lambda r: r.get("run_id", "")) for k, v in groups.items()}
def count(exp, arm, seed=None, models=None):
    n = 0
    for g, rec in latest.items():
        cfg = rec["config"]
        if (rec.get("status") == "ok" and cfg.get("experiment") == exp
                and cfg.get("arm") == arm and (seed is None or cfg.get("seed") == seed)
                and (models is None or cfg.get("model") in models)):
            n += 1
    return n
ft_arms = ("head", "lora", "full", "probe")
e2b_p = sum(count("E2b", a) for a in ft_arms)
e2b_d = count("E2b", "ft_tabpfn")
e2c_f = count("E2", "full", 0, ("moment-large", "unishape"))
e2c_d = count("E2", "ft_tabpfn", 0)
print(f"e2b_primary_ok={e2b_p}/800 e2b_derived_ok={e2b_d}/160 "
      f"e2c_full_seed0_ok={e2c_f}/80 e2c_derived_seed0_ok={e2c_d}/80")
EOF
}

# Latest non-ok E2 full seed-0 cells (the e2c_incomplete work list, e.g. not_run timeouts).
remaining_e2c() { $PY - "$1" <<'EOF'
import json, sys
from collections import defaultdict
def key(cfg): return json.dumps({k: v for k, v in cfg.items() if k != "grad_ckpt"}, sort_keys=True)
groups = defaultdict(list)
with open(sys.argv[1]) as fh:
    for line in fh:
        try: rec = json.loads(line)
        except json.JSONDecodeError: continue
        if rec.get("kind") != "signal2": continue
        groups[key(rec.get("config", {}))].append(rec)
latest = {k: max(v, key=lambda r: r.get("run_id", "")) for k, v in groups.items()}
rem = []
for g, rec in latest.items():
    cfg = rec["config"]
    if (cfg.get("experiment") == "E2" and cfg.get("arm") == "full" and cfg.get("seed") == 0
            and cfg.get("model") in ("moment-large", "unishape") and rec.get("status") != "ok"):
        rem.append({k: cfg.get(k) for k in ("model", "dataset", "budget", "arm", "seed")}
                   | {"status": rec.get("status")})
print(json.dumps(rem, sort_keys=True))
EOF
}

banner "STAGE 1 E2b recovery: --only E2b --retry-failed --timeout 21600 --jobs 6"
$PY -m tor.signal.signal2 --only E2b --retry-failed --timeout 21600 --jobs 6
rc=$?
banner "STAGE 1 exit rc=$rc (exit codes lie; verification decides, r8 point 8)"

banner "STAGE 2 verify E2b (dry-run plan + runlog counts)"
plan1=$($PY -m tor.signal.signal2 --only E2b --retry-failed --dry-run 2>&1 | head -n 1)
banner "STAGE 2 dry-run: $plan1"
v1=$(verify runs/runlog.jsonl)
banner "STAGE 2 counts: $v1"
note "stage2_verify_e2b: $v1 (retry plan: $plan1)"
case "$plan1" in
  "plan (retry-failed): 0 primary cell(s), 0 derived"*) e2b_plan_ok=1 ;;
  *) e2b_plan_ok=0 ;;
esac
case "$v1" in
  "e2b_primary_ok=800/800 e2b_derived_ok=160/160 "*) e2b_ok=1 ;;
  *) e2b_ok=0 ;;
esac
if [ "$e2b_ok" -eq 0 ]; then
  note "e2b_incomplete (retry plan nonempty or counts short; see log and runs/runlog.jsonl)"
fi

banner "STAGE 3 E2c: --only E2c --timeout 7200 --jobs 6"
$PY -m tor.signal.signal2 --only E2c --timeout 7200 --jobs 6
rc=$?
banner "STAGE 3 exit rc=$rc (exit codes lie; verification decides)"

banner "STAGE 4 verify E2c (runlog counts)"
v2=$(verify runs/runlog.jsonl)
banner "STAGE 4 counts: $v2"
note "stage4_verify_e2c: $v2"
case "$v2" in
  "e2b_primary_ok=800/800 e2b_derived_ok=160/160 e2c_full_seed0_ok=80/80 e2c_derived_seed0_ok=80/80") e2c_ok=1 ;;
  *) e2c_ok=0 ;;
esac
if [ "$e2c_ok" -eq 1 ]; then
  note "ok"
  exit 0
fi

banner "STAGE 5 targeted recovery plan inspection: --only E2 --only E2c --retry-failed --dry-run"
dry=$($PY -m tor.signal.signal2 --only E2 --only E2c --retry-failed --dry-run 2>&1)
banner "STAGE 5 dry-run head: $(echo "$dry" | head -n 1)"
# Planned-cell scope check: only E2c identities may be touched (full, seed 0, E2, the two
# models). Any probe/head/lora/grid/tuned cell => blocked_arm_scope (hard rule).
scope=$($PY -c 'import json,sys
bad=[]; n=0
for line in sys.stdin:
    line=line.strip()
    if not line.startswith("{"): continue
    cfg=json.loads(line)
    if (cfg.get("arm")=="full" and cfg.get("seed")==0 and cfg.get("experiment")=="E2"
            and cfg.get("model") in ("moment-large","unishape")):
        n+=1
    else:
        bad.append(line)
print(json.dumps({"in_scope": n, "out_of_scope": bad}))' <<< "$dry")
banner "STAGE 5 scope: $scope"
case "$scope" in
  '{"in_scope": 0, "out_of_scope": []}')
    rem=$(remaining_e2c runs/runlog.jsonl)
    banner "STAGE 5 targeted form plans 0 cells; remaining: $rem"
    note "e2c_incomplete remaining=$rem (no targeted recovery form reaches these cells; orchestrator decides)"
    exit 0 ;;
  *'"out_of_scope": []}')
    banner "STAGE 6 targeted E2c retry: --only E2 --only E2c --retry-failed --timeout 21600 --jobs 6"
    $PY -m tor.signal.signal2 --only E2 --only E2c --retry-failed --timeout 21600 --jobs 6
    rc=$?
    banner "STAGE 6 exit rc=$rc (exit codes lie; verification decides)"
    v3=$(verify runs/runlog.jsonl)
    banner "STAGE 6 counts: $v3"
    note "stage6_verify: $v3"
    case "$v3" in
      "e2b_primary_ok=800/800 e2b_derived_ok=160/160 e2c_full_seed0_ok=80/80 e2c_derived_seed0_ok=80/80") note "ok" ;;
      *) rem=$(remaining_e2c runs/runlog.jsonl)
         note "e2c_incomplete remaining=$rem (after targeted retry; no plain re-force without the orchestrator)" ;;
    esac
    exit 0 ;;
  *)
    banner "STAGE 5 would touch other arms' cells; chain blocked"
    note "blocked_arm_scope planned=$scope"
    exit 0 ;;
esac
