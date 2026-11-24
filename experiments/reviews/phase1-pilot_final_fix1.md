# Final review blocker fix

Updated `tor.probes.memtime._rid` to use `mode` when present and fall back to `arm` for signal
and pilot configs. Probe and smoke identifiers retain their existing format, and pilot config
keys and hashes remain unchanged.

Added isolated-runner failure-path coverage for pilot timeout, no-idle-GPU, and child-crash cases.
The tests verify the resulting pilot record is appended to both `runs/runlog.jsonl` and
`experiments/results.jsonl` with the original config and a `pilot-` run id.

Signal configs are also affected because they lack `mode`; the same fallback covers their failure
records. Successful signal records are unchanged because their IDs are built separately.

Verification:
- Focused regression tests: 4/4 passed.
- Required fast suite: 219 passed, 82 deselected (`TOR_CACHE=/mnt5/home/hadar/tor-cache /mnt5/home/hadar/envs/tor/bin/python -m pytest -m "not slow and not network" -q`).
