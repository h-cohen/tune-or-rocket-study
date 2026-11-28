VERDICT: CHANGES_REQUIRED
dry-run: not executed (PI-gated)
tests: 215/215
1. [blocker] tor/signal/pilot.py:477 Pilot configs have `arm` but no `mode`, so passing them to `isolated_runner` makes `_rid` (`tor/probes/memtime.py:186`) raise `KeyError: 'mode'` on timeout, no-idle-GPU, and child-crash paths, preventing runlog/`results.jsonl` records and the required retry flow.
