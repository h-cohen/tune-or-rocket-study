VERDICT: APPROVE
tests: 281/281
1. [minor] tests/test_signal2_run.py:489 the E cell asserts only its `ks` ladder and not `config`/`config_hash` identity with the original plain attempt (`probe_e`), although it is the same shape as the 7 real cells (verified instead on the real runlog: all 7 task hashes match their earliest plain record).
2. [minor] tor/signal/signal2.py:366 `_accum_batches` floor-divides `batch_size // k` and clamps with `max(1, ...)` instead of asserting divisibility, so a hypothetical non-divisible (batch, k) pair would silently change chunk granularity (correctness unaffected: micro >= 1 is guaranteed, chunkable stages are per-row, and `_split_backward` handles the final partial chunk).
