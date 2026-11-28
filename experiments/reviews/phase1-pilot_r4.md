VERDICT: CHANGES_REQUIRED
dry-run: not executed (needs GPUs; PI-gated)
tests: 204/204
1. [major] tor/signal/pilot.py:371 `oom_retry_cells` can turn a derived `ft_tabpfn` OOM record into a standalone `grad_ckpt=True` cell, violating the "ft_tabpfn never a cell" invariant and causing `run_cell` to reject the retry.
