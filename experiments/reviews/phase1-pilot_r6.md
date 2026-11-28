VERDICT: CHANGES_REQUIRED
dry-run: n/a (report has no launch)
tests: 212/212
1. [major] tor/signal/pilot_report.py:230 `grad_ckpt_retries` only inspects surviving de-duplicated rows for selected model arms, so retries superseded by a later non-checkpoint success (and any free-arm retries) are omitted.
2. [major] tor/signal/pilot_report.py:166 `_costs` charges both the full record's inclusive `wall_s` and the derived `ft_tabpfn` record's `wall_s`, double-counting the TabPFN portion.
