# Final-review fix report

Items 1-8 of final-review-fix-brief.md done. Code: tor/report.py (length_rule_table, raw_len/preprocessed_len grid columns,
first-supported-mode fallback labelled "(mode)" in the model table, smoke loss caveat in section 11, section 5 cross-ref,
shared=True count), tor/models/reverso.py (recipe prefix), reports/phase0/deviations.md (length-axis bullet merged into
the Reverso padding bullet; +dirty bullet), 7 new tests in tests/test_report.py.

Verified from records: caps observed 512 (mantis8m, mantisv2, nutime, moment-*), chronos-bolt 2048, toto 4096, chronos2 8192,
timesfm25 16384 (brief numbers confirmed). Reverso records show preprocessed_len 1500 = raw_len (its padding to 2048 happens
inside the model, so the table does not show it; the existing bullet covers it).
+dirty counts: 41 records: 15 availability (8d15c03+dirty), 26 probes (25 RTX A6000, 1 no GPU model), all probes excluded by the
GPU filter. The brief said "hpc-node9"; the log records GPU model, not host, so the bullet says A6000 instead.
shared=True probe records included: 55 of 1184 grid probe records.
InceptionTime now shows s_per_epoch etc. with "(scratch)".

Tests: `pytest -m "not slow and not network"`: 147 passed. Re-render done (reports/phase0.md, probe_grid.csv).
Concern: docs/phase0/sdd/progress.md had uncommitted edits not mine; left unstaged. RED runs not separately captured.
