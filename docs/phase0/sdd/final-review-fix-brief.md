# Final-review fix wave (branch phase0-harness, HEAD 6d01369)

Read first: docs/phase0/sdd/implementer-common.md and docs/phase0/sdd/constraints.md, with the path
overrides of docs/phase0/sdd/task-15-brief.md (repo /mnt5/home/hadar/tune-or-rocket, python
/mnt5/home/hadar/envs/tor/bin/python, TOR_CACHE=/mnt5/home/hadar/tor-cache, no commit-msg hook: plain
messages, no trailers). No GPU runs; no new measurements. Every number must come from run records.

## Important (all must be fixed)
1. Input truncation/resizing is hidden. Most ok RTX 2080 Ti probe records have
   `extra.preprocessed_len != extra.raw_len` (mantis8m, mantisv2, nutime, moment-* map every length to
   512; chronos-bolt caps at 2048, toto 4096, chronos2 8192, timesfm25 16384 — verify each from the
   records/adapters, do not copy these numbers blindly). Fix: add `raw_len` and `preprocessed_len` columns
   to probe_grid.csv (tor/report.py grid-CSV row builder); in the report's §3 add a per-model table of the
   length rule as observed in records (e.g. min/max preprocessed_len per model, read from records), and a
   deviations.md bullet: probe timings/memory at a raw length above a model's cap reflect the truncated/resized
   input, so the length axis does not measure cost at full length for those models. Extend the existing
   Reverso padding bullet rather than duplicating it.
2. Model table shows InceptionTime s_per_epoch/peaks as "missing: no ok full-mode FITS record" although
   `probe-inceptiontime-scratch-1795210375213` is an ok FITS record. Fix in tor/report.py (~240-285): when
   a model has no full mode, use the first supported mode's FITS record and label the value with the mode,
   e.g. "(scratch)". Test it.
3. §11 "Anything unexpected" lists the 4 smoke "loss did not decrease" errors without the caveat. Append
   the reason and "loss check on 1-step epochs (20 training series); see §9" for smoke records whose error
   reason is "loss did not decrease". Test it.
4. Reverso recipe string (tor/models/reverso.py ~209) cites Jain et al. 2611.06988 (a third-party paper
   that used Reverso), while the corpus cites Fu et al. 2602.17634 (model authors). Prefix the recipe with
   "third-party protocol (Jain et al., not the model authors):". Update any test that pins the string.

## Cheap minors (also do)
5. deviations.md: one bullet — records tagged `+dirty` (commit 8d15c03+dirty) are hpc-node9 records
   (excluded from the tables by the GPU filter) and the 15 availability records; verify the counts from
   the log and state them.
6. §3: add the count of shared=True probe records among the included (RTX 2080 Ti) records, computed from the log.
7. Add a test that the rendered report and probe_grid.csv contain no accuracy/F1/score/validation columns.
8. §10 cross-reference "see TabPFN limits" → "see §5 TabPFN limits".

Then re-render: `TOR_CACHE=/mnt5/home/hadar/tor-cache /mnt5/home/hadar/envs/tor/bin/python -m tor.report --out reports/phase0.md --gpu-model "NVIDIA GeForce RTX 2080 Ti"`,
read the changed sections, run the full fast suite, commit (code+tests, then report re-render).
Report: docs/phase0/sdd/final-review-fix-report.md (commit it).
