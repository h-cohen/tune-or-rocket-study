# Task: close two E4 asset gaps (no new runs, no edits to existing run records)
Context: `reports/e4_summary.md`. Run records for E4 are now committed (HEAD).
1. Extend `scripts/paper/make_assets.py` (+ tests): paired comparison MiniRocket vs each of the 5 FMs' full fine-tune arm at both budgets, same method as the existing MR-Hydra/RocketPFN pairs (seeds averaged first, 95% BCa CI, two-sided sign-flip, Holm over the 10 FM pairs), with macros and a compact table (`tab_minirocket_pairs`), and TOST/equivalence rows if the existing equivalence module supports it for the ladder pairs.
2. Regenerate assets so provenance cites the run-log commit that contains the E4 records; `--strict` must exit 0.
3. Update `reports/e4_summary.md`: replace the "missing" CI/p lines with generated numbers; fix the muddled random-probe line (state only a number that comes from an existing macro, with its true reference, or delete it); note the CPU core-hour figure is an upper bound on a shared host.
4. Run the affected tests; commit explicit paths, plain message, no trailers.
Report <= 10 lines: commands, exit codes, commit hash, the 10 new FM-vs-MiniRocket (delta, CI, Holm p) values.
