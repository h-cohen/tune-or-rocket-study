# Task: post-run steps for E4 (no new runs, no edits to run records)
Run finished: 120/120 ok (`runs/runlog.jsonl`, exp_id e4-minirocket-baseline).
1. `PYTHONPATH=. /mnt5/home/hadar/envs/tor/bin/python scripts/validation/minirocket_check.py --summary` (fills `recorded` column); confirm 36/36 cells identical to aeon.
2. `make_assets.py --strict` (use the repo's usual invocation/env); must exit 0; regenerate `paper/generated/` incl. provenance.
3. Commit generated assets and validation report with explicit paths, plain message, no trailers.
4. Write `reports/e4_summary.md` (<= 40 lines, numbers copied from generated assets only): MiniRocket mean accuracy at both budgets; its rank/CD position among RocketPFN, MR-Hydra, 5 FMs' best arms; paired difference vs RocketPFN, MR-Hydra, and each FM full fine-tune (Holm p, CI); frozen probe arms vs MiniRocket (sign check against paper 1's 3.9-9.6 pt deficit); CPU core-hours; any warnings.
Report <= 12 lines: commands, exit codes, commit hash, headline numbers.
