# Review r8 — E2b failed-cell retry path + E2c full seed-0 recovery plan (pre-GPU-launch gate)

- **Scope**: all commits on `phase1-pilot` after `6e5cdfc` ("specs: add E2c addendum") — exactly one
  commit, `da299e1` "signal2: E2b failed-cell retry path and E2c full seed-0 recovery plan"
  (`tor/signal/signal2.py`, `tor/signal/run.py`, `scripts/paper/make_assets.py`,
  `tests/test_signal2_run.py`, `tests/test_paper_assets.py`; 595 insertions, 29 deletions).
- **Reviewer**: `opencode-go/mimo-v2.6-pro` (implementer: `opencode-go/deepseek-v4.1-flash`;
  different model family). Read-only review; no files modified except this verdict; no GPU run launched.
- **Inputs checked**: spec addendum `experiments/specs/phase1-signal2.md` lines 105-121, orchestrator
  ruling in the tail of `experiments/logs/orchestrator-postrunA.out`, the full diff, live dry runs,
  full test suite, and generator old-vs-new byte comparison.

## VERDICT: APPROVE

Launch is safe under the invocation discipline in "Safe launch procedure" below (binding ops
guidance; items marked "non-blocking" are follow-ups, not conditions of this approval).

## Checklist evidence

1. **Recipe integrity — PASS.** `tor/signal/pilot.py` and all of `tor/signal/recipe.py` are untouched
   by `da299e1` (`git show --stat`). `_run_full` (signal2.py:556-565) now delegates to `_run_e2b`
   (567-581): identical training to the old `_run_full` — `pilot_recipe("full")` = lr 1e-4
   (`PILOT_LR["full"]`, the removed `FULL_LR`), `floor_epochs`, wd 0.01, warmup 0.1, `warmup_cosine`,
   mode `"full"` — plus the nested fine-tuned-TabPFN evaluation (`derive_ft=(arm == "full")`) the
   spec requires. No change to arms, seeds (`S2_SEEDS`/`E2B_*` untouched), datasets, budgets,
   `heldout_frac`, `_config_key`, `_cell_identity`, or any gate. `run_cell` dispatch unchanged.
   Accumulation recovery settings are the existing chain stage-2 path verbatim: `run_tasks`
   (signal2.py:1100-1107) calls the same `run_oom_accum` with the same `ACCUM_KS = (2,4,8,16,32,64)`
   ladder and `oom_accum={"k": k}` runtime override; `_train_and_score` (471-472) switches gradient
   checkpointing on where supported and shrinks micro/eval batches exactly as before
   ("Runtime override only: the recovery never changes the cell's config").
2. **Runlog integrity — PASS.** The diff adds no write path except `run_plan(..., force=)` and the
   `--retry-failed` planner/runner. Both `run_plan` and `run_oom_accum` (signal2.py:821-848) only
   `append(...)` records; `append_result` opens `experiments/results.jsonl` with `O_APPEND` + flock
   (850-871). No code edits, rewrites or deletes of `runs/runlog.jsonl` /
   `experiments/results.jsonl` anywhere in the diff. Failed records are preserved (the retry adds
   new records with the same `config_hash` alongside the old ones — verified by design at 788-808
   and by the tests).
3. **Retry path — PASS.** `retry_failed_tasks` (signal2.py:788-816) targets exactly the latest
   record per config key (`_config_key`, grad-ckpt-agnostic) with status in `RETRY_STATUSES =
   ("error", "oom")`, arm in `ARMS` (derived `ft_tabpfn` excluded), and `cfg["experiment"] in only`.
   An ok cell can never be replanned (status filter on the latest record). The invocation must
   carry `--only E2b`: without it `only` defaults to `("E1","E2","E3")` and E2b records
   (`experiment="E2b"`) match nothing — verified: `--retry-failed --dry-run` and
   `--only E2c --retry-failed --dry-run` both plan 0 cells. R7 item-1 residue is therefore clean:
   the 33 cells are reachable only through an invocation carrying `--only E2b`. Task config is
   `original[key].config` (earliest non-checkpointed record; `_original_configs`, 768-786), i.e. the
   exact planned cell config, never the failed retry's. `--retry-failed` is mutually exclusive with
   `--oom-retry`/`--oom-retry-accum` (1082-1084) and pinned by
   `test_retry_failed_and_oom_retry_accum_are_exclusive`.
4. **E2c plan — PASS.** `e2c_cells` (signal2.py:981-1001) = `loaded_e2_models` x 20 datasets x 2
   budgets x seed 0, arm `full`, config `experiment="E2"`, `grad_ckpt=False` — byte-identical to the
   E2 `full` seed-0 config (`signal2_config(..., "E2")`), so the rerun supersedes the older E2 record
   under the latest-record rule and adds no new cell identity. 80 unique config keys (duplicate-key
   guard raises). Run with `force=True` (1150; `run_plan` 203: `todo = list(cells) if force`), so no
   done-set skipping at all — every one of the 80 reruns, including the non-ok/recovered-by-sibling
   UniShape seed-0 identities. No probe/head/lora/grid/tuned cells: with `only=("E2c",)`
   `first_pass_cells`, `dependent_cells` and `probe_random_cells` all return 0 (they match on "E1",
   "E2", "E1b", "E1c", "E2b", "E3" labels only). Derived `ft_tabpfn` records come from the standard
   `split_ft_tabpfn` post hook, which fires on `E2C in only` (1085) — exactly as for seeds 1-2.
   Every E2c invocation carries `--only E2c` (the plan only builds when `E2C in only`). The
   post-run worry "E2c planning may diverge from the 80-cell assumption" does not materialize:
   `e2c_cells` ignores `reused_cell_identities`, and the dry run plans exactly 80.
5. **Provenance — PASS.** `da299e1` touches no file under `paper/generated/`. Supersession is
   generated, not hand-typed: `cells_frame` records every `ok` record of a config that is not the
   used one (make_assets.py:234-242) and `provenance()` renders "### Superseded `ok` records" with
   per-cell `used`/`superseded` run ids (1568-1585); `test_superseded_ok_records_are_listed_not_
   double_counted` pins it. Verified by running the generator: the only output change vs the
   pre-change generator is the two intended provenance additions. The uncommitted working tree
   `paper/generated/` (post-run step-5 regeneration, per orchestrator-postrunA.out) was verified to
   be generator output: byte-identical to a fresh regeneration under the pre-change generator except
   the new sections; no hand-edits.
6. **Tests — PASS.** Full suite: **404 passed, 0 failed** (35 warnings, 19m15s). New coverage is
   adequate for the new paths: retry targeting/original-config/ladder semantics
   (`test_retry_failed_targets_latest_error_and_oom_cells_with_the_original_config`),
   `main()` retry end-to-end, retry dry-run prints-and-runs-nothing, retry/oom-accum exclusivity,
   `run_plan(force=)`, E2c plan exactness + identity equality with the E2 config, no key collisions,
   E2c dry-run, E2c forced pass derives `ft_tabpfn`, plus the two `cells_frame` tests
   (`test_superseded_ok_records_...`, `test_checkpointed_sibling_is_never_a_second_row`).
   The one known flake (`tests/test_probes.py::test_timeout_includes_partial_progress`, r7-confirmed
   host-load flake, pre-existing) did not fire this run; it is the same test r7 identified and is
   untouched by this diff.
7. **Dry runs — PASS.** Observed:
   - `--only E2b --retry-failed --dry-run` → "plan (retry-failed): 33 primary cell(s), 12 derived
     ft_tabpfn record(s)"; composition lora 15 (frac) + 3 (per_class_5 HandOutlines), full 10 (frac)
     + 2 (per_class_5 HandOutlines), head 3 (frac HandOutlines), all `unishape`, `experiment=E2b`,
     seeds 0-2 — exactly the 33 non-ok cells of the post-run report, nothing else. Ladder printed as
     `k=[2, 4, 8, 16, 32, 64]` per cell (error ⇒ restart).
   - `--only E2c --dry-run` → "plan (E2c): 80 primary cell(s), 80 derived ft_tabpfn record(s)";
     2 models x 20 datasets x 2 budgets, arm `full`, seed 0, `experiment=E2`, `grad_ckpt=false`.
8. **Implementer-flagged risks — assessed; see procedure below.** All four are operational
   (compute-waste / silent-no-op / documentation), none is a scientific-integrity defect.

## Risk assessments and safe launch procedure (binding)

**Risk 1 — `cells_frame` drops a checkpointed run whose non-checkpointed sibling succeeded.**
Verified no-op on the current runlog: generator run at `da299e1^` vs `da299e1` over the same
`runs/runlog.jsonl` produces **byte-identical** `numbers.tex`, all `tab_*.tex` and all three figures
(`diff -rq`: only `provenance.md` differs, by the two new sections; `duplicate_siblings: 0` in the
new output). Note the change is *not* cosmetic after the retry lands: the 33 cells have successful
grad-ckpt sibling configs today (post-run report: 67 failed attempts recovered by siblings), so once
the plain retry records go `ok`, plain + checkpointed `ok` rows would double-count the same cell
under the old rule; the new rule keeps the non-checkpointed row (consistent with
`signal2_report.py`'s `(plain or group)[-1]` rule) and counts the drop in `duplicate_siblings`.
This is the correct behavior; tables after the retry will legitimately change by this rule.

**Risk 2 — `_run_full` change affects future `--only E2` full reruns.** Correct: any future E2 `full`
rerun now also runs the nested fine-tuned-TabPFN evaluation (extra wall time per cell) and, unless
the invocation includes `--only E2b` or `--only E2c`, its derived result is not split into a separate
record (post-hook condition, signal2.py:1085). No effect on any existing record and none on E2c
(whose invocations carry `--only E2c`). Safe as long as ops does not run bare `--only E2` full
reruns expecting old timing; record this in the ops notes.

**Risk 3 — stage-3 wastage and `--retry-failed` + `--only E2c`.** Confirmed:
- `--retry-failed` is accepted together with `--only E2c` but is **not valid** for E2c recovery: the
  E2c cells keep `experiment="E2"` in their config (deliberate supersession design), while
  `retry_failed_tasks` filters `cfg["experiment"] in only` — so `--only E2c --retry-failed` plans
  **0 cells and exits 0** (verified). Silent no-op; never rely on it.
- The only targeted recovery form that both fails-only *and* still emits the derived `ft_tabpfn`
  record is **`--only E2 --only E2c --retry-failed [--timeout ...]`** ("E2" matches the records'
  experiment; "E2c" switches the post hook on). `--only E2 --retry-failed` alone targets the same
  cells but silently drops the derived records. (Today this form plans 0 cells: the runlog's only
  latest-non-ok keys are the 33 E2b cells — verified directly over `runs/runlog.jsonl`. The post-run
  report's "6 non-ok full identities / 2 error probe identities" are recovered-by-sibling at
  grad-ckpt-agnostic config-key level and are not retry targets.)
- A timed-out cell is recorded `not_run: timeout (...)` (`tor/probes/memtime.py` `_not_run`), which
  `RETRY_STATUSES` does not cover: a stage-1 timeout has **no** targeted recovery — the only
  recipe-exact remedy is a full `--only E2c --timeout 21600` force pass (all 80 again). Therefore
  prefer a single stage 1 with `--timeout 21600` (or accept the re-force if timeouts occur).
- **Correct E2c sequence** (each step gated by the checks in Risk 4; `main()` returns 0 always):
  1. `export TOR_CACHE=/mnt5/home/hadar/tor-cache` (mandatory; omitting it caused the 33 errors).
  2. `python -m tor.signal.signal2 --only E2c --timeout 21600` (stage 1; force-runs all 80 — this is
     the only invocation that ever force-reruns the 80).
  3. Only if any of the 80 is latest-`oom`: `--only E2c --oom-retry-accum` (not a force pass; it
     targets latest-oom cells only — note its selector is experiment-unscoped, pre-existing).
  4. Only if any of the 80 is latest `error`/`oom` afterwards: `--only E2 --only E2c --retry-failed
     --timeout 21600`. If any is `not_run: timeout`: re-run step 2 (accepting the 80-cell re-force).
  5. Never run plain `--only E2c` as a cleanup step after step 2 (it re-forces all 80).
  E2b leg (before or after, independently): one invocation `--only E2b --retry-failed` with the same
  `TOR_CACHE` (exact chain stage-2 recipe: grad ckpt where supported, k ladder 2..64; an `error`
  restarts at k=2, an `oom` escalates past the tried factor). Repeat the identical invocation only
  for cells whose latest record is again `error`/`oom`. Done ⇔ `--only E2b --retry-failed --dry-run`
  prints "plan (retry-failed): 0 primary cell(s)".

**Risk 4 — detecting remaining non-ok cells between stages (exit codes useless).** Verifiable,
read-only checks:
- E2b leg: `--only E2b --retry-failed --dry-run` → `0 primary cell(s)` (it lists exactly the cells
  whose latest record is `error`/`oom`, so a non-empty plan is the work list).
- E2c leg: latest-record query over `runs/runlog.jsonl` (grad-ckpt-agnostic config key): require
  `E2 full seed-0 latest-ok: 80 / 80` **and** 80 distinct `ok` `ft_tabpfn` seed-0 records with
  `experiment="E2"` (validated baseline today: `80 / 80` full, `0` derived). The query the reviewer
  used is reproduced in the Residual notes below.
- Do **not** use the E2c dry-run's "superseded: N of 80" line as a completion check: it counts
  identity-level ok records of any experiment and already reads `80 of 80` *before* E2c runs
  (verified). It cannot distinguish "E2c done" from "E2c never ran".
- Final gate (spec): `make_assets.py --strict` must exit 0 after both legs.

## Residual concerns for the orchestrator (non-blocking)

1. `--only E2c --retry-failed` silently planning 0 is a foot-gun; consider a minimal follow-up
   (map `E2C` to its record experiment `E2C_CONFIG_EXPERIMENT` in `retry_failed_tasks`, or restrict
   E2c retries to the `e2c_cells` identities). Until then the two-`--only` form above is mandatory.
2. `--oom-retry-accum`'s selector ignores `--only` (pre-existing, r7-noted): under `--only E2c` it
   would also pick up any other experiment's latest-oom cell. Sequence the legs and re-check the
   dry-run plans to keep scope tight; with the runlog as it is today the scope difference is empty.
3. `run_oom_accum` stops a cell's ladder at the first non-OOM record, so a persistent `error` at k=2
   never tries k=4 (a repeat `--retry-failed` restarts at k=2). Consistent with chain stage-2
   semantics; if a cell errors persistently, stop and report rather than looping the invocation.
4. Working tree is dirty with post-run artifacts (`paper/generated/*` regenerated-but-uncommitted,
   `experiments/logs/orchestrator*.out` untracked): generated content verified clean (no hand-edits),
   but commit or discard deliberately before launch bookkeeping.

Completion-check query used (read-only, over `runs/runlog.jsonl`, kind `signal2`): group records by
`json.dumps({k: v for k, v in config.items() if k != "grad_ckpt"}, sort_keys=True)`; count groups
whose latest record has `experiment=="E2"`, `arm=="full"`, `seed==0`, `model` in
{moment-large, unishape} with `status=="ok"` (want 80), and distinct config keys of records with
`experiment=="E2"`, `arm=="ft_tabpfn"`, `seed==0`, `status=="ok"` (want 80).
