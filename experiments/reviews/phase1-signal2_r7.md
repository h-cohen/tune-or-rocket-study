# phase1-signal2_r7 — independent review of fad3bad and 18b1137 (E2b pilot arms + paper assets)

Reviewer pass, 2026-11-28. Independent reviewer (MiMo-V2.6-Pro; different family from the
implementer, DeepSeek). Branch `phase1-pilot`. Commits under review: `fad3bad` ("signal2: implement
E2b pilot arms and seeds for MOMENT-large and UniShape") and `18b1137` ("paper: unify probe-gain
pairing and extend assets for five-model arms"). Nothing outside this file was edited; no code,
no commits, no GPU jobs, no asset regeneration, `TOR_PHASE` untouched, official test splits unread.
Evidence below is from `git show`, the runlog (`runs/runlog.jsonl`, read-only queries), the spec
`experiments/specs/phase1-signal2.md` (Addendum 2026-11-27 — E2b), `experiments/reviews/paper_r1.md`,
and the fast test suite.

## Findings

F1. [major] `tor/signal/signal2.py:757-780` (`run_oom_accum`) — the derived-record hook is never
    applied on the accumulation-recovery path. `main()` wires the split only through
    `run_plan(..., post=partial(split_ft_tabpfn, kind=KIND))` (line 976, used by first pass and
    `--oom-retry`), but the `--oom-retry-accum` branch calls `run_oom_accum`, which appends each
    recovered record directly (`rec = runner_for_k(k)(task["config"]); append(rec, runlog)`) with
    no `post`. Quote (Addendum E2b): "Accumulation OOM recovery applies; no cell may be missing."
    An E2b `full` cell that needs accumulation recovery records its nested result in
    `extra["ft_tabpfn"]` but never yields the standalone `arm: "ft_tabpfn"` record that
    `make_assets.cells_frame` consumes (it builds cells from record configs only), so the FT-TabPFN
    cell silently disappears for that dataset. This path is likely to fire: UniShape `full` is the
    OOM-prone cell class (`bf848bb`, 5 HandOutlines OOM-recovery runs). It would surface only at
    paper time as a `missing_cells` / `--strict` failure.

F2. [major] `tests/test_signal2_run.py:472-496` — an existing test was deleted, not extended. The
    commit replaces `def test_tuned_cell_uses_selected_lr_and_epochs(monkeypatch):` (the only
    removed line in the test diff) with the new E2b tests, leaving the old test's body orphaned as
    the tail of `test_e2b_probe_cell_uses_the_seed_matched_probe` (after `assert rec.extra["probe"]
    == signal2.PROBE_TEXT` there follow two blank lines and then `signal2, adapter =
    _install_fakes(monkeypatch)`, `cfg = signal2.signal2_config("mantisv2", ..., "tuned", 0, "E1",
    selected_lr=3e-4, selected_epochs=3)`, ...). The tuned-arm assertions still execute, but only
    if the E2b probe assertions pass first, and any failure is misattributed to the probe test.
    Review instruction: "existing tests not weakened/deleted (only added/extended)".

F3. [minor, spec-interpretation ruling needed] ft_tabpfn seed 0 for MOMENT-large/UniShape cannot be
    produced by the plan. The Addendum says "arms head, lora, full (+ derived ft_tabpfn) for seeds
    0, 1, 2 ... Reuse existing seed-0 probe/full records where the config is identical; never rerun
    an existing ok cell" and "After E2b every arm of every model in the paper has 3 seeds." The 80
    reused E2 seed-0 `full` records carry no nested `ft_tabpfn` (verified: 91 signal2
    moment-large/unishape `full` records in `runs/runlog.jsonl`, 0 with `extra["ft_tabpfn"]` — the
    E2 `_run_full` path predates `derive_ft`), so the derived arm ends with seeds 1,2 only. Both
    spec sentences cannot hold simultaneously: deriving seed 0 requires rerunning an ok cell. Needs
    a ruling: record `missing: <reason>` for ft_tabpfn seed 0 and soften the paper's per-arm seed
    statement, or explicitly authorize rerunning the 80 seed-0 `full` cells. Does not block the
    launch of the planned recipe (the 800 planned cells are correct either way).

F4. [minor] `tests/test_signal2_run.py` — the `post=split_ft_tabpfn` wiring through `main()` is
    exercised only indirectly: `test_e2b_full_cell_derives_signal2_ft_tabpfn` calls
    `signal2.split_ft_tabpfn(rec, kind="signal2")` directly, and no dry-run/main test runs
    `--only E2b` end-to-end (the two `test_dry_run_*` tests cover the default and `--only E1b`).
    A one-scenario `main(["--dry-run", "--only", "E2b", ...])` test with the fake runner would pin
    the plan/`post`/results wiring the same way `test_dry_run_only_e1b_*` does.

No other findings. No silent recipe change found (see point 4); no scope, key/hash, gate, secret
or test-split violations found.

## Point 2 — spec conformance (Addendum 2026-11-27 — E2b) and cell-count math

- MOMENT-large and UniShape only (`MODELS_E2B = MODELS_E2`), both budgets, the 20 pilot datasets:
  `e2b_cells` iterates `loaded_e2_models(status)` x datasets x `(("fraction", 1.0), ("per_class", 5))`
  ✓.
- Arms/seeds per the addendum: `E2B_FT_ARMS = ("head", "lora", "full")` at `E2B_SEEDS = (0, 1, 2)`,
  probe at `E2B_PROBE_SEEDS = (1, 2)` ✓; `signal2_config(..., "E2b")` rejects probe seed 0, other
  models, and other arms ✓ (tested).
- Pilot cell semantics and recipe: `_run_e2b` calls `pilot_recipe(arm, len(ytr), batch_size)` with
  `batch_size = adapter.default_recipe().batch_size` and trains via `_train_and_score` with
  `lr=recipe.lr, epochs=epochs, mode=arm`, which rebuilds the identical
  `Recipe(lr, PILOT_WD, epochs, batch_size, PILOT_WARMUP, "warmup_cosine")` and calls
  `train_epochs(..., accum_steps=1, micro_batch=None)` off recovery — the same defaults the pilot's
  `_run_finetune` uses. Same lr per arm (head 1e-3, lora 5e-4, full 1e-4 = `PILOT_LR`), same epoch
  rule (`floor_epochs`), `full` nests `_run_ft_tabpfn` exactly as pilot `run_cell` does
  (`derive_ft=(arm == "full")`), diverged cells skip it as in the pilot ✓ (tests assert lr,
  epochs, classifier mode, nested/absent ft_tabpfn).
- Reuse: `e2b_cells` skips cells whose scientific identity
  `_cell_identity = (model, dataset, budget, arm, seed, heldout_frac)` has an existing **ok**
  `signal2` record of arm probe/full. Runlog check: all 80 seed-0 `full` and all 80 seed-0 `probe`
  identities for moment-large/unishape are `ok` (11 earlier `full` OOM and 2 `probe` error records
  are superseded), so exactly the 80 `full` seed-0 cells are reused and nothing else. A non-ok
  seed-0 cell is planned again (tested) ✓. Existing E2 records are never rewritten: E2b configs
  carry `experiment: "E2b"`, giving distinct config keys/hashes (`_config_key` and
  `tor.runlog.config_hash` hash the config dict; `signal2_config`'s dict shape is unchanged for
  every pre-existing experiment) ✓.
- Cell-count math (per group = model x dataset x budget; 2 x 20 x 2 = 80 groups):
  - planned before reuse: head 0,1,2 (3) + lora 0,1,2 (3) + full 0,1,2 (3) + probe 1,2 (2) = 11
    -> 80 x 11 = 880;
  - minus reused `full` seed 0 (80 ok identities) -> **800 new primary records** = head 240 +
    lora 240 + full (seeds 1,2) 160 + probe (seeds 1,2) 160 ✓;
  - derived `ft_tabpfn` split off each successfully run E2b `full` record (seeds 1,2) ->
    **160 derived records** (seed 0 derives from nothing: F3) -> **960 total** ✓.
  The claim "800 primary + 160 derived ft_tabpfn = 960 new records" is correct, contingent on all
  80 reused cells staying ok (they are) and subject to F1 for full cells recovered via
  accumulation.

## Point 3 — paper_r1 items 7, 9, 17, 21

- Item 7 (probe-gain pairing contradiction) — FIXED. One definition now feeds everything:
  `probe_gain_series` (seed-mean per side, then paired per dataset) feeds `add_statistics`'s
  `\numProbeRand{Model}{Budget}Mean/CiLo/CiHi/P` macros and `table_pretrain`'s probe row
  (`_probe_row`). The cell-level merge and the `\numProbeGain*` family are gone
  (`assert not any(name.startswith("numProbeGain") ...)`, tested) and nothing in `paper/main.tex`
  references `\numProbeGain*`; `\numProbeRand*` is kept as asked. Text and Table 3 now render the
  same number. (Stale `paper/generated/numbers.tex` and `provenance.md` still contain the old
  family until the next asset regeneration; `PAPER_EVIDENCE.md` also references it — closeout
  housekeeping, outside these commits' scope.)
- Item 9 (captions with internal experiment codes) — FIXED. `table_oracle` caption and comment now
  say "settings trained on 100% of the training pool ... never the settings trained on an inner 80%
  of it" with no E1b/E1c/E1/E2/E2b/E3 tokens; `test_table_captions_avoid_internal_experiment_codes`
  pins all six tables. (Provenance retains the codes, appropriately: it is the project record.)
- Item 17 (bibliography editorial notes) — FIXED. All `note = {...}` reviewer notes stripped from
  `paper/refs.bib`; the separate `dempster2023multirockethydra` entry is deleted and is cited
  nowhere (0 references in `main.tex`; MR-Hydra is covered by `dempster2023hydra` +
  `middlehurst2024bakeoff` as before); `ansari2024chronosbolt` keeps a plain
  `howpublished = {Model card, \url{...}}` ✓.
- Item 21 (project record `paper-assets_fix3.md` §4 inverted fig_cd rank direction) — OPEN. The
  file is untouched by both commits (`git log`: last change `d975f5a`, pre-review); §4 still lists
  the mirrored ranks. Not in these commits' file scope, but the r1 item remains to be closed by a
  prose correction/retraction of §4.

Also confirmed as asked: per-model `\numRandomProbeMinusMrhydra{Model}{Budget}` macros
(`random_mr_series`, seed-mean pairing; tested) plus the kept `...Mean`; per-budget
`\numSpearmanBestFmNTrain{Budget}P` p-value macros (tested, both budgets registered);
`tab_main` generic over `main_models(cells)` (every model with a full cell) with `--` rows for
absent arms, `missing_cells` expecting every shown (model, arm) of `main_models x MAIN_ARMS`, and
`--strict` exiting 1 while any is missing (existing `test_strict_fails_on_missing_paper_cell`
plus the new `missing_cells` assertion). `scratch` correctly moved out of `MAIN_ARMS` into the
pretraining table only.

## Point 4 — correctness details

- No silent recipe change: `tor/signal/pilot.py` touched only `_run_ft_tabpfn` (new `batch:
  int = EVAL_BATCH`, forwarded to `_embed` whose default is the same `EVAL_BATCH` — identical
  behavior for every existing caller) and `split_ft_tabpfn(rec, kind: str = "pilot")` (default
  preserves the pilot kind). `pilot.py` `run_cell`, `_run_finetune`, config shape, run ids and
  hashes are untouched; already-run cells keep their keys/hashes. In signal2, `_train_and_score`
  gained `mode: str = "full"` and `derive_ft: bool = False` with defaults preserving all existing
  callers (`_run_grid`/`_run_tuned`/`_run_full` unchanged); `adapter.load("pretrained")`,
  `Recipe(...)` fields and `train_epochs` arguments match the pilot exactly off recovery.
- OOM recovery accumulates, never alters: `extra["oom_accum"]` is metadata only; the recipe keeps
  `batch_size = adapter.default_recipe().batch_size` and `train_epochs(accum_steps=k,
  micro_batch=batch_size // k)` performs one optimizer step per logical batch. `oom_retry_cells` /
  `oom_accum_retry_cells` gained only an `arm in ARMS` filter that excludes the derived
  `ft_tabpfn` records ("not a cell of its own"); all pre-existing arms were already in `ARMS`, so
  no existing retry behavior changes. (The derived-record gap on the accum path is F1.)
- `--dry-run` for E2b: `ALL_EXPERIMENTS` includes `E2b`; `first_pass_cells(("E2b",)) == []` and
  `dependent_cells(("E2b",))` builds the plan (tested); `main()` wires `post` and the results
  append. I did not execute `--dry-run --only E2b` (it runs real training on the largest-pool
  dataset; launching it is outside this review's mandate) — plan-level behavior is covered by the
  tests above (F4 notes the missing end-to-end dry-run test).
- No test-split access: `run_cell` reads `load_train` + the pilot split files only; no `TOR_PHASE`,
  `tor.data.load_test` or split-loading change in either commit.
- No secrets: no token/credential material in the diffs or touched files.
- Tests: only added/extended — except F2. New tests are meaningful: exact E2b plan size and reuse
  (88/80 on the 2x2x2 fixture), no key collisions with E1/E2/E1b/E1c (and `dependent_cells`/
  `first_pass_cells` wiring), config validation, pilot-recipe values for head/lora/full, nested
  `ft_tabpfn` split (`{**cfg, "arm": "ft_tabpfn"}`, kind "signal2"), probe path, and for the paper:
  single probe-gain definition with table/macro agreement on a deliberately uneven-seed fixture,
  per-model random-probe-minus-MR-Hydra macros, Spearman p-values, `tab_main` head/LoRA rows for
  every present model + `missing_cells` catch, and captions free of experiment codes.

## Point 5 — tests

- Fast suite (`TOR_CACHE=/mnt5/home/hadar/tor-cache /mnt5/home/hadar/envs/tor/bin/python -m pytest
  -m "not slow and not network" -q`, run 2026-11-28): **1 failed, 303 passed, 85 deselected** in
  21m35s. The single failure is `tests/test_probes.py::test_timeout_includes_partial_progress`
  (`assert (0 >= 1)` — zero fake epochs completed before the test's 8 s timeout), matching the
  implementer's report of 303/304.
- Flake check for `test_timeout_includes_partial_progress` (the test imports only
  `tor.probes`/`tor.data`/`tor.runlog`/`probe_fakes`, none of which either commit touches):
  - standalone at HEAD, run 1: FAIL (38.9 s); run 2: FAIL (35.7 s); run 3: PASS (22.5 s) —
    same code, same directory, load average ~85–90 on the shared host;
  - parent commit `829906d` in a temp worktree: PASS (24.9 s);
  - HEAD `18b1137` in a temp worktree on the other disk: PASS (22.5 s).
  Identical code passes or fails depending on host load (child startup must finish an epoch within
  the hard-coded 8 s timeout). **Flake confirmed: yes — not a regression from these commits.**
  Temp worktrees removed afterwards; the repository working tree was never modified.

## Verdict

VERDICT: CHANGES_REQUIRED

Required changes (numbered, actionable):

1. Thread the derived-record split through the accumulation-recovery path in
   `tor/signal/signal2.py`: give `run_oom_accum` a `post` parameter (or apply
   `split_ft_tabpfn(rec, kind=KIND)` to each recovered record before `append`), mirroring
   `run_plan`, and pass `post=post` from `main()`'s `--oom-retry-accum` branch. Add a test that an
   accum-recovered `full` record yields the `arm: "ft_tabpfn"` sibling. (F1)
2. Restore `def test_tuned_cell_uses_selected_lr_and_epochs(monkeypatch):` in
   `tests/test_signal2_run.py` as its own test above the orphaned body (move the four blank-line
   boundary), so the tuned-cell assertions run unconditionally and keep their name. (F2)
3. Add a `main(["--dry-run", "--only", "E2b", ...])` test in the `test_dry_run_only_e1b_*` style
   (fake runner) asserting the planned arms/seeds and that a produced `full` record is split into
   `full` + `ft_tabpfn` results lines. (F4)
4. Obtain a Research Director ruling for F3 before the paper claims per-arm seeds: either record
   `missing: <reason>` for ft_tabpfn seed 0 of moment-large/unishape (reused E2 full records carry
   no nested result; weights not kept) and state 2 seeds for that arm in the paper, or authorize
   rerunning the 80 seed-0 `full` cells under E2b. Keep the 800+160 plan unchanged unless the
   ruling authorizes the rerun.
5. Close paper_r1 item 21 with a prose correction/retraction of
   `experiments/reviews/paper-assets_fix3.md` §4 (inverted fig_cd rank direction) so the project
   record is consistent (outside these commits' file scope; separate change).

## Round 2 (2026-11-28)

Round-2 reviewer pass, 2026-11-28 UTC. Same independent reviewer (MiMo-V2.6-Pro; different family
from the implementer, DeepSeek). Branch `phase1-pilot`. Commits verified: `64c8e22` (accum-path
`ft_tabpfn` split), `55bff36` (tests), `aad84e9` (fix3 §4 correction). Nothing outside this file
was edited; no code, no commits, no sub-agents, no GPU jobs, no asset regeneration, `TOR_PHASE`
untouched, official test splits unread. Evidence: `git show` of the three commits, the runlog
(read-only queries), `experiments/specs/phase1-signal2.md`, `HANDOFF.md`,
`experiments/logs/orchestrator.out` (implementer report), `scripts/paper/make_assets.py`,
`tor/signal/signal2_report.py`, and the fast test suite.

### Per-item findings

1. **Split on the accumulation path — code derivation CLOSED, invocation gating OPEN (see verdict).**
   `run_oom_accum` now takes `post` and expands each record before `append`/`on_append`
   (`records = post(rec) if post is not None else [rec]`), mirroring `run_plan`'s `one()`
   exactly; `main()`'s `--oom-retry-accum` branch passes `post=post`, the same
   `partial(split_ft_tabpfn, kind=KIND)` used by first pass and `--oom-retry`. Derivation is
   identical to the non-accum path: same `split_ft_tabpfn`, derived config `{**rec.config,
   "arm": "ft_tabpfn"}` where `rec.config` is the original cell config (accum recovery never
   changes the config), fresh `extra={"from_full_run_id", "accuracy"/"error"}` — the parent's
   accumulation state (`extra["oom_accum"]`, losses, recipe metadata) is never copied, so no
   leakage beyond what a fresh cell produces; the unit test pins exact equality
   (`recs[-1].extra == {"from_full_run_id": "run-4", "accuracy": 0.8}`,
   `recs[-1].config == {**cfg, "arm": "ft_tabpfn"}`). OOM attempts pass through `post` unchanged
   (`split_ft_tabpfn` returns `[rec]` for non-ok). No recipe change: `64c8e22`'s diff is only the
   `post` threading and one call-site line. Two tests pin it:
   `test_run_oom_accum_derives_ft_tabpfn_sibling` (k ladder: OOM attempt unsuffixed, ok attempt
   emits `("full","ok"), ("ft_tabpfn","ok")` in the runlog) and
   `test_main_oom_retry_accum_derives_ft_tabpfn_for_e2b_full` (through
   `main(["--oom-retry-accum", "--only", "E2b", ...])`; results lines `["full", "ft_tabpfn"]`).
   **Open:** the hook fires only when `E2B in only` (`signal2.py:983`,
   `post = partial(split_ft_tabpfn, kind=KIND) if E2B in only else None`) — identical gating on
   both paths, but the plan of record runs recovery **bare**: `HANDOFF.md` step 3 chains
   `--only E2b --timeout 7200` -> `--oom-retry-accum` -> `--timeout 21600`, and
   `experiments/reviews/oom-accum_impl.md` documents `python -m tor.signal.signal2
   --oom-retry-accum --jobs <N>` with no `--only`. Under either, `only` defaults to
   `("E1","E2","E3")`, `post is None`, and an accum-recovered E2b `full` cell again emits **no**
   `ft_tabpfn` sibling — the exact F1 recurrence the addendum forbids ("Accumulation OOM recovery
   applies; no cell may be missing"), and `oom_accum_retry_cells` is not filtered by `--only`, so
   E2b `full` cells do enter bare recovery. The nested result would exist in the recovered record's
   `extra["ft_tabpfn"]` (the in-cell derive runs on the accum path), so the loss is repairable
   post-hoc from that nested data — unlike item 4's seed-0 case — but no such tooling exists and
   the sibling would silently be absent at paper time (`missing_cells`/`--strict`).
2. **Tuned-cell test — CLOSED.** `test_tuned_cell_uses_selected_lr_and_epochs` restored standalone
   (`tests/test_signal2_run.py:484`), body byte-identical to
   `git show fad3bad^:tests/test_signal2_run.py:334-346` (mechanical `diff`: IDENTICAL), name and
   unconditional semantics as at the parent of `fad3bad`; it is no longer the tail of the E2b
   probe test.
3. **E2b dry-run test — CLOSED.** `test_dry_run_only_e2b_plans_pilot_arms_and_splits_ft_tabpfn`
   pins the plan through `main(["--dry-run", "--only", "E2b", ...])` with the fake runner (no real
   training): counts `2 x 2 x 11 - 1 = 43` planned cells (head/lora/full seeds 0-2 + probe 1-2),
   reuse of the existing ok seed-0 E2 `full` cell asserted both ways
   (`("moment-large","fraction_1.0","full",0)` excluded; the unishape counterpart included),
   `experiment == {"E2b"}` only, reused record untouched/unrerun, and the `post` wiring: 11
   planned `full` cells -> 11 `ft_tabpfn` results lines (derived set == planned-full set), the
   reused cell derives none, `len(lines) == len(seen) + len(planned_full)`.
4. **Item 4 conclusion — CLOSED (honest `missing:`); STRICT outlook confirmed pass.** The
   implementer's ITEM4 (`experiments/logs/orchestrator.out`) is factually accurate. Read-only
   runlog query, 2026-11-28: 91 E2 seed-0 `full` records for moment-large/unishape, **0** with
   nested `extra["ft_tabpfn"]`; **0** derived `ft_tabpfn` and **0** `E2b` records anywhere in
   `runs/runlog.jsonl` — no post-hoc derivation was implemented and nothing was rerun
   (`runs/runlog.jsonl` and `experiments/results.jsonl` mtimes 2026-11-27 15:56, predating all
   three commits; `git status` clean but for the orchestrator log). No weights were persisted:
   no `torch.save`/`state_dict`/`save_pretrained` anywhere in `tor/signal/`, and
   `_run_ft_tabpfn` needs the trained copy's backbone, so no recipe-exact derivation of seed-0
   `ft_tabpfn` is possible from stored artifacts — `missing: <reason>` is the only honest option
   and the 800+160 plan is unchanged. The three commits touch no record, key (`_config_key`/
   `config_hash`), config or planning code (`64c8e22` = `run_oom_accum` + call site only).
   Residual (paper time): state 2 seeds for `ft_tabpfn` on moment-large/unishape and soften
   "every arm ... 3 seeds", as the implementer flags for the fact-check. STRICT_OUTLOOK confirmed
   pass: `missing_cells` (make_assets.py:1417) checks dataset coverage per (model, arm, budget) —
   `sub = cells[(cells["arm"] == arm) & (cells["model"] == model) & (cells["budget"] == budget)]`
   then `absent = sorted(expected - set(sub["dataset"]))`, with `expected` the dataset set — seed
   counts are never examined, so a 2-seed `ft_tabpfn` arm passes; `--strict` exits 1 only while
   `missing_cells` is non-empty (`if args.strict: print("error: --strict and missing cells");
   return 1`).
5. **fix3 §4 correction — CLOSED.** `aad84e9` appends only (24 insertions, 0 deletions; single
   hunk at the end of `experiments/reviews/paper-assets_fix3.md`) a dated section
   "## Correction 2026-11-28 (§4 average ranks)" that identifies §4's lists as the mirrored
   `8 - rank` values, recomputes the true ranks read-only (k=7, N=20, CD=2.014 unchanged), and
   states §4 is left as written with the paragraph as the correction of record. The mirror
   arithmetic checks out against §4's tables (e.g. §4's RocketPFN 5.225 = 8 - 2.775;
   UniShape 2.825 = 8 - 5.175). Nothing else in the file changed.
7. **Gates — unaffected.** The three gate verdicts each filter on their own experiment tag in
   `tor/signal/signal2_report.py`: `gate_e1` takes `row["experiment"] == "E1"` rows only,
   `gate_e3` `row["experiment"] == "E3"` only, and `gate_e2` skips every row with
   `row["experiment"] != "E2" or row["arm"] not in ("tuned", "full")` — so no E2b record can
   enter any gate computation. E2b configs carry `experiment: "E2b"` inside the hashed key
   (`_config_key` excludes only `grad_ckpt`), so they can never collide with or supersede an
   E1/E2/E3 record; reuse of the seed-0 cells is read-only (skip, never rewrite). The addendum
   is exploratory and changes no gate in `phase1-signal2.md`.

### Tests (item 6)

- Fast suite (`TOR_CACHE=/mnt5/home/hadar/tor-cache /mnt5/home/hadar/envs/tor/bin/python -m pytest
  -m "not slow and not network" -q`, run 2026-11-28): **308 passed, 85 deselected** in 12m53s,
  zero failures. All changed-area tests pass, including `test_run_oom_accum_derives_ft_tabpfn_sibling`,
  `test_main_oom_retry_accum_derives_ft_tabpfn_for_e2b_full`, the restored
  `test_tuned_cell_uses_selected_lr_and_epochs`, and
  `test_dry_run_only_e2b_plans_pilot_arms_and_splits_ft_tabpfn`.
- Flake `tests/test_probes.py::test_timeout_includes_partial_progress` standalone on identical
  code: FAIL (24.7 s), FAIL (34.4 s), PASS (20.9 s); it also passed inside the full-suite run above.
  The test imports only `tor.probes`/`tor.data`/`tor.runlog`/`probe_fakes`, none of which
  `64c8e22`/`55bff36`/`aad84e9` touch. **Flake confirmed — host-load dependent, not a regression**
  (same characterization as round 1).

## Round 2 verdict

CHANGES_REQUIRED (one open item; items 2-5 closed; no existing gate or number affected).

Required changes (concrete, at most 2):

1. Make the derived-record split fire on OOM-recovery invocations regardless of `--only`: in
   `main()` use `post = partial(split_ft_tabpfn, kind=KIND)` unconditionally (the split is a
   no-op for any record without a nested `ft_tabpfn`), or pass it explicitly in the `--oom-retry`
   and `--oom-retry-accum` branches. As planned in `HANDOFF.md` step 3 and documented in
   `oom-accum_impl.md`, recovery runs bare (`--oom-retry-accum` without `--only`), where
   `E2B in only` is false and an accum-recovered E2b `full` cell again emits no `ft_tabpfn`
   sibling (F1 recurrence; addendum: "no cell may be missing"). Acceptable no-code alternative:
   require `--only E2b` on every recovery invocation in the step-3 ops prompt and workflow docs
   (`oom_accum_retry_cells` is not filtered by `--only`, so nothing else changes).
2. Pin the chosen resolution: a test running `main(["--oom-retry-accum", ...])` with default
   `only` (no `--only` flag) that asserts a recovered E2b `full` record still yields its
   `ft_tabpfn` results line.

Everything else is verified closed and launch-safe: derivation and recipe on the accum path are
identical to the non-accum path with no accumulation-state leakage (item 1's code part, pinned by
two tests), the tuned-cell test is byte-identical to its pre-`fad3bad` semantics (item 2), the E2b
dry-run test pins plan/reuse/no-training (item 3), the implementer's `missing:` conclusion for
seed-0 `ft_tabpfn` is honest with nothing rerun or touched and the `--strict` outlook is confirmed
pass (item 4), the fix3 §4 correction is a dated additive-only correction of record (item 5), and
no gate in `phase1-signal2.md` can be affected by E2b (item 7). If item 1 is resolved by the
invocation mandate rather than a code change, this reviewer's objections are cleared and the GPU
launch of the addendum recipe (`--only E2b`, then recovery strictly as
`--oom-retry-accum --only E2b [--timeout 21600]`) is safe, accum-recovered cells included.

ROUND2_VERDICT: CHANGES_REQUIRED
