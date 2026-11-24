# SDD ledger — plan: docs/superpowers/plans/2026-11-23-signal-check.md
Spec: docs/superpowers/specs/2026-11-23-signal-check-design.md
Branch: phase1-pilot. Workspace (gitignored): .superpowers/sdd/2026-11-23-signal-check. Implementers: sonnet; reviewers: sonnet; load-bearing/final: opus.
Common rules: docs/phase0/sdd/implementer-common.md + path overrides in docs/phase0/sdd/task-15-brief.md; constraints docs/phase0/sdd/constraints.md.

## Pre-flight scan
| Pair / task | Finding |
|---|---|
| T1→T4 | train_epochs(seed=) used by run_cell: ok |
| T2→T4 | split files splits/signal/*.json consumed by run_cell: ok |
| T3→T4 | apply_init_control(model.backbone, kind, seed); MantisClassifier.backbone verified in tor/models/mantis.py:63 |
| T4 | RocketPFNArm signature (make_classifier, n_groups, kernels_per_group, threads, seed) verified; _make_classifier uses module SEED for TabPFN random_state (TabPFN randomness not per-seed) |
| T4 | isolated_runner(timeout_s, device, threads, run_cfg, kind) verified in tor/probes/memtime.py |
| T5 | consumes only records: ok |

## Rulings
- Ruling: ledger kept in committed docs/phase1/sdd/progress.md (like Phase 0) instead of only the gitignored workspace — survives machine moves — cost: none.
- Ruling: TabPFN's own random_state stays the module constant SEED (only Rocket kernels vary by seed) — avoids changing tabpfn_arms for a reference arm — cost if wrong: RocketPFN seed spread slightly understated; disclosed in the verdict report.
- Ruling: meanvar arm added after the novelty check (user approved 2026-11-23).

## Progress
- Task 1: dispatched (BASE 2f8577d)
- Ruling (user, 2026-11-23): all implementation subagents run on Sonnet 5.5 (Agent model alias "sonnet" = claude-sonnet-5-5, the current Sonnet).
- Task 1: implementer DONE_WITH_CONCERNS 72bc2bb (149 passed; runlog kind list gained 'signal'; toy-model init seeded in test). Review dispatched.
- Task 1 review: Approved.
- Task 1: minor (deferred): seed-order test asserts only inequality; no seed=None/amp test; torch.manual_seed is global (note for T4 run_cell).
- Task 1: complete (commits d1c059a..72bc2bb, review clean)
- Task 2: dispatched (BASE 7febc4c)
- Task 2: implementer DONE_WITH_CONCERNS f846daf (datasets: Car, TwoPatterns, DistalPhalanxOutlineAgeGroup, ElectricDevices, Lightning2, SemgHandGenderCh2; 'univariate' read as channels==1; no RED captured). Controller ran full fast suite: 154 passed. Review dispatched.
- Task 2 review: Approved (reviewer re-derived dataset order and two splits independently; channels==1 filter is a no-op on the eligible list).
- Task 2: minor (deferred): no RED captured; no CLI/JSON-schema test; local pandas imports; redundant RULE_TEXT wording.
- Task 2: complete (commits 7febc4c..f846daf, review clean)
- Task 3: dispatched (BASE 9e6db5d)
- Task 3: implementer DONE 299cd67 (RED captured; 10 fast + 1 slow pass; 164 passed). Review (opus, load-bearing) dispatched.
- Task 3 review (opus): Approved. Reviewer check on real MantisV2 backbone: every control changes all 4,188,672 elements (0 tensors unchanged); no learned positional params; scalar_encoders (1,32) rank-1 under spectrum (norm kept only).
- Task 3: minor (deferred): meanvar computes in float32; slow test asserts any() not all() changed; meanvar change-assert only for >=1000-element tensors. Disclosure for the methods: a constant tensor passes unchanged through meanvar/shuffle (not the case for MantisV2).
- Task 3: complete (commits 9e6db5d..299cd67, review clean)
- Task 4: dispatched (BASE b17111f)
- Task 4: implementer DONE_WITH_CONCERNS 7be378d (170 passed; class-limit status not_run treated as done; probe LR on support rows — controller: correct, same labels as other arms; default --timeout 7200 implementer's choice, check vs dry run). Review (opus) dispatched.
- Task 4 review (opus): Approved; no leakage; wiring, seeds, lease, resume, accuracy verified.
- Ruling (T4, before any score): support draw index = seed (draws 0,1,2) instead of draw 0 for all seeds — with a fixed draw the seed spread omits support-sampling variance, understating noise and biasing S1/S2 toward "holds" — arms stay paired within a seed — cost if wrong: none for 100% budget (identical); slightly noisier 5/class estimates. Spec/plan text updated.
- Task 4: minor (deferred): probe embeds support rows only (intended: same labels as other arms; spec note added); resume test covers only ok/timeout; no success-path tests for spectrum/shuffle/rocketpfn/mr_hydra or diverged branch.
- Task 4: fix round 1/5 sent (support draw = seed).
- Task 4: fix round 1/5 (1 addressed, 0 open; 8ae59d7..5936c55; 171 passed). Scoped re-review dispatched.
- Task 5: dispatched (BASE 5936c55)
- Task 4 fix re-review: Approved (reviewer verified by reading that the test fails without the fix; a temporary revert to run it was denied by the classifier and not retried).
- Task 4: complete (commits b17111f..5936c55, review clean)
- Task 5: implementer DONE_WITH_CONCERNS 6d0f203 (178 passed; budget key opaque — run.py uses its own budget_key 'per_class_5', consistent; S3 = signed mean gap / mean pooled SD). Review (opus) dispatched.
- Task 5 review (opus): Needs fixes — no rule-boundary tests (wins 3/4, gap == 2*spread, S2 count 2/3); duplicate/retried records resolved silently (last wins) and superseded failures inflate excluded counts. Minors sent too. Fix round 1/5 sent.
- Task 5: fix round 1/5 (2 Important + minors addressed; 6d0f203..45fdf36; 183 passed). Scoped re-review dispatched.
- Task 5 re-review (opus): Approved.
- Task 5: minor (parked): ok-with-accuracy-None records labelled "ok" in the excluded breakdown (better "ok_no_accuracy").
- Task 5: complete (commits 5936c55..45fdf36, review clean). All 5 implementation tasks complete; Task 6 (dry run, launch, verdict) is controller work.
- Ruling (user-approved 2026-11-23, before any score read): a cell that times out at 7200 s is retried once with --timeout 21600; no dataset swap; still timed out = reported missing with denominators. Full run launched (nohup): pass 1 --timeout 7200, pass 2 --timeout 21600.

## Phase 1 pilot
- Plan: docs/superpowers/plans/2026-11-24-phase1-pilot.md; spec: experiments/specs/phase1-pilot.md. Implementers/reviewers via opencode (CLAUDE.md §1-2).
- Task 1: complete (commits 49f4808..a0e0b3a, review experiments/reviews/phase1-pilot_r1.md APPROVE, 190/190 fast tests)
- Task 2: complete (commits 63b0bd2..25df988, review experiments/reviews/phase1-pilot_r2.md APPROVE; 1 minor (RULE_TEXT) fixed in Task 3 step 0); 20 datasets, signal splits identical.
- Task 3: complete (commits 728b2a1..0a4712c, review experiments/reviews/phase1-pilot_r3.md APPROVE; 1 minor (grad_ckpt retry emitting full+ft_tabpfn untested) carried into Task 4).
- Task 4: complete (commits a269626..ecd263a; review r4 CHANGES_REQUIRED (1 major: oom retry made ft_tabpfn a cell), fixed in ecd263a, scoped re-review r5 APPROVE; 208/208 fast tests). Full run 2040 cells, dry run 34.
- Task 5: complete (commits c6765bb..744f3ca; review r6 CHANGES_REQUIRED (2 major: retry count, ft_tabpfn cost double count), fixed 744f3ca, re-review r7 APPROVE).
- Final review: r1 CHANGES_REQUIRED (blocker: configs without mode crash isolated_runner failure paths; signal runner also affected), fixed 4a48f83, r2 APPROVE; 219/219 fast tests.
