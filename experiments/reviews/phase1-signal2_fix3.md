# signal2 fix round 3 — exact OOM accumulation recovery

Date: 2026-11-26. Fixer: opencode-go/glm-5.3 (branch `phase1-pilot`).
Input: all four findings of `experiments/reviews/phase1-signal2_r3.md` (VERDICT:
CHANGES_REQUIRED). Commits a55e6df (`--oom-retry-accum`) and 50580d1 (E1b) are the code
under review. No GPU job was launched; all verification ran on CPU.

## Finding 1 (major): chunked backward was not the full-batch gradient

The old `_batch_backward` ran the WHOLE model per micro-batch, so UniShape's trainable
head — `BatchNorm1d(256)` in train mode — normalized with per-micro-batch statistics and
updated its running stats k times per logical batch. The claimed gradient equality was
false. Replaced, not patched:

**New mechanism (`tor/train.py`)** — `train_epochs` keeps the logical batch
`recipe.batch_size`, one optimizer step and the lr schedule. `_batch_backward` takes the
historical single-shot path whenever `micro >= len(X)` (bit-identical to the trainer before
accumulation existed; defaults reproduce it exactly) and otherwise runs `_split_backward`:
the model's `accum_stages()` split is applied `micro` rows at a time — per-row stages run
per micro-batch and their outputs are concatenated into one full-batch tensor, batch-coupled
stages (marked `chunkable=False`) and the loss always see the WHOLE logical batch, and a
single backward follows. The recovered step therefore has the full-batch BN mean/var, ONE
BN running-stat update, the full-batch mean loss and one optimizer step: exactly the
original recipe, up to float round-off. Models that expose no `accum_stages()` split are
rejected with a clear `ValueError` instead of being trained with a changed recipe.

**Adapters** — `accum_stages()` added to all four signal2 families:
- mantis / moment / chronos: `(per-row backbone, full-batch head)`.
- unishape: `(per-row token embedding [chunked], pre-transformer stage [full-batch],
  per-row transformer [chunked], head [full-batch])`. The memory-heavy attention (the
  3.5 GiB dots+softmax allocation that OOMs the 10.57 GiB RTX 2080 Ti at batch 512,
  verified from the OOM records) is in the chunked transformer; the model's only real
  BatchNorm1d is the head. Fact checked while implementing: their `InceptionModule.bn`
  is `BN1d = nn.InstanceNorm1d` (networks.py:8) — per-row, no batch statistics — so the
  pre-transformer stage is kept full-batch only to keep its dropout draw equal to the
  full-batch recipe's, not for BN. The staged path re-implements `_Backbone.forward` with
  the same ops in the same order; `test_unishape_accum_stages_compose_to_the_fused_forward`
  asserts `torch.equal` against the fused forward, and the slow contract test asserts
  composition equality for every adapter and mode (incl. LoRA, where the stage callables
  pass through the peft wrapper).

**The PI-required test** — `tests/test_train.py::
test_recovered_step_gradients_and_bn_running_stats_equal_full_batch` (parametrized over
micro=4,5,7, uneven tails included): on a tiny CPU model with BatchNorm in the head, the
recovered step's parameter gradients and BN running mean/var equal the full-batch step's
(max abs diff < 1e-5). A second CPU test covers BatchNorm in a MIDDLE stage (marked
full-batch) — generic regression for any future adapter whose backbone really has
BatchNorm. On the real UniShape model (slow, CPU): the chunked step's gradients (<1e-4)
and head BN running stats (<1e-5) match the full-batch step's with all Dropout modules
eval'd to make the two steps comparable.

**Disclosed deviation (not a recipe change, disclosed per record)** — dropout inside
CHUNKED stages (UniShape transformer/positional dropout; T5/Mantis attention dropout) is
redrawn per chunk: same sites, same rates, a different stochastic realization than the
hypothetical full-batch run. No mechanism can chunk those stages on CUDA and reproduce the
full-batch mask draws (Philox offsets are per launch), so this is the irreducible residue
of micro-batching; every batch-coupled quantity — all BatchNorm statistics, the head's
dropout draw, UniShape's `drop_token` draw (the pre-transformer stage stays whole) — is
exact. Recorded in `extra.oom_accum.note` on every recovery record and in the signal2
summary report. No arm currently fails the exactness requirement; if a future adapter
exposes no split, its recovery fails with a clear error naming the model.

**Docstrings/docs** — the false "equals the gradient of the full-batch mean loss" claim is
gone from `tor/train.py` (both docstrings now describe the exact split semantics and the
dropout caveat); `oom-accum_impl.md` gained an "r3 correction" section describing the
replacement; the signal2 report gained a disclosure line.

## Finding 2 (minor): probe/probe_random provenance was inaccurate

Fixed. `run_cell`'s early record now claims only `{"k": k}`; each arm writes its accurate
fields once known: training arms in `_train_and_score` (`k, batch_size, micro_batch,
eval_batch, grad_ckpt <as actually built>, method="stage_split", note=<dropout caveat>`);
the probe arm records `{"k", "eval_batch", "grad_ckpt": false}` (it now records its shrunk
eval batch, which it omitted before); `probe_random` records the same shape instead of
claiming `grad_ckpt: True` although it builds no module.

## Finding 3 (minor): recovery config hash superseded nothing

Fixed. `oom_accum_retry_cells` now recovers with the cell's ORIGINAL config — the
earliest record of the cell that ran without checkpointing (a lone checkpointed record is
used if no plain one exists) — instead of the latest record's (the grad-ckpt retry's
`grad_ckpt: True`) config. The recovery record's `config_hash` therefore equals the
original cell's hash and its result supersedes the original OOM record in the report's
per-config dedup. `test_oom_accum_retry_cells_only_latest_oom` updated, and a new
end-to-end test (`test_oom_accum_retry_supersedes_the_original_oom_cell_in_report_dedup`)
checks the report's failure counts before/after a recovery. The checkpointed retry record
remains its own report cell by pre-existing design (the first `--oom-retry` pass
deliberately writes `grad_ckpt: True` configs; `_latest_valid` prefers plain records).

## Finding 4 (minor): grad_ckpt forced for models without support

Fixed. `_train_and_score` computes `ckpt = cfg["grad_ckpt"] or (oom_accum is not None and
adapter.supports_grad_ckpt)`, so an OOM mantisv2 cell recovers by chunking only instead of
erroring in `base.py::_check_mode`, and its record says `grad_ckpt: false`. The
`--oom-retry-accum` help text and the `run_cell`/`_train_and_score` docstrings were
updated to match.

## Verification

- Fast suite `TOR_CACHE=... python -m pytest -m "not slow and not network" -q`:
  **281 passed / 281** (85 deselected), 0 failures, including all new/updated tests.
- Slow, CPU-only, offline (no GPU jobs, per the task constraints):
  `tests/models/test_unishape.py` 13/13 (incl. the two new split/BN regressions);
  `tests/models/test_contract.py -k "mantis or moment or chronos or unishape"` 9/9 —
  every signal2 adapter's `accum_stages()` composes to its plain forward (incl. LoRA,
  where the stage callables pass through the peft wrapper).
- Behaviour unchanged outside the recovery: defaults (accum off) take the historical
  code path bit-for-bit; pilot/signal/phase-0 paths that never pass `accum_steps` are
  untouched.

## Not done / notes for the PI

- No recovery run was launched (out of scope): the 12 unresolved UniShape OOM cells remain
  `oom` in the runlog until the PI dispatches `--oom-retry-accum` on an idle GPU. Expect
  the k escalation to matter for HandOutlines (batch 512, ~677 tokens): k=2 already cuts
  the 3.5 GiB attention allocation to ~1.9 GiB; k=4/8 cut further. The per_class_5
  HandOutlines full cell OOMs in EVAL scoring (fragmentation at eval batch 256), which the
  recovery's shrunk eval batch addresses.
- Environmental note: intermediate full-suite runs on this heavily loaded host (load
  average ~100 on 40 cores) each flaked exactly one wall-clock-sensitive test
  (`test_pilot_recipe` accelerator-metadata once, `test_probes::
  test_timeout_includes_partial_progress` once — a fake child sleeping 1 s per batch
  racing an 8 s parent timeout; passed standalone repeatedly with and without this diff,
  and the base code also passed under the same load). The final clean 281/281 run above
  was completed when the load dipped; none of these flakes involves code touched by this
  fix, and the exercised path is op-identical to the base.
