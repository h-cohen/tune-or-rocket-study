# Signal Check (Phase 1a) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fine-tune mantisv2 from five initialisations (pretrained, random, Mean/Var,
spectrum-matched, shuffled), plus three reference arms, on 6 UCR datasets. Score accuracy on a held-out 30% of each
TRAIN split, and compute the S1/S2/S3 verdict.

**Architecture:** A new package `tor/signal/`:
- `split.py`: dataset choice and the 70/30 held-out split;
- `init_control.py`: the three control initialisations;
- `run.py`: one cell = dataset × budget × arm × seed, executed by the existing `isolated_runner`
  and written as a `RunRecord` with `kind="signal"`;
- `verdict.py`: the decision rules over those records.

`tor/train.py` gains seeding.

**Tech Stack:** Python 3.11, torch 2.14.1+cu126, numpy, scikit-learn, aeon 1.6.0, tabpfn 10.2.0
(local v2.5). Existing harness: `tor.runlog`, `tor.cost`, `tor.gpu`, `tor.probes.memtime.isolated_runner`.

**Spec:** `docs/superpowers/specs/2026-11-23-signal-check-design.md` (read it first).

## Global Constraints
- Never read an official test split. `tor.data.load_test` is never imported by `tor/signal/`. `TOR_PHASE` stays "0".
- Records: `kind="signal"`, statuses `ok` / `oom` / `diverged` / `error` / `not_run: <reason>`; every number in the verdict comes from records.
- Model `mantisv2` only; recipe = `MantisV2Adapter().default_recipe()` (lr 2e-4, wd 0.05, 500 epochs, batch 128, warmup_frac 0.02), last epoch, no early stopping.
- Budgets `("per_class", 5)` with draw index = seed and `("fraction", 1.0)`; seeds `(0, 1, 2)`; held-out fraction 0.3; 6 datasets.
- Dataset eligibility: archive UCR, equal_length, not missing, length ≥ 16, 2 ≤ classes ≤ 10, every class ≥ 8 series in the 70% pool, name ≠ ShapeletSim.
- Arms: `pretrained`, `random`, `meanvar`, `spectrum`, `shuffle` (full fine-tuning) and `probe`, `rocketpfn`, `mr_hydra`.
- Decision rules exactly as in the spec "Decision rules" bullet. Seed spread = pooled SD over seeds of the two arms compared.
- Compute cap via `TOR_MAX_GPUS` / `TOR_MAX_CORES` (Geoffrey: 6 / 36). One GPU per run, through `tor.gpu.acquire_gpu`.
- Commits: author Hadar Cohen <hal.nls@gmail.com>, plain messages, no trailers.
- Env: `/mnt5/home/hadar/envs/tor/bin/python`, `TOR_CACHE=/mnt5/home/hadar/tor-cache`; fast tests `-m "not slow and not network"`.

## Review Focus
1. A class with exactly 8 pool members after the 70/30 split, or a class that ends up with 0 held-out members: the split must keep ≥ 1 held-out member per class, or reject the dataset. Test in Task 2.
2. The control init must leave the head untouched and must equal the same head as the `pretrained` arm for the same seed. Test in Task 3.
3. A 1-D parameter, a ≥ 3-D conv weight, a tied or shared parameter, and a buffer (rope tables): only parameters are changed, buffers never. Each parameter is changed once even if shared. Test in Task 3.
4. Rerunning the driver after a crash: done cells are skipped, timed-out ones retried, and no duplicate verdict input. Test in Task 4.
5. The verdict when an arm has missing seeds or a `not_run` dataset (e.g. >10 classes for TabPFN): the dataset is excluded from that rule's count and the denominator is printed, never silently treated as a loss. Test in Task 5.

---

### Task 1: Seeded training loop and signal-phase rule

**Files:**
- Modify: `tor/train.py` (`train_epochs`)
- Modify: `CLAUDE.md` (Binding integrity rules: one line), `docs/phase0/sdd/constraints.md` (one line)
- Modify: `tor/runlog.py` only if it validates `kind` against a fixed list: add `"signal"`
- Test: `tests/test_train.py`

**Interfaces:**
- Produces: `train_epochs(model, X, y, recipe, epochs, device, amp=True, on_epoch=None, seed: int | None = None) -> TrainResult`. When `seed` is set, `torch.manual_seed(seed)` runs before training, and the per-epoch permutation uses a `torch.Generator` seeded with `seed`, created on the CPU with indices moved to the device. `seed=None` keeps today's behaviour.

- [ ] **Step 1: failing tests** `test_train_seed_reproducible` (two runs of a tiny MLP with `seed=3` on CPU give identical `losses`) and `test_train_seed_changes_order` (`seed=3` vs `seed=4` give different `losses`).
- [ ] **Step 2: run** `pytest tests/test_train.py -k seed -v`; expect FAIL (unexpected keyword `seed`).
- [ ] **Step 3: implement** the `seed` parameter as above.
- [ ] **Step 4: run** the tests; expect PASS. Then run the full fast suite; expect all pass.
- [ ] **Step 5: docs.** Add to CLAUDE.md integrity rules and to constraints.md, verbatim: "Signal phase (Phase 1a): accuracy only on a held-out 30% of the TRAIN split; records kind=signal; exploratory pilot data, never confirmatory; official test splits stay unread."
- [ ] **Step 6: commit** "Seeded train_epochs; signal-phase integrity rule".

### Task 2: Dataset choice and held-out split

**Files:**
- Create: `tor/signal/__init__.py`, `tor/signal/split.py`
- Create (by running the CLI): `splits/signal/datasets.json`, `splits/signal/<dataset>.json`
- Test: `tests/test_signal_split.py`

**Interfaces:**
- Consumes: `tor.data.load_metadata()`, `tor.data.load_train(name)`, `tor.splits.support_draw`.
- Produces:
  - `holdout_split(y: np.ndarray, dataset: str, frac: float = 0.3) -> tuple[np.ndarray, np.ndarray]`: sorted (pool_idx, heldout_idx). Stratified per class, in sorted label order. Per class, `n_held = max(1, round(frac * n_class))`, using an rng seeded from `int.from_bytes(sha256(f"{dataset}|signal-holdout|{frac}".encode()).digest()[:8], "big")`. Raises `ValueError` if a class has < 2 members.
  - `eligible(meta) -> list[str]`: names passing the metadata rules, sorted.
  - `choose_datasets(meta, n: int = 6, loader=load_train) -> list[str]`. Order `eligible(meta)` by `sha256(f"{name}|signal-check|v1")` ascending. Walk that order and accept a name when every class has ≥ 8 members in its pool. Stop at n.
  - `CLI python -m tor.signal.split --write` writes `datasets.json` (the list, the rule text and the candidates rejected with reasons) and one json per dataset (`pool`, `heldout` index lists, `n_train`, the class counts).

- [ ] **Step 1: failing tests:**
  - `test_holdout_stratified_and_disjoint`: union = all indices, no overlap, each class has ≥ 1 held out;
  - `test_holdout_deterministic`;
  - `test_holdout_rejects_singleton_class`;
  - `test_eligible_rules` (fixture metadata with one row failing each rule, ShapeletSim excluded);
  - `test_choose_skips_small_pool` (a fake loader where the first candidate has a class with 7 pool members).
- [ ] **Step 2: run** `pytest tests/test_signal_split.py -v`; expect FAIL (module not found).
- [ ] **Step 3: implement** `split.py` per Interfaces.
- [ ] **Step 4: run** the tests; expect PASS.
- [ ] **Step 5: run the CLI** with `TOR_CACHE` set (this downloads TRAIN splits only). Check that `datasets.json` lists 6 names. Commit the `splits/signal/` files.
- [ ] **Step 6: commit** "Signal check: dataset choice and held-out split".

### Task 3: Control initialisations

**Files:**
- Create: `tor/signal/init_control.py`
- Test: `tests/test_init_control.py`

**Interfaces:**
- Produces: `apply_init_control(module: torch.nn.Module, kind: Literal["meanvar", "spectrum", "shuffle"], seed: int) -> dict`. It changes `module.named_parameters()` in place, deduplicated by tensor identity, and never touches buffers. It returns `{"n_tensors": int, "n_matrices": int}`.
  - `meanvar` (Transfusion, Raghu et al. 2019, arXiv 1902.07208): every parameter is replaced by iid Normal(mean(p), std(p)) draws (std with unbiased=False; a tensor of one element is left unchanged).
  - `shuffle`: every parameter gets `p.view(-1)[perm]` with a seeded `torch.Generator`.
  - `spectrum`: a tensor with ndim ≥ 2 is reshaped to `(shape[0], -1)`; take its SVD and draw Haar-random U_r (m×k) and V_r (n×k) as QR of Gaussian matrices with sign correction. k = min(m, n). Set `W' = U_r diag(S) V_rᵀ`, reshape back and keep the dtype. A tensor with ndim < 2 is permuted as in `shuffle`.
  - Generator order: iterate parameters in `named_parameters()` order with one generator per call, seeded with `seed`.
- In `run.py` (Task 4) the control is applied to `model.backbone` of `MantisClassifier` only, after `adapter.classifier(n_classes, "full", 1, 512, seed=seed)`.

- [ ] **Step 1: failing tests** on a small module (Linear 6→4, Conv1d 2→3 k=5, LayerNorm 4, a registered buffer, and one parameter shared by two submodules):
  - `test_meanvar_matches_moments` (per tensor, mean and std of the new values are within 5% of the original for tensors with ≥ 1000 elements; the tensor changed);
  - `test_shuffle_preserves_multiset` (sorted values equal per tensor; the tensor changed);
  - `test_spectrum_preserves_singular_values` (`torch.linalg.svdvals` equal within 1e-5 relative, Frobenius norm equal, the matrix changed);
  - `test_buffers_untouched`;
  - `test_shared_param_changed_once` (the multiset is still preserved);
  - `test_deterministic_by_seed`, and seed 0 vs 1 differ;
  - `test_head_identical_to_pretrained_arm`: with the real `MantisV2Adapter`, marked `slow`; `classifier(..., "full", seed=0)` twice, the control applied to the second one's backbone; heads are equal and backbones differ.
- [ ] **Step 2: run** `pytest tests/test_init_control.py -v -m "not slow"`; expect FAIL.
- [ ] **Step 3: implement** per Interfaces.
- [ ] **Step 4: run** the fast tests; expect PASS. Run the slow test once: `pytest tests/test_init_control.py -m slow -v`; expect PASS (CPU; weights are cached).
- [ ] **Step 5: commit** "Signal check: Mean/Var, spectrum-matched and shuffled control initialisations".

### Task 4: Cell runner and driver

**Files:**
- Create: `tor/signal/run.py`
- Test: `tests/test_signal_run.py`

**Interfaces:**
- Consumes: Task 1 `train_epochs(..., seed=)`, Task 2 split files, Task 3 `apply_init_control`, `tor.baselines.mr_hydra(threads)` (pass `random_state=seed` to `MRHydraFeatures`), `tor.tabpfn_arms.RocketPFNArm(make_classifier, seed=seed, threads=...)` with `tor.tabpfn_arms._make_classifier("rocketpfn", hosted=False, device, threads)`, `tor.cost.measure`, `tor.runlog.new_record/append/read_all`, and `tor.probes.memtime.isolated_runner(timeout_s, threads=, run_cfg=, kind="signal")`.
- Produces:
  - `ARMS = ("pretrained", "random", "meanvar", "spectrum", "shuffle", "probe", "rocketpfn", "mr_hydra")`, `BUDGETS = (("per_class", 5), ("fraction", 1.0))`, `SEEDS = (0, 1, 2)`.
  - `signal_config(dataset, budget, arm, seed) -> dict` with keys `model="mantisv2"`, `dataset`, `budget` (`budget_key`), `arm`, `seed`, `epochs`, `heldout_frac=0.3`. The config_hash of this dict is the resume key.
  - `run_cell(cfg, device, gpu_index=None, progress=None) -> RunRecord`:
    - Training rows = `pool[support_draw(y[pool], budget, 0, dataset)]`. Held-out rows are scored.
    - The `extra` field holds `accuracy`, `n_train`, `n_heldout`, `losses` (FT arms) and `n_classes`, plus `not_run: tabpfn class limit` when RocketPFN gets more than 10 classes.
    - FT arms:
      - `pretrained`: `classifier(n, "full", 1, 512, seed=seed)`;
      - `random`: mode `"scratch"`;
      - `meanvar` / `spectrum` / `shuffle`: `"full"`, then `apply_init_control(model.backbone, kind, seed)`.

      Each is trained with `train_epochs(..., seed=seed)` and predicted in eval mode in batches of 256.
    - `probe`: `adapter.embed` on pool and held-out, StandardScaler + `LogisticRegression(max_iter=1000, random_state=seed)`.
  - CLI: `python -m tor.signal.run [--dry-run] [--jobs N] [--timeout S] [--runlog PATH]`.
    - `--dry-run` runs dataset 0, seed 0, every arm, both budgets.
    - It skips cells with an ok/oom/diverged record of the same hash, and prints a `Counter` of statuses.
    - Jobs are clamped to `[1, settings.max_gpus]`, with child threads `settings.max_cores // jobs`.
    - CPU arms (`mr_hydra`) also go through the runner; they hold a GPU lease only if `device is None`, so pass `device="cpu"` for them.

- [ ] **Step 1: failing tests**, with a fake adapter and fake data via monkeypatch; no GPU, no downloads:
  - `test_cell_record_fields` (kind `signal`, `accuracy` in [0, 1], `n_heldout` = len(heldout));
  - `test_trains_only_on_pool_rows` (a spy on `train_epochs` sees no held-out index);
  - `test_never_imports_load_test` (`"load_test" not in` the source of `tor/signal/*.py`, and `tor.data.load_test` monkeypatched to raise);
  - `test_resume_skips_done_and_retries_timeout`;
  - `test_rocketpfn_class_limit_not_run`.
- [ ] **Step 2: run**; expect FAIL.
- [ ] **Step 3: implement.**
- [ ] **Step 4: run** the tests and the full fast suite; expect PASS.
- [ ] **Step 5: commit** "Signal check: cell runner and resumable driver".

### Task 5: Verdict

**Files:**
- Create: `tor/signal/verdict.py`
- Test: `tests/test_signal_verdict.py`

**Interfaces:**
- Consumes: `kind="signal"` ok records from the run log.
- Produces:
  - `verdict(records) -> dict` with keys `S1`, `S2` (each `{"holds": bool, "per_budget": {...}, "n_datasets": int}`) and `S3` (a table of effect ÷ seed spread per pair and budget), plus `pairs` (per dataset × budget × arm: mean, sd, and n_seeds).
  - `CLI python -m tor.signal.verdict --out reports/signal/verdict.md` writes the rules verbatim, the per-dataset table, the counts with denominators, and the verdict line from the spec. Every number comes from the records.
- Rules (from the spec):
  - S1 per budget: `wins = #datasets with mean(pretrained) > mean(random)`; `gap = mean over datasets of (mean(pretrained) − mean(random))`; `spread = mean over datasets of pooled_sd(pretrained, random)`, where `pooled_sd = sqrt((var_a + var_b) / 2)` with ddof=1. S1 holds if any budget has `wins >= 4` and `gap > 2 * spread`.
  - S2: for each control in (`meanvar`, `spectrum`, `shuffle`) and each end in (`pretrained`, `random`), count the datasets where `|mean(control) − mean(end)| > 2 * pooled_sd(control, end)`. S2 holds if any count ≥ 3 at any budget.
  - The "4" and "3" thresholds are fixed. A dataset missing either arm (fewer than 2 seeds, or `not_run`) is excluded and the denominator printed. When fewer than 6 datasets remain, the report prints the thresholds as fixed (4 and 3) next to the reduced denominator.

- [ ] **Step 1: failing tests** with hand-built records:
  - `test_s1_holds` (pretrained above random by 0.10 on 5 of 6 datasets with sd 0.01);
  - `test_s1_fails_on_noise` (gap 0.01, sd 0.05);
  - `test_s2_degenerate` (controls equal to both ends within noise);
  - `test_missing_seed_excluded_with_denominator`;
  - `test_report_numbers_from_records` (every number in the markdown appears in the records or is computed from them).
- [ ] **Step 2: run**; expect FAIL.
- [ ] **Step 3: implement.**
- [ ] **Step 4: run** the tests and the full fast suite; expect PASS.
- [ ] **Step 5: commit** "Signal check: S1/S2/S3 verdict".

### Task 6 (controller, not an implementer): dry run, launch, verdict
- [ ] Run `python -m tor.signal.run --dry-run --jobs 6` with `TOR_MAX_GPUS=6 TOR_MAX_CORES=36`, under `nohup`. Commit the run log. Report the measured wall time per arm to the user, and the cell count of the full run (6 datasets × 2 budgets × 8 arms × 3 seeds = 288 cells) before launching.
- [ ] Full run with `nohup`. Commit the run log after it finishes or after each restart.
- [ ] `python -m tor.signal.verdict --out reports/signal/verdict.md`. Read it end to end, commit it, and bring the verdict to the user together with S4 (`docs/phase1/novelty-init-control.md`).
