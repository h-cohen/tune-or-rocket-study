# Phase 1 Pilot Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run 3 FMs × 6 arms + 2 model-free references × 2 budgets × 3 seeds on ~20 UCR datasets, scored on the held-out 30% of TRAIN, and report spreads and cost for the preregistration.

**Architecture:** Extend `tor/signal/` (approach 1). A new `tor/signal/pilot.py` holds the pilot cell runner and driver, reusing `run.py` helpers (`_load_split`-style loading, `_predict`, `_embed`, RocketPFN/MR-Hydra code, `run_plan`). `tor/train.py` gains a warmup-cosine schedule; a pure `pilot_recipe` sets lr and epochs. `tor/signal/pilot_report.py` writes the summary from the run log.

**Tech Stack:** Python 3.11, PyTorch, peft, sklearn, TabPFN v2.5 local; pytest.

**Spec:** `docs/superpowers/specs/2026-11-24-phase1-pilot-design.md`

## Global Constraints

- Records are `kind="pilot"`; exploratory; never confirmatory.
- Never read an official test split; `TOR_PHASE` stays "0"; only `tor.data.load_train` is used.
- Never invent or estimate a number; every report number comes from `runs/runlog.jsonl`; a missing value prints as `missing: <reason>`.
- Models: `mantisv2`, `moment-base`, `chronos-bolt-base`. Arms per model: `head`, `lora`, `full`, `scratch`, `probe`, `ft_tabpfn`. Model-free: `rocketpfn`, `mr_hydra` (config `model` = `"none"`).
- Budgets `("per_class", 5)` and `("fraction", 1.0)`, keys `per_class_5` / `fraction_1.0`; seeds 0, 1, 2; support draw index = seed.
- Recipe (all models): AdamW, weight decay 0.01, linear warmup over first 10% of steps then cosine to 0; lr `head` 1e-3, `lora` 5e-4, `full`/`scratch` 1e-4; epochs = min(100, max(10, ceil(500 / steps_per_epoch))); batch size = adapter default; last epoch kept.
- Signal code paths and signal records stay unchanged (`Recipe` default schedule keeps old behaviour).
- Timeout 7200 s per cell, retry pass at 21600 s; OOM retried once with `grad_ckpt=True`.
- Geoffrey: `TOR_MAX_GPUS=6 TOR_MAX_CORES=36`, one GPU per run, nohup launch.
- Commits plain: author Hadar Cohen, no Co-Authored-By / Claude-Session lines.
- Implementer subagents on model `sonnet`.

## Review Focus

1. A 5-per-class support set smaller than one batch (e.g. 10 rows, batch 128): steps_per_epoch = 1, epochs = 100, scheduler reaches lr 0 at the last step without ZeroDivision. Test in Task 1.
2. `fraction_1.0` on the largest pool (ElectricDevices, 6249 rows): epochs = 10, not 1. Test in Task 1.
3. An OOM `full` cell: no `ft_tabpfn` record is emitted as ok; the retry with `grad_ckpt=True` produces both. Test in Task 3.
4. Report de-duplication: an oom record followed by an ok grad_ckpt record for the same key counts as one ok cell, with grad_ckpt noted. Test in Task 5.
5. A held-out set whose class order differs from the support set's (5 per class drawn): predictions mapped via the same `np.searchsorted(classes, y)` indices as the signal runner. Test in Task 3.

---

### Task 1: Warmup-cosine schedule and pilot recipe

**Files:**
- Modify: `tor/models/base.py` (`Recipe`), `tor/train.py`
- Create: `tor/signal/recipe.py`
- Test: `tests/test_pilot_recipe.py`

**Interfaces:**
- Produces: `Recipe.schedule: str = "constant"` (also accepts `"warmup_cosine"`); `pilot_recipe(mode: str, n_train: int, batch_size: int) -> tuple[Recipe, int]` returning the recipe and epoch count; constants `PILOT_LR = {"head": 1e-3, "lora": 5e-4, "full": 1e-4, "scratch": 1e-4}`, `PILOT_WD = 0.01`, `PILOT_WARMUP = 0.1`, `MIN_STEPS = 500`, `MIN_EPOCHS = 10`, `MAX_EPOCHS = 100`.

- [ ] **Step 1: Write failing tests**

```python
def test_epochs_small_support():
    r, ep = pilot_recipe("full", n_train=10, batch_size=128)
    assert ep == 100 and r.lr == 1e-4 and r.weight_decay == 0.01
    assert r.schedule == "warmup_cosine" and r.warmup_frac == 0.1

def test_epochs_large_pool():
    _, ep = pilot_recipe("lora", n_train=6249, batch_size=16)   # 391 steps/epoch
    assert ep == 10

def test_epochs_mid():
    _, ep = pilot_recipe("head", n_train=320, batch_size=16)    # 20 steps/epoch -> 25
    assert ep == 25

def test_lr_by_mode():
    assert [pilot_recipe(m, 10, 8)[0].lr for m in ("head", "lora", "full", "scratch")] == [1e-3, 5e-4, 1e-4, 1e-4]

def test_unknown_mode_raises():
    with pytest.raises(ValueError): pilot_recipe("probe", 10, 8)

def test_warmup_cosine_lr_trace():
    # tiny linear model, 10 rows, batch 2 -> 5 steps/epoch, 4 epochs -> 20 steps, warmup 2
    # record lr after each step via on_epoch or a patched optimizer; assert:
    # peak lr == base lr at end of warmup, monotone non-increasing after, last lr < 0.01 * base
    ...

def test_constant_schedule_unchanged():
    # default Recipe (schedule "constant", warmup_frac 0): lr stays base for every step
    ...
```

The two schedule tests read the lr per step; add `TrainResult.lrs: list[float]` (lr after each optimizer step, appended in `train_epochs`) so the tests can assert on it.

- [ ] **Step 2: Run** `pytest tests/test_pilot_recipe.py -v` — expected FAIL (import error).
- [ ] **Step 3: Implement** `schedule` field (default `"constant"`, existing behaviour byte-identical), the `"warmup_cosine"` LambdaLR in `train_epochs` (total = epochs × steps_per_epoch, warmup = max(1, int(warmup_frac × total)), cosine to 0 after), `TrainResult.lrs`, and `pilot_recipe` in `tor/signal/recipe.py`.
- [ ] **Step 4: Run** `pytest tests/test_pilot_recipe.py tests/test_train.py tests/test_signal_run.py -m "not slow and not network" -v` — expected PASS.
- [ ] **Step 5: Commit** `feat: warmup-cosine schedule and pilot recipe`.

### Task 2: Pilot dataset list and splits

**Files:**
- Modify: `tor/signal/split.py` (`write_all(out_dir, n)`, CLI `--n`, `--out`)
- Create: `splits/pilot/datasets.json`, `splits/pilot/<dataset>.json`
- Test: `tests/test_signal_split.py`

**Interfaces:**
- Produces: `PILOT_SPLIT_DIR = splits/pilot`; `write_all(out_dir: Path = OUT_DIR, n: int = 6) -> list[str]`; same JSON format as `splits/signal/`.

- [ ] **Step 1: Failing tests:** `write_all(tmp, n=20)` with a fake metadata/loader: (a) returns the first-n prefix of the rule's order, so `choose_datasets(meta, 20)[:6] == choose_datasets(meta, 6)`; (b) the per-dataset JSON for a dataset in both lists is byte-identical to `write_all(tmp2, n=6)`'s; (c) the default call `write_all(tmp)` still writes 6.
- [ ] **Step 2: Run** them — FAIL.
- [ ] **Step 3: Implement** the `n` parameter and CLI flags `--n` (default 6) and `--out` (default `splits/signal`).
- [ ] **Step 4: Run** tests — PASS. Then write the real list: `TOR_CACHE=/mnt5/home/hadar/tor-cache python -m tor.signal.split --write --n 20 --out splits/pilot`. Check: `diff splits/signal/Car.json splits/pilot/Car.json` prints nothing for each of the 6 signal datasets; `datasets.json` lists ≤ 20 names (fewer is allowed: spec). Record the count in the report.
- [ ] **Step 5: Commit** code, tests and `splits/pilot/` together: `feat: pilot dataset list and splits`.

### Task 3: Pilot cell runner

**Files:**
- Create: `tor/signal/pilot.py`
- Test: `tests/test_pilot_run.py`

**Interfaces:**
- Consumes: `pilot_recipe` (Task 1); `splits/pilot/` (Task 2); from `tor/signal/run.py`: `budget_key`, `_budget_from_key`, `_predict`, `_embed`, `_make_pfn_classifier`, `TABPFN_MAX_CLASSES`, `CLASS_LIMIT_STATUS`.
- Produces:
  - `MODELS = ("mantisv2", "moment-base", "chronos-bolt-base")`, `MODEL_ARMS = ("head", "lora", "full", "scratch", "probe", "ft_tabpfn")`, `FREE_ARMS = ("rocketpfn", "mr_hydra")`, `CPU_ARMS = ("mr_hydra",)`.
  - `pilot_config(model: str, dataset: str, budget, arm: str, seed: int, grad_ckpt: bool = False) -> dict` with keys `model, dataset, budget, arm, seed, grad_ckpt, heldout_frac` (model `"none"` for free arms).
  - `make_adapter(model: str) -> FMAdapter` (existing adapter classes for the three names).
  - `run_cell(cfg, device, gpu_index=None, progress=None) -> RunRecord`, kind `"pilot"`, run id prefix `pilot-`.
  - `split_ft_tabpfn(rec: RunRecord) -> list[RunRecord]`: for a `full` record returns `[full_rec, ft_tabpfn_rec]`; otherwise `[rec]`.

Behaviour:
- `ft_tabpfn` is never a cell on its own. The `full` cell, after scoring, embeds support and held-out rows with the fine-tuned backbone (`_embed` on the fine-tuned adapter), fits local TabPFN v2.5 (same classifier factory as rocketpfn, class limit applies) and stores `extra["ft_tabpfn"] = {"status", "accuracy", "wall_s", "error"?}`. `split_ft_tabpfn` turns that into a separate record: config = full's config with `arm="ft_tabpfn"`, status from that dict, `extra["from_full_run_id"]`, cost `{"wall_s": ...}` only. If the full cell is not ok, no ft_tabpfn record is produced.
- Fine-tuning arms: `adapter.load("pretrained")` except `scratch`; `classifier(n_classes, mode, 1, seq_len, grad_ckpt=cfg["grad_ckpt"], seed=seed)` with `seq_len = adapter.preprocess(X_tr).shape[-1]`; `recipe, epochs = pilot_recipe(mode, len(tr), adapter.default_recipe().batch_size)`; `train_epochs(..., seed=seed)`. Record `extra["recipe"]` (lr, wd, warmup, schedule, batch_size, epochs) and losses.
- `probe`, `rocketpfn`, `mr_hydra`: same code as the signal runner, parameterised by model for `probe`.
- Labels and splits exactly as `tor/signal/run.py::run_cell` (`np.searchsorted(classes, y)`, `support_draw(y[pool], budget, seed, dataset)`).

- [ ] **Step 1: Failing tests (fast, fakes for adapter and TabPFN):**
  - `test_config_keys`: `pilot_config("mantisv2","Car",("per_class",5),"full",0)` has exactly the keys above, `budget == "per_class_5"`, `grad_ckpt is False`; free arm → `model == "none"`.
  - `test_full_cell_emits_ft_tabpfn`: monkeypatched fake adapter + fake TabPFN; `split_ft_tabpfn(run_cell(cfg,"cpu"))` gives 2 records, kinds `"pilot"`, arms `full`/`ft_tabpfn`, both with `accuracy` in [0,1].
  - `test_failed_full_no_ft_tabpfn`: fake training raises `torch.cuda.OutOfMemoryError` → status `"oom"`, `split_ft_tabpfn` returns 1 record.
  - `test_recipe_recorded`: full cell on 10 support rows → `extra["recipe"]["epochs"] == 100`, `lr == 1e-4`.
  - `test_label_mapping`: held-out labels permuted relative to support order still score accuracy 1.0 with a fake perfect classifier.
  - `test_scratch_does_not_load`: scratch cell never calls `adapter.load`.
- [ ] **Step 2: Run** `pytest tests/test_pilot_run.py -v` — FAIL.
- [ ] **Step 3: Implement** `tor/signal/pilot.py` (cell part only).
- [ ] **Step 4: Run** tests — PASS; also `pytest -m "not slow and not network"` all green.
- [ ] **Step 5: Commit** `feat: pilot cell runner`.

### Task 4: Pilot driver CLI

**Files:**
- Modify: `tor/signal/pilot.py` (driver), `tor/signal/run.py` (`run_plan(..., kind="signal", post=None)`)
- Test: `tests/test_pilot_run.py`

**Interfaces:**
- Consumes: Task 3.
- Produces: `all_cells(datasets, models=MODELS, seeds=SEEDS) -> list[dict]` (model arms exclude `ft_tabpfn`; free arms once per dataset/budget/seed); `oom_retry_cells(runlog) -> list[dict]` (for every key whose latest pilot record is `oom` and `grad_ckpt` False, the same config with `grad_ckpt=True`); `main(argv)` with flags `--dry-run`, `--models` (subset), `--jobs`, `--timeout` (default 7200), `--oom-retry`, `--runlog`. `run_plan` gains `kind` (filters done-records) and `post: Callable[[RunRecord], list[RunRecord]] | None` applied before append; signal callers unchanged.
- Dry run: dataset with the largest `len(pool)` in `splits/pilot/`, seed 0, every model and arm, both budgets.

- [ ] **Step 1: Failing tests:** cell count for 2 datasets × 3 models = 2×2×3×(3×5 + 2) = 204; dry-run picks the largest pool from a fake split dir; resume skips done hashes for `kind="pilot"` only (a signal record with an equal hash is not treated as done); `post=split_ft_tabpfn` appends both records; `oom_retry_cells` returns the grad_ckpt=True config for an oom key and nothing once an ok record exists.
- [ ] **Step 2: Run** — FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `pytest -m "not slow and not network"` — PASS (signal tests unchanged).
- [ ] **Step 5: Commit** `feat: pilot driver`.

### Task 5: Pilot report

**Files:**
- Create: `tor/signal/pilot_report.py`
- Test: `tests/test_pilot_report.py`

**Interfaces:**
- Produces: `load_cells(runlog) -> pandas.DataFrame` (one row per key `(model, dataset, budget, arm, seed)`, last ok record wins regardless of `grad_ckpt`; else last record), `summarise(df) -> dict`, `main(argv)` writing `reports/pilot/summary.md` and `reports/pilot/cells.csv`.

Report sections (numbers only from records):
1. Counts: records read, ok cells, failed/missing cells by status, grad_ckpt retries, datasets.
2. Per dataset × budget × model × arm: mean, SD (ddof=1), n_seeds.
3. Per model × arm × budget: Δ to `rocketpfn` per dataset (mean over seeds of arm minus mean over seeds of rocketpfn), mean Δ, across-dataset SD of Δ, mean seed SD (pooled SD of arm and rocketpfn, as in `tor/signal/verdict.py`), n datasets. Same table vs `mr_hydra`.
4. Cost per arm: sum of GPU-hours (wall_s/3600 for GPU arms), CPU core-hours (wall_s × cpu_cores / 3600 for CPU arms), max peak_gpu_mem_mib, total; None → `missing: unmeasured`.
5. Header: "Exploratory pilot data. Accuracy on a held-out 30% of the TRAIN split only. No margin or hypothesis is chosen here."

- [ ] **Step 1: Failing tests** on a synthetic run log: dedup (oom then ok grad_ckpt → one ok cell, counted as a retry); Δ table values for a 2-dataset hand-computed case; cost "missing: unmeasured" when peak is None; a cell with 1 seed is shown with n_seeds 1 and excluded from SD (printed as `missing: <2 seeds`).
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement.** **Step 4: Run** — PASS.
- [ ] **Step 5: Commit** `feat: pilot report`.

### Task 6: Dry run, launch, report (controller, not a subagent)

- [ ] `TOR_MAX_GPUS=6 TOR_MAX_CORES=36 nohup python -m tor.signal.pilot --dry-run --jobs 6 > $TOR_CACHE/logs/pilot-dry.log 2>&1 &`; commit `runs/runlog.jsonl`; report measured wall and GPU-hours per arm to the user (from records) and the full-run cell count. Wait for the user's go.
- [ ] Full run: pass 1 `--timeout 7200`, then `--oom-retry`, then pass 2 `--timeout 21600`, one nohup chain; commit the run log after each pass.
- [ ] `python -m tor.signal.pilot_report`; read `reports/pilot/summary.md` end to end; commit; bring it to the user.
