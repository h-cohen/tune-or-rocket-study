# Baseline configurations actually run: MiniRocket, MR-Hydra and RocketPFN

Audit of the claim in `paper/main.tex:80`: "MultiRocket-Hydra (MR-Hydra) and RocketPFN, both at
their published defaults." Evidence is code (`tor/`, `scripts/`, `experiments/`) plus
`runs/runlog.jsonl`. Read-only audit; nothing was rerun, installed or changed.

Section 3 records the E4 arm (MiniRocket + ridge) added in December 2026 as an implementation;
it has no run records yet, so it is a configuration record, not an audit of completed cells.

## Where the paper's baseline numbers come from

- `scripts/paper/make_assets.py:4` — paper assets are built from run records of kind `pilot` and
  `signal2` only. The baseline cells are `pilot` cells (no `signal2` record exists for either arm).
- Call path of a paper baseline cell: `tor/signal/pilot.py:239` `run_cell` -> `tor/signal/pilot.py:297`
  `_run_free` -> `tor/signal/pilot.py:219-236`. The same helpers back the earlier `signal`
  exploratory cells (`tor/signal/run.py:129-140`).
- Cells: 20 datasets x 2 budgets (`per_class_5`, `fraction_1.0`) x 3 seeds (0, 1, 2) = 120 `pilot`
  records per arm, all `ok` (`tor/signal/run.py:30-31`, `splits/pilot/datasets.json`). Accuracy is on
  the held-out 30 % of TRAIN only (`tor/signal/pilot.py:48`), same support draw per arm/seed
  (`tor/signal/pilot.py:269`).
- Environment (`/mnt5/home/hadar/envs/tor`, Python 3.11.17; all wheels, no `direct_url.json`, pinned in
  `requirements.lock`): aeon 1.6.0, tabpfn 10.2.0, tabpfn-client 0.10.1 (unused: `hosted=False`),
  scikit-learn 1.9.0, numpy 2.3.5, torch 2.14.1+cu126. Run records for these cells carry
  `git_commit` `b00a6917c292798343dfb8922127579a746e5974+dirty`,
  `2f3708199e938ec078c406bee605357c0498ee41+dirty`, `b3836476ea1383fd83093b7e08663c44ad3108cc`
  (139 / 97 / 68 records; the baseline code paths are those cited below).
- Threads: `cost.cpu_cores=40` and `cost.torch_threads=40` on every baseline record, i.e. a 40-core
  allocation with `tor/signal/pilot.py:477` `threads = max_cores // jobs` (jobs = 1), so every `n_jobs`
  below is 40. Co-tenancy flag `cost.shared=true` on 112/120 MR-Hydra and 109/120 RocketPFN records
  (affects timing, not accuracy).

## 1. MR-Hydra

**Variant: MultiRocket + Hydra (concatenated), not Hydra alone.** Decided in
`tor/baselines.py:44-46` (class docstring: hydra block first, then MultiRocket, "exactly as aeon's
MultiRocketHydraClassifier does") and realised in `tor/baselines.py:52-62`; the arm is assembled at
`tor/baselines.py:85-86` (`make_pipeline(MRHydraFeatures(...), _ridge())`). aeon's
`MultiRocketHydraClassifier` is **not** instantiated: its `_fit` is reproduced by hand so the same
transformers can be timed and reused. aeon 1.6.0 is the upstream reference implementation
(`aeon/classification/convolution_based/_mr_hydra.py:108-148`); MR-Hydra itself has no standalone
publication (Hydra: Dempster et al. 2023; MultiRocket: Tan & Dempster 2021).

Called from `tor/signal/pilot.py:224-226`; the components are `tor/baselines.py:52-62`
(Hydra + `_SparseScaler`, MultiRocket + `StandardScaler`, column concat) and `tor/baselines.py:75`
(`RidgeClassifierCV(alphas=np.logspace(-3, 3, 10))`).

| Parameter | Value used | Passed at | Upstream default | Status |
|---|---|---|---|---|
| Hydra `n_kernels` (k, kernels per group) | 8 | `tor/baselines.py:55` | 8 (`aeon/.../_hydra.py:88`; `_mr_hydra.py:94`) | equals default (passed explicitly) |
| Hydra `n_groups` (g, groups per dilation) | 64 | `tor/baselines.py:55` | 64 (`_hydra.py:89`; `_mr_hydra.py:95`) | equals default (passed explicitly) |
| Hydra `max_num_channels` | 8 (not passed) | — | 8 (`_hydra.py:90`) | equals default |
| Hydra dilations | `int(log2((L-1)/8))+1` (derived) | `_hydra.py:151-154` | same | equals default |
| Hydra `output_type` | `"tensor"` (not passed) | — | `"tensor"` (`_hydra.py:93`) | equals default |
| MultiRocket `n_kernels` | 6,250 (not passed) | — | 6,250 (`_multirocket.py:88`) | equals default |
| MultiRocket `max_dilations_per_kernel` | 32 (not passed) | — | 32 (`_multirocket.py:89`) | equals default |
| MultiRocket `n_features_per_kernel` | 4 (not passed) | — | 4 (`_multirocket.py:90`) | equals default |
| MultiRocket `normalise` | False (not passed) | — | False (`_multirocket.py:91`) | equals default |
| Ridge `alphas` | `np.logspace(-3, 3, 10)` | `tor/baselines.py:75` | sklearn default `(0.1, 1.0, 10.0)`; aeon uses logspace(-3,3,10) (`_mr_hydra.py:134`) | equals aeon's classifier, **overrides sklearn default** |
| Ridge `class_weight` | None (not passed) | — | None (`_mr_hydra.py:96`) | equals default |
| `n_jobs` (Hydra + MultiRocket) | 40 | `tor/baselines.py:55,59` | 1 (`_hydra.py:91`, `_multirocket.py:92`; classifier default 1) | **overridden** (threads, not model) |
| `random_state` | per-cell seed 0/1/2 | `tor/signal/pilot.py:225` | None (`_hydra.py:92`, `_multirocket.py:93`) | **overridden** (kernel/bias draws differ per seed) |
| Device | CPU | `tor/signal/pilot.py:46` (`CPU_ARMS`), `:479-483` | n/a | — |

Preprocessing: no z-normalisation of raw series (MultiRocket `normalise=False`); Hydra features scaled
by aeon's `_SparseScaler` (`tor/baselines.py:57-58`), MultiRocket features by `StandardScaler()`
(mean-centring, `tor/baselines.py:60-61`); no PCA, truncation or feature selection. Feature count per
cell: Hydra `num_dilations x 2 x 2 x 32 x 8` + MultiRocket `2 x 4 x 6,216` (aeon rounds 6,250 kernels to
a multiple of 84 x 4). Recorded in the Phase-0 timing probe: 57,920 features at L=1500 and 55,872 at
L=300 (`baseline-mr_hydra-1795217440334`, `baseline-mr_hydra-1795217456787`); paper cells vary with
dataset length (feature count is not logged for `pilot` cells).

## 2. RocketPFN

Third-party method with no package in the environment; reimplemented from the paper
(arXiv 2606.21786) in `tor/tabpfn_arms.py:163-203` (`RocketPFNArm`, `rocketpfn_pipeline`), which
records its own sourcing as `ROCKETPFN_CITATIONS` / `ROCKETPFN_UNSPECIFIED`
(`tor/tabpfn_arms.py:137-160`). Called from `tor/signal/pilot.py:228-235`.

| Parameter | Value used | Passed at | Upstream default | Status |
|---|---|---|---|---|
| Groups G | 10 | `tor/tabpfn_arms.py:166` (default), constructed without override at `:230-232` | paper default G=10 | equals published default (not a library parameter) |
| Kernels per group k | 1,000 | `tor/tabpfn_arms.py:167`; used `:178` | paper k=1,000 | equals published default |
| Total kernels | 10 x 1,000 = 10,000 | — | same as aeon Rocket's 10,000-kernel default | equals |
| aeon Rocket `n_kernels` argument | 1,000 (per group) | `tor/tabpfn_arms.py:178` | aeon Rocket default 10,000 (`aeon/.../_rocket.py:85`) | **overridden** (the published recipe splits the budget into 10 groups) |
| Rocket `normalise` | True | `tor/tabpfn_arms.py:178` | True (`_rocket.py:86`) | equals default |
| Rocket bias/dilation sampling | not exposed (aeon internals) | — | aeon defaults | equals default |
| TabPFN version | local v2.5, default checkpoint `tabpfn-v2.5-classifier-v2.5_default.ckpt` (repo `Prior-Labs/tabpfn_2_5`, 42.9 MB, present in `/mnt5/home/hadar/.cache/tabpfn/`) | `tor/tabpfn_arms.py:300-301, 324-326` | `create_default_for_version(V2_5)` selects exactly this checkpoint | equals package default for that version; matches the paper (Sec. 2/3) |
| TabPFN ensemble size e | 8 | `tor/tabpfn_arms.py:302, 325` | package default `n_estimators="auto"` = 8 (`preprocessing/ensemble.py:1585`) but auto-scales up to 32 to cover wide feature sets | **overridden** to a fixed 8 (paper Sec. 4.7); features not guaranteed covered per estimator |
| TabPFN `random_state` | 0 | `tor/tabpfn_arms.py:326`; constant `SEED` (`:27`), so identical across cells | 0 (`tabpfn/classifier.py:322`) | equals default (deliberately not the cell seed; logged as `extra.tabpfn_random_state`) |
| TabPFN `device` | `"cuda"` (GPU child) | `tor/tabpfn_arms.py:326` via `tor/signal/pilot.py:478` | `"auto"` | explicit but same effective device on GPU hosts; record `extra.device="cuda"` |
| TabPFN `n_preprocessing_jobs` | 40 | `tor/tabpfn_arms.py:326` | 1 (`classifier.py:324`) | **overridden** (threads, not model) |
| TabPFN `fit_mode` / `ignore_pretraining_limits` / `inference_precision` | not passed (package defaults; `ignore_pretraining_limits=True` is MASHT-only) | `tor/tabpfn_arms.py:314-326` | `fit_preprocessors`, False, `"auto"` | equals default |
| Rocket `random_state` (kernel draw) | cell seed + group index (0..9, 1..10, 2..11) | `tor/tabpfn_arms.py:178-179`, `tor/signal/pilot.py:231` | None | **overridden** (paper leaves seeds unspecified) |
| Aggregation | mean of the G `predict_proba` matrices, argmax | `tor/tabpfn_arms.py:191-193` | paper Eq. 1 (mean probabilities) | equals published recipe |
| Class limit | cells with > 10 classes are `not_run` | `tor/signal/run.py:37` (imported at `tor/signal/pilot.py:32`), used at `tor/signal/pilot.py:279-281` | TabPFN v2.5 supports <= 10 classes; paper excludes such datasets | equals published scope |

Preprocessing: Rocket's per-instance z-normalisation (`normalise=True`), features passed to TabPFN
unscaled, no feature selection or row subsampling; per group 2,000 features (max and PPV), 20,000 in
total (`baseline-rocketpfn-1795217622379`, `extra.n_features=20000`, `n_groups=10`,
`kernels_per_group=1000`). Each group's TabPFN call is sequential. Hosted rocketpfn cells (same
v2.5 recipe through `tabpfn-client`) exist but are `error` (HTTP 429) and are not used by the paper.

## 3. MiniRocket + ridge (E4, implemented; not yet run)

**Variant: aeon MiniRocket defaults + `StandardScaler(with_mean=False)` + `RidgeClassifierCV`.**
Built by `tor/baselines.py::minirocket_ridge` (`minirocket(...)` pipeline with an explicit
`random_state`), called for the `minirocket_ridge` arm at `tor/signal/pilot.py::_run_free`.
Upstream reference: aeon 1.6.0 `aeon/classification/convolution_based/_minirocket.py:127-155`
(`MiniRocketClassifier._fit`), which this pipeline reproduces exactly; aeon's transformer is
`aeon/transformations/collection/convolution_based/_minirocket.py`. Spec:
`experiments/specs/e4-minirocket-baseline.md` (authorized 2026-12-04, `DECISIONS.md`).

Cells: same 20 datasets, same `splits/pilot/` 70/30 TRAIN split, same two budgets
(`per_class_5`, `fraction_1.0`) and the same 3 seeds (0, 1, 2) as the MR-Hydra arm
(`tor/signal/pilot.py::all_cells`), i.e. 120 `pilot` records; the support draw is the MR-Hydra
one (`support_draw(y[pool], budget, seed, dataset)`).

| Parameter | Value used | Passed at | Upstream default | Status |
|---|---|---|---|---|
| MiniRocket `n_kernels` | 10,000 | `tor/baselines.py` (`minirocket`) | 10,000 (`_minirocket.py:88`) | equals default (passed explicitly) |
| MiniRocket `max_dilations_per_kernel` | 32 | `tor/baselines.py` | 32 (`_minirocket.py:89`) | equals default (passed explicitly) |
| MiniRocket dilations | `int(log2((L-1)/8))+1` levels, derived from L | — | same (`_fit_dilations`) | equals default |
| Feature count | 9,996 at L=64 (`84 x 119` kernel-dilations, 2 features each) | — | recipe-determined | equals default (phase-0 record `9996`) |
| Scalers | `StandardScaler(with_mean=False)` | `tor/baselines.py` | `_minirocket.py:141` | equals aeon's classifier |
| Ridge `alphas` | `np.logspace(-3, 3, 10)` | `tor/baselines.py:75` | `_minirocket.py:145` | equals aeon's classifier, **overrides sklearn's default grid** |
| Ridge `class_weight` | None (not passed) | — | None (`_minirocket.py:147`) | equals default |
| Alpha selection | `RidgeClassifierCV` internal CV on the support rows only | `tor/baselines.py:75` | same | leakage control (no held-out row seen) |
| Per-series normalisation | none (MiniRocket has no `normalise` option; input passed raw, as for the MR-Hydra arm) | `tor/signal/pilot.py::_run_free` | no such parameter | same convention as MR-Hydra (`normalise=False` there) |
| `n_jobs` | `threads` (= TOR_MAX_CORES // jobs, 40 on the baseline records) | `tor/baselines.py` | 1 | **overridden** (thread count, not a model parameter) |
| `random_state` | per-cell seed 0/1/2 | `tor/signal/pilot.py::_run_free` | None (`_minirocket.py:92`) | **overridden** (MiniRocket's channel/bias draws are seeded; kernel weights are fixed, so it is "almost deterministic") |
| Device | CPU | `tor/signal/pilot.py` (`CPU_ARMS`) | n/a | — |

Preprocessing: raw series (no z-normalisation, no PCA, no feature selection); ridge alpha by
internal CV on the training rows only; predictions scored on the held-out 30 % of TRAIN.

Validation against upstream aeon: `scripts/validation/minirocket_check.py` → `reports/
baseline_validation/minirocket/` (same 70/30 split and support draws, both budgets, 6 datasets
x 3 seeds, `ours` vs `MiniRocketClassifier(n_jobs=16, random_state=seed)` vs the recorded cell
once E4 has run). Same protocol as the MR-Hydra validation
(`reports/baseline_validation/summary.md`).

Known deviations and limits:
- Paper 1's code is unavailable (`DECISIONS.md` 2026-11-20), so this is aeon defaults + the
  paper-1 text recipe (kernel ridge, alpha grid `logspace(-3,3,10)`, standardised features); no
  cell-by-cell reproduction of a paper-1 number is possible. Paper 1's aggregate statements
  (frozen encoders 3.9-7.1 points below MiniRocket at n=5) can be compared with this arm's
  probe-vs-MiniRocket differences after the run.
- Seeds change the kernel/bias draw as well as the support draw (as for MR-Hydra); the spec
  assumed MiniRocket would be near-deterministic across seeds.
- Reference definition unchanged: `best free` in `make_assets.py` stays
  `max(seed-mean RocketPFN, seed-mean MR-Hydra)`; MiniRocket enters the tables, ranks, ladder
  tests and equivalence/TOST block as its own arm, not into `best free`.
- Compute: CPU only; ~7 CPU core-hours for all 120 cells (ElectricDevices full-data cell measured
  465 s at 12 threads), i.e. roughly 10-15 min wall at `--jobs 3`, inside the 2 h per-cell cap; the
  spec budget line was corrected 2026-12-05.
- Attribution: `tor/signal/pilot.py` records the E4 agents
  (`opencode-go/deepseek-v4.1-flash#high` implementer, `opencode-go/mimo-v2.6-pro` reviewer) for
  `minirocket_ridge` lines and rejects the phase-1 pair, because `experiments/results.jsonl` is
  append-only.

## 4. Bottom line for the paper sentence

- **MR-Hydra:** feature-extraction and classifier hyperparameters are aeon's defaults (k=8, g=64,
  MultiRocket 6,250 kernels / 32 dilations / 4 features, ridge over logspace(-3,3,10)); the only
  deviations are `n_jobs=40` and per-seed `random_state`, which change thread use and the random
  kernel draw, not the recipe. "Published defaults" is accurate for the method; the exact aeon
  version (1.6.0) and the per-seed kernel seeds are the qualifiers.
- **RocketPFN:** G=10, k=1,000, `normalise=True`, TabPFN v2.5 default checkpoint, e=8 and the
  probability-average aggregation follow the paper; deviations from *package* (not paper) defaults are
  the fixed `n_estimators=8` (package default is `"auto"`), `n_preprocessing_jobs=40`, explicit
  `device="cuda"`, and the Rocket kernel seed `seed+g`. "Published defaults" is accurate; the paper
  should, if space allows, name the aeon version, TabPFN checkpoint and seeds.
- **MiniRocket + ridge (E4):** aeon 1.6.0 `MiniRocketClassifier` reproduced exactly (10,000
  kernels, 32 dilations per kernel, `StandardScaler(with_mean=False)`, ridge over
  logspace(-3,3,10) with internal-CV alpha), on the same splits, budgets and seeds as MR-Hydra;
  deviations are `n_jobs=40` and the per-seed `random_state`. The paper's sentence should name it
  as paper 1's reference method, not as "published defaults" of this paper's own arm.
