# Signal check (Phase 1a) — design

Status: approved by the user 2026-11-23 ("option 1, go"). Branch `phase1-pilot`.

## Intent
Before the one-page plan goes to Prof. Giryes, get a small, clear early signal ("oil signs") that the
paper's angle is publishable. The angle is the decomposition of the fine-tuning pretraining gain into a
weight-statistics part and a learned-knowledge part, with the gain measured against RocketPFN. The
check answers: is there a gain to decompose, and does the decomposition say anything?

## Goals
- S1: does pretraining help fine-tuning at all? Pretrained vs random initialisation, both fine-tuned.
- S2: is the statistics-matched start distinguishable from at least one of the two ends?
- S3: are the effects large relative to training-seed noise, i.e. detectable by the full study?
- S4: is the decomposition novel for time-series FMs? This is a literature check, run separately
  (`docs/phase1/novelty-init-control.md`).
- Descriptive only: the gap between fine-tuned FM and RocketPFN / MR-Hydra.

## Non-goals and anti-goals
- No confirmatory result. Nothing here enters the preregistered analysis. Every record is labelled
  `kind="signal"` and disclosed as exploratory pilot data.
- **Anti-goal:** reading any official test split. `tor.data.load_test` stays closed; `TOR_PHASE`
  stays "0" for this phase.
- Not a model or arm comparison for the paper. No tuning beyond the fixed recipe.

## Approaches considered
1. **Held-out part of the official training split (chosen by the user).** The test splits stay
   unread, so no dataset is lost to the later study. Cost: a smaller training pool.
2. Official test splits on a few datasets. Scores would be comparable with the literature, but those
   datasets become pilot-exposed and the main study shrinks.
3. Literature check only. No compute, but no effect-size evidence.

## Design
- **Scoring split:** for each dataset, a seeded stratified split of the official TRAIN split. 70% is
  the training pool and 30% is held out for scoring. It is frozen and saved under
  `splits/signal/<dataset>.json`, with the seed derived from the dataset name as in `tor/splits.py`.
- **Datasets:** 6 UCR univariate datasets, picked by a seeded rule from metadata only:
  - equal length, no missing values, length ≥ 16;
  - 2–10 classes (the local TabPFN class limit);
  - every class has at least 8 series in the 70% pool, so 5 per class can be drawn.

  The list is committed before any run and recorded as signal-check (pilot-exposed) data. It
  excludes ShapeletSim (the smoke dataset).
- **Budgets:** 5 per class (drawn from the 70% pool by the existing `support_draw` rule, draw index = training seed, so seed spread includes support-sampling variance; ruling 2026-11-23) and
  100% of the 70% pool.
- **Model:** mantisv2 (4.19M parameters; synthetic-only pretraining, so S1 cannot be inflated by
  UCR exposure).
- **Fine-tuning arms:** full fine-tuning with the adapter's own recipe, the same fixed number of
  epochs, and the last epoch kept. The arms differ only in initialisation:
  - `pretrained`: the checkpoint.
  - `random`: the adapter's scratch initialisation (seeded).
  - `spectrum`: for every parameter tensor with ≥ 2 dims, reshaped to a matrix W (out × rest),
    W' = U_r · diag(σ(W)) · V_rᵀ, with U_r and V_r Haar-random orthogonal matrices (seeded). This
    keeps each matrix's singular values and Frobenius norm and destroys its singular vectors.
    1-D tensors (biases, norm scales) are permuted within the tensor.
  - `meanvar` (added 2026-11-23 after the novelty check; Transfusion's control, Raghu et al. 2019,
    arXiv 1902.07208): every parameter tensor is replaced by iid Normal draws with that tensor's
    mean and standard deviation. This keeps the first two moments and destroys everything else.
  - `shuffle`: every parameter tensor's entries are permuted within that tensor (seeded). This keeps
    each tensor's value distribution exactly and destroys its structure.

  The classification head is initialised identically across arms for a given seed.
- **References:**
  - `probe`: frozen pretrained embedding + logistic regression;
  - RocketPFN with local TabPFN v2.5;
  - MR-Hydra + ridge.

  Each uses the same seeds for its own randomness.
- **Seeds:** 3 per arm (0, 1, 2). A seed sets the init, data order, dropout and kernels.
- **Metric:** accuracy on the 30% held-out part. Cost is recorded per run with `tor.cost.measure`.
- **Decision rules (committed before any run):**
  - Per dataset and budget, the seed spread of a pair of arms is the pooled SD over seeds of the
    two arms.
  - **S1 holds** if, at one budget or more, `pretrained` beats `random` (mean over seeds) on ≥ 4 of
    6 datasets AND the mean paired gap across datasets exceeds 2 × the mean seed spread.
  - **S2 holds** if `meanvar`, `spectrum` or `shuffle` differs from `pretrained` OR from `random` by more than
    2 × seed spread on ≥ 3 of 6 datasets at one budget or more.
  - **S3** is reported as effect ÷ seed spread for each pair; no threshold.
  - **Verdict:**
    - S1 and S2 hold: send the plan.
    - S1 holds, S2 fails: the decomposition is degenerate; rethink the control before sending.
    - S1 fails: the decomposition angle is dead; rethink before sending.
- **Hardware:** Geoffrey, RTX 2080 Ti, cap 6 GPUs / 36 cores (`TOR_MAX_GPUS=6 TOR_MAX_CORES=36`).
  One GPU per run.
- **Cost:** measured by one dry run (one dataset, one seed, every arm) before the full launch, and
  reported to the user. It is not estimated.

## Constraints
CLAUDE.md integrity, git and compute rules apply. This is the first phase that computes accuracy, so
CLAUDE.md and the constraints file gain one line: "signal phase: accuracy on a held-out part of the
TRAIN split only; records `kind=signal`; exploratory". Secrets stay in the secrets file.

## Left to the builder
- Module layout: e.g. `tor/signal/` with `split.py`, `init_control.py`, `run.py`.
- How each adapter exposes parameter tensors for re-initialisation, and the head-init sharing.
- The probe classifier settings: sklearn defaults, stated in the record.
- The driver's resumability, following `tor/probes/memtime.py`.
- Seeding of `train_epochs`, as the final-review ruling requires: a torch Generator for the data
  order plus `torch.manual_seed`.
