# Research brief — tune-or-rocket (paper 2)

Full original brief: `NEXT-PAPER-BRIEF.md`. This file is the current, compact framing.

## Problem and motivation
ROCKET-family classifiers build features from random convolution kernels and need no gradient training
beyond a linear or tabular head; they are among the most accurate methods on the UCR archive.
Time-series foundation models (FMs) are offered as pretrained starting points for fine-tuning. Whether
fine-tuning an FM beats a strong random-feature classifier, at what label budget and cost, and how much
of an FM's accuracy is due to pretraining rather than architecture, is not settled.

## Research gap / related work to verify
- Random-weight controls for FROZEN TS FMs exist: arXiv:2610.30950 (UEA multivariate; pretrained adds
  ~+2.6 pp, abstract-level, verified exists), arXiv:2611.06988 (MONSTER, forecasters). Not found (search
  partial, `reports/signal2/literature.md`): fine-tuning + from-scratch control + low-label budget +
  RocketPFN on univariate UCR. Novelty claims must stay at that boundary.
- Weight-statistics-matched init controls: none found for TS (`docs/phase1/novelty-init-control.md`);
  dropped as headline after the signal check failed.

## Research question
RQ1: Does a fine-tuned TS FM beat RocketPFN / MR-Hydra on univariate UCR classification, with 5 labels
per class or with full training data? RQ2: Is the outcome an artefact of the training recipe? RQ3: How
much of an FM's accuracy is due to pretraining (vs scratch training and vs random frozen weights)?

## Hypotheses (exploratory so far; nothing preregistered)
- H1: no fine-tuned FM is more accurate than RocketPFN at either budget.
- H2: tuning learning rate / length does not close the gap (oracle upper bound).
- H3: the pretraining contribution differs strongly between FMs and is smallest for architectures whose
  random-weight features are already strong.

## Expected contribution (provisional)
A controlled, statistically tested comparison (5 FMs, 2 budgets, 2 pretraining controls, oracle tuning
bound, measured cost) on 20 UCR datasets — workshop paper now; a preregistered confirmatory TMLR study
on the full UCR (+UEA) set is a later option (user decision).

## Scope / non-goals
Univariate equal-length UCR only (so far). No forecasting. No new model. No official-test-split scores
before preregistration. Weight-statistics decomposition: not a headline (dropped 2026-11-24).

## Data and constraints
20 UCR datasets chosen by a frozen hash rule (`splits/pilot/datasets.json`; rule in
`PAPER_EVIDENCE.md`). Shared GPUs (RTX 2080 Ti 11 GB) on Geoffrey, caps in `CLAUDE.md`.

## Evaluation protocol (current, exploratory)
Fixed stratified 70/30 split of each official TRAIN split; train on 70% (budgets: 5 per class, or all),
score accuracy on the 30%. 3 seeds per arm (oracle grid: seed 0). Paired per-dataset differences;
95% bootstrap CIs over datasets (10,000 resamples); Wilcoxon signed-rank, Holm per family; Friedman +
Nemenyi CD. Single shared training recipe fixed before any accuracy was seen.

## Known risks / alternative explanations
Undertraining (addressed by oracle grid); single-seed oracle selection (biases in FMs' favour);
20 datasets = limited power; pretraining exposure (MOMENT, UniShape saw UCR TRAIN splits; MantisV2
synthetic-only); UniShape unlicensed; 2080 Ti memory required exact gradient-accumulation recovery for
some cells; only two ROCKET-family baselines tested.

## Current phase and milestone definition
Phase 1 (exploratory) complete except E2b; milestone = submitted 4-page workshop paper. Next phase
(confirmatory, Phase 2) requires user authorization and a frozen preregistration.

## Key literature / sources
Verified bibliography: `paper/refs.bib` + `paper/refs_check.md` (20/22 verified against fetched
pages; MultiRocket-Hydra and Chronos-Bolt have no standalone publication). RocketPFN = arXiv:2606.21786
(verified exists).
