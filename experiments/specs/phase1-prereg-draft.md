# Phase 1 confirmatory study — preregistration DRAFT

Status: DRAFT for the user's decision. Nothing here is preregistered until the user approves it and
it is committed with a frozen tag before any confirmatory score exists.
Evidence base: exploratory pilot (`reports/pilot/summary.md`, `reports/pilot/wins.md`; 20 datasets,
3 seeds, held-out 30% of TRAIN). Pilot numbers motivate the hypotheses; they are never reused as
confirmatory evidence.

## Pilot facts the design rests on (exploratory)
- Best single FM arm, mantisv2 full fine-tune, mean Δ vs RocketPFN: −0.022 (fraction_1.0),
  −0.035 (per_class_5); vs MR-Hydra: −0.002 / −0.033. Across-dataset SD of Δ ≈ 0.05–0.09.
- Best-of-9 FM arms vs best-of-2 free arms per dataset, W/T/L (±0.01): 4/4/12 at per_class_5,
  5/5/10 at fraction_1.0. The best-of-9 choice is optimistic for FMs; they still lose.
- Pretraining effect (full − scratch), mean: mantisv2 +0.011 / +0.030, moment +0.089 / +0.068,
  chronos-bolt +0.197 / +0.273 (per_class_5 / fraction_1.0).
- Cost: RocketPFN 7.9 GPU-h total; FM full fine-tune 1.0–3.0 GPU-h per model; MR-Hydra 57 CPU core-h.

## Confirmatory setting (proposed)
- Datasets: UCR datasets NOT among the 20 pilot datasets (pilot datasets are excluded to avoid
  circularity). Selection rule fixed before scoring (to decide: all eligible remaining UCR univariate
  datasets that fit the compute cap, or a stratified random sample with a frozen seed).
- Score: official UCR TEST split (requires `TOR_PHASE>=1` per integrity rules). Train on the full
  official TRAIN (fraction_1.0) and on per_class_5 draws from it.
- Arms (fixed from the pilot, no further tuning): mantisv2 full, moment full, chronos-bolt full,
  each model's scratch twin, RocketPFN, MR-Hydra. Same recipe as the pilot (`phase1-pilot` spec).
- Seeds: 3 per cell; the dataset-level score is the seed mean. Unit of analysis = dataset.

## Hypotheses (proposed)
H1 (primary, equivalence at full data). mantisv2 full fine-tune vs RocketPFN at fraction_1.0:
the mean paired accuracy difference lies within ±δ. Test: TOST on dataset-level differences,
α = 0.05, δ = equivalence margin (below).
H2 (training-free superiority in the low-label regime). At per_class_5, RocketPFN beats each FM full
fine-tune: mean Δ(FM − RocketPFN) < 0. One-sided Wilcoxon signed-rank, Holm across the 3 models.
H3 (pretraining matters, unequally). For each model, full > scratch (one-sided Wilcoxon, Holm across
3 models × 2 budgets). Secondary, descriptive: ordering of the effect size chronos > moment > mantis.
H4 (cost, descriptive, no test). GPU-hours and CPU core-hours per arm, measured as in the pilot.

Everything else (LoRA, head, probe, ft_tabpfn, per-dataset correlates) is exploratory and labelled so.

## Equivalence margin — USER DECISION
Proposal: δ = 0.02 absolute accuracy. Reason: about the pilot's typical seed SD at fraction_1.0
(0.01–0.02), and smaller than the pilot's mean gap to RocketPFN (0.022) — so a true pilot-sized gap
would fail equivalence, which keeps the test honest.
Power caveat (computed from the pilot SD, not verified by simulation): with across-dataset SD ≈ 0.05
and a true Δ of 0, TOST at α = 0.05 with 80% power needs roughly n ≈ 54 datasets for δ = 0.02,
about 24 for δ = 0.03 (normal approximation, n = ((1.645 + 1.282)·σ/δ)²). The dataset count and δ must be chosen together.

## Open decisions for the user
1. δ (0.02 vs 0.03) and therefore the number of confirmatory datasets.
2. Dataset selection rule for the confirmatory set.
3. Whether H1 should instead be framed as non-inferiority of RocketPFN (one-sided) rather than
   equivalence.
4. Whether to keep moment and chronos-bolt in the confirmatory arms or confirm only mantisv2
   (cheaper; fewer multiplicity corrections).
