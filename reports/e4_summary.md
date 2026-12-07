# E4 — MiniRocket + ridge baseline (summary)

All numbers below are copied from `paper/generated/` (make_assets.py @ run-log commit
`57c9754b5f53d0ec9ebeb993b075f12799f0797d`) and `reports/baseline_validation/minirocket/stats.json`.
Exploratory: accuracy on the held-out 30% of TRAIN; n=20 datasets, 3 seeds, both budgets.

## MiniRocket mean accuracy
- 5 per class: 0.759 (Δ vs RocketPFN −0.012); full data: 0.892 (Δ −0.024) [tab_main].

## Position among the ROCKET ladder (fig_cd, k=8, N=20, CD=2.35, Friedman p<0.001 both budgets)
- 5 per class: RocketPFN 3.00 < MR-Hydra 3.05 < MiniRocket 3.70 (MiniRocket outside the CD from RocketPFN/MR-Hydra).
- Full data: RocketPFN 2.75 < MR-Hydra 3.27 = MantisV2-full 3.27 < MiniRocket 3.75.

## Paired differences (MiniRocket minus reference; seeds averaged first; Holm within the ladder family)
- vs MR-Hydra: 5/class −0.009, 95% CI [−0.027, +0.009], Holm p 0.943; full −0.004, CI [−0.018, +0.016], p 0.669.
- vs RocketPFN: 5/class −0.012, CI [−0.037, +0.013], p 0.943; full −0.024, CI [−0.046, −0.006], p 0.155.

## Paired difference vs each FM full fine-tune (derived from tab_main Δ columns; CI/p not generated)
- 5 per class (FM − MiniRocket): MantisV2 −0.023, MOMENT-base −0.046, Chronos-Bolt −0.064, MOMENT-large −0.068, UniShape −0.057.
- Full data: MantisV2 +0.002, MOMENT-base −0.033, Chronos-Bolt −0.019, MOMENT-large −0.046, UniShape −0.059.
- missing: paired CI and Holm p for these five FM-vs-MiniRocket pairs (not produced by make_assets; only rank/CD covers FMs).

## Frozen probe arms vs MiniRocket (sign check vs paper 1's 3.9–9.6 pt deficit)
- Pretrained linear probes are below MiniRocket at both budgets, same direction as paper 1:
  - 5 per class: deficits 5.0 pt (Chronos-Bolt) to 9.3 pt (UniShape) — mean 6.9 pt.
  - Full data: deficits 3.6 pt (Chronos-Bolt) to 6.7 pt (MOMENT-base, UniShape) — mean 5.1 pt.
- Combined range 3.6–9.3 pt overlaps paper 1's 3.9–9.6 pt: consistent, no contradiction.
- Random-init probes are far below MiniRocket (mean −0.124 accuracy over all pairs, `\numRandomProbeMinusMrhydraMean` family is vs MR-Hydra; MiniRocket sits between them).

## Cost
- CPU core-hours (upper bounds, shared host): MiniRocket 29.1 (MR-Hydra 57.3); MiniRocket is CPU-only, never a GPU-hours entry.

## Warnings
- None from make_assets (--strict exit 0; missing cells: None; missing numbers: None).
- `runs/runlog.jsonl` and `experiments/results.jsonl` contain the E4 cells but were not yet committed at the time of the asset build (provenance references run-log commit 57c9754, which predates E4); commit pending — flagging for the Director.
