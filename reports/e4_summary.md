# E4 — MiniRocket + ridge baseline (summary)

All numbers below are copied from `paper/generated/` (make_assets.py @ run-log commit
`da3c107b396425ee1b671421dbd19b293dcf46f6`, which contains the 120 E4 cells) and
`reports/baseline_validation/minirocket/stats.json`.
Exploratory: accuracy on the held-out 30% of TRAIN; n=20 datasets, 3 seeds, both budgets.

## MiniRocket mean accuracy
- 5 per class: 0.759 (Δ vs RocketPFN −0.012); full data: 0.892 (Δ −0.024) [tab_main].

## Position among the ROCKET ladder (fig_cd, k=8, N=20, CD=2.35, Friedman p<0.001 both budgets)
- 5 per class: RocketPFN 3.00 < MR-Hydra 3.05 < MiniRocket 3.70. MiniRocket is inside the CD of both
  (mean rank gaps 0.70 and 0.65 < CD 2.35), so the three are not separated at this budget.
- Full data: RocketPFN 2.75 < MR-Hydra 3.27 = MantisV2-full 3.27 < MiniRocket 3.75. MiniRocket is also
  inside the CD of both references here (gaps 1.00 and 0.48 < CD 2.35).

## Paired differences (MiniRocket minus reference; seeds averaged first; Holm within the ladder family)
- vs MR-Hydra: 5/class −0.009, 95% CI [−0.027, +0.009], Holm p 0.943; full −0.004, CI [−0.018, +0.016], p 0.669.
- vs RocketPFN: 5/class −0.012, CI [−0.037, +0.013], p 0.943; full −0.024, CI [−0.046, −0.006], p 0.155.

## Paired difference vs each FM full fine-tune (FM minus MiniRocket; same method as the ladder
## pairs: seeds averaged first, 95% percentile-bootstrap CI over datasets, two-sided paired
## Wilcoxon signed-rank p, Holm over the 10 model × budget pairs; `tab_minirocket_pairs`)
- 5 per class: MantisV2 −0.023 [−0.055, +0.006] p 0.314; MOMENT-base −0.046 [−0.083, −0.012] p 0.098;
  Chronos-Bolt −0.064 [−0.109, −0.026] p 0.034; MOMENT-large −0.068 [−0.118, −0.024] p 0.072;
  UniShape −0.057 [−0.111, −0.009] p 0.269.
- Full data: MantisV2 +0.002 [−0.008, +0.011] p 0.469; MOMENT-base −0.034 [−0.050, −0.019] p 0.006;
  Chronos-Bolt −0.020 [−0.042, +0.001] p 0.164; MOMENT-large −0.046 [−0.081, −0.018] p 0.034;
  UniShape −0.060 [−0.088, −0.034] p 0.005.
- No FM full fine-tune arm is significantly *above* MiniRocket at either budget; three (MOMENT-base,
  MOMENT-large, UniShape) are significantly below it with full data.
- Equivalence (TOST, `tab_equiv`, family of 10, margins 0.02/0.03): at δ=0.02 only MantisV2 full data
  is called equivalent by both versions; MOMENT-base, MOMENT-large and UniShape full data and
  Chronos-Bolt at 5 per class are "not equivalent" (CI outside ±0.02); the other five are inconclusive.

## Frozen probe arms vs MiniRocket (sign check vs paper 1's 3.9–9.6 pt deficit)
- Pretrained linear probes are below MiniRocket at both budgets, same direction as paper 1:
  - 5 per class: deficits 5.0 pt (Chronos-Bolt) to 9.3 pt (UniShape) — mean 6.9 pt.
  - Full data: deficits 3.6 pt (Chronos-Bolt) to 6.7 pt (MOMENT-base, UniShape) — mean 5.1 pt.
- Combined range 3.6–9.3 pt overlaps paper 1's 3.9–9.6 pt: consistent, no contradiction.
- Random-initialised probes are far below both ROCKET arms: over all five models × two budgets the
  random probe averages 0.124 accuracy *below MR-Hydra* (`\numRandomProbeMinusMrhydraMean` = −0.124;
  that macro's reference is MR-Hydra, not MiniRocket).

## Cost
- CPU core-hours, upper bounds measured on a shared host (so exclusive cost is at most these):
  MiniRocket 29.1 (MR-Hydra 57.3); MiniRocket is CPU-only, never a GPU-hours entry.

## Warnings
- make_assets `--strict` exit 0; missing cells: None; missing numbers: None.
- `runs/runlog.jsonl` (and the E4 lines of `experiments/results.jsonl`) are committed at `da3c107`;
  `paper/generated/` and `reports/equivalence/` were regenerated against it.
- Not wired yet (paper-side, not generated): `tab_minirocket_pairs` is not `\input` in
  `paper/main.tex`, and the prose still says "of the six" equivalence comparisons (now 22 in five
  families). Flags for the orchestrator.
