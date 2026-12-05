# E4 — MiniRocket + ridge baseline (continuity with paper 1)

STATUS: AUTHORIZED 2026-12-04 by the Research Director (all four open questions answered: yes; frozen probes reported from existing arms; paper 1 cited with a placeholder id; no page limit, 5-6 pages allowed).

## Decision this experiment informs
Whether paper 2 can state, on the same 20 datasets and held-out split as every other arm, how
MiniRocket + ridge (paper 1's reference method) compares with (a) the fine-tuned FMs, (b) frozen-FM
probes, (c) MR-Hydra, (d) RocketPFN. Makes paper 2 a direct continuation of paper 1
("Frozen Time-Series Foundation Models Do Not Beat MiniRocket"): paper 1 asked frozen vs MiniRocket;
paper 2 asks fine-tuned vs the strongest ROCKET-family method, with MiniRocket as the anchor.

## Research question
1. Where does MiniRocket + ridge sit relative to RocketPFN and MR-Hydra (how much of the gap to
   fine-tuned FMs is already closed by the simplest ROCKET method)?
2. Does any fine-tuned FM beat MiniRocket + ridge at the full-data and five-per-class budgets?
3. Does paper 1's headline (frozen FMs trail MiniRocket) carry over to the frozen probes in this
   paper's setup (probe arm vs MiniRocket)?

## Hypothesis (stated before any score exists)
H1: MiniRocket + ridge <= MR-Hydra <= RocketPFN in mean accuracy at both budgets.
H2: Fine-tuned FMs that trail RocketPFN also trail or tie MiniRocket + ridge at five per class
    (paper 1 prior: frozen FMs trail MiniRocket by 3.9-9.6 points at n=5).
Exploratory: no verdict is fixed; the 20-dataset run is exploratory like all Phase 1 arms.

## Claim this experiment can support/refute
Adds a ROCKET-family ladder (MiniRocket < MR-Hydra < RocketPFN) and a paper-1 link claim. Cannot
support any confirmatory claim (held-out 30% of TRAIN only; official TEST untouched).

## Data and protocol
- Dataset/source: same 20 UCR datasets as Phase 1, public data via `tor.data`.
- Splits: identical train / held-out-30% splits and budgets (five per class, full) and the same
  seeds as the existing baseline arms. Reuse the split files; do not regenerate.
- Preprocessing: same as the MR-Hydra arm (same normalisation, same variable-length handling).
- Leakage controls: ridge strength chosen by internal CV / leave-one-out on the TRAIN part only;
  `tor.data.load_test` stays locked (`TOR_PHASE` < 1).

## Method
- Model: MiniRocket (aeon, ~10,000 kernels, default dilations) + RidgeClassifierCV, the paper 1
  recipe; log the aeon version and the exact alpha grid. Prefer the exact paper 1 settings;
  paper 1 code is unavailable (DECISIONS 2026-11-20): use aeon MiniRocket defaults + RidgeClassifierCV with the paper 1 text recipe (kernel ridge, alpha grid logspace(-3,3,10), standardised features), and record every difference.
- Baselines: nothing new to train other than this arm; compare against existing run records
  (MR-Hydra, RocketPFN, FM full fine-tune, probe arms) from `runs/runlog.jsonl`.
- Metrics: held-out accuracy per dataset and seed. Same paired tests as the existing assets
  (Holm-corrected sign-flip, BCa intervals, ranks/CD, equivalence/TOST) via `make_assets.py`.

## Parameters and seeds
- Fixed: kernels, alpha grid, normalisation as above.
- Search: alpha only (internal).
- Seeds: same 3 seeds as the other arms (MiniRocket is near-deterministic; seeds control
  support-set draws at five per class).

## Compute/runtime budget
- Hardware: CPU only, <= 36 cores. Reviewer measured ~7 CPU core-hours (ElectricDevices full-data cell 465 s at 12 threads); estimate corrected 2026-12-05.
- Max runtime: 2 h wall clock. No GPU.

## Sanity checks
- (Superseded 2026-12-05, orchestrator ruling: paper 1 code and tables are unavailable, so the check is run post-hoc: MiniRocket vs the frozen-probe arms should show frozen FMs below MiniRocket, consistent in sign with paper 1; and the arm must match aeon exactly, 36/36 cells.) Original: reproduce a paper 1 number: on the datasets shared with paper 1 at n=5, MiniRocket mean accuracy
  should be close to paper 1's per-dataset values (report the difference; a large gap is a bug flag,
  not a finding).
- MiniRocket <= MR-Hydra on most datasets (MR-Hydra includes MultiRocket features).
- Non-empty record for all 20 datasets x 2 budgets x 3 seeds.

## Acceptance criteria
- 120 completed records in `runs/runlog.jsonl` (via `tor.runlog`) + lines in `experiments/results.jsonl`.
- `make_assets.py --strict` exit 0 with the new arm; macros, tables, ranks, equivalence regenerated.
- Independent code review before launch (`experiments/reviews/e4_r1.md`, different model family).

## Minimum discriminating experiment / information gain
It is the smallest arm that completes the ROCKET ladder and links the two papers: one CPU method,
same splits, no new FM training. A larger experiment (more datasets, UEA, MONSTER) is not needed for
the workshop paper; it belongs to the TMLR confirmatory design.

## Failure / stop conditions
- Technical failure (bug, missing split): fix and rerun inside this authorization.
- Sanity check against paper 1 fails by more than a small margin: stop, classify per
  `WORKFLOWS/failure-recovery.md`, report; no new experiment without authorization.

## Exact commands
To be written by the implementing agent, mirroring the MR-Hydra arm's launch (dry run first,
detached `nohup`, PID in `experiments/pids/`).

## Expected artifacts
Run records, `reports/` summary of the arm, regenerated `paper/generated/`, provenance entry.

## Implementation contract
- Allowed files: new baseline module/arm following the MR-Hydra pattern, its tests, `make_assets.py`
  extension, `paper/baseline_configs.md`, run records.
- Forbidden: splits, existing run records (append-only), the TEST split, secrets.
- Required checks: unit test on a tiny dataset, dry run, MR-Hydra-style validation against aeon
  directly (identical cells), strict assets.
- Definition of done: acceptance criteria met; report <= 20 lines.

## Paper changes after the run (Claude prose only, numbers via macros)
- Add MiniRocket + ridge row/arm to the main comparison table, rank figure and cost table.
- Intro/related work: state paper 1 explicitly as the predecessor and its finding.
- Title/abstract: frame as "fine-tuned vs the ROCKET family, from MiniRocket to RocketPFN".
- Cite paper 1 once it has an arXiv id (open item in `HANDOFF.md`).
- Page budget: workshop paper is 4 body pages; adding the arm may force trimming.

## Open questions for the Research Director
1. Authorize E4 as specified (CPU only, 20 datasets, same splits, 3 seeds)?
2. Also re-run the five frozen-probe vs MiniRocket comparison from paper 1 here, or just cite paper 1?
   (Recommend: just report the existing probe arms against MiniRocket; no new FM runs.)
3. Paper 1 name/arXiv status for citation.
