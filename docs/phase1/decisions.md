# Phase 1 decisions (2026-11-23)

User decisions:
- Venue: TMLR.
- Primary training-free baseline: RocketPFN (ROCKET+TabPFN). MR-Hydra is also run (see ruling 1).
- TabPFN: local v2.5 now; switch to hosted v3.5 about one week later (after the Prior Labs quota resets on 2026-12-01).

Agent rulings (user delegated; each with what it costs if wrong):
1. Run both RocketPFN and MR-Hydra. RocketPFN is the preregistered primary for equivalence and win/loss tests; MR-Hydra is a secondary arm, and HC2 published results are a 100%-budget reference only. Why: MR-Hydra is cheap (Phase 0 CPU timing: 28.76 s wall at the FITS shape, 512 series) and a TMLR reviewer will ask for the strongest classic training-free method. Cost if wrong: small extra CPU time.
2. Pilot models (span family and size, licence-clean):
   - mantisv2 (classification, 4.19M params, Apache-2.0, pretrained on synthetic data only: no UCR/UEA exposure)
   - moment-base (general, 109.6M, MIT, UCR/UEA train splits in pretraining)
   - chronos-bolt-base (forecaster, 205.3M, Apache-2.0, UCR/UEA inclusion not documented)
   UniShape is out of the pilot (no licence; still the user's decision for the main study). Mantis-8M is replaced by mantisv2 because mantisv2's synthetic-only pretraining gives a clean "pretraining vs scratch" contrast without UCR exposure. All three are ok in every mode at the FITS shape on an 11 GB RTX 2080 Ti. Cost if wrong: one family member swapped later; pilot results for it are pilot data anyway.
3. TIGER: include it as a secondary training-free arm only if its public code and weights run reproducibly in our harness; otherwise cite it and record the reason for exclusion. Its code availability was not checked in Phase 0 (to check first in Phase 1). Why: it is reported above HC2 on 142 UCR (arXiv 2610.06156, not verified by us), so omitting it without a reason is a reviewer target. Cost if wrong: one extra arm's engineering.
4. TabPFN v2.5 to v3.5 switch: the pilot keeps v2.5 records; v3.5 runs are added as a separate arm label, never overwriting v2.5. Which version is confirmatory is fixed in the preregistration (Phase 2), after both have pilot data. Hosted v3.5 sends public UCR/UEA data to Prior Labs (allowed: public data; no personal data).

## 2026-11-24: angle after the signal check
User decision ("go with 1"): the paper leads with the controlled comparison of fine-tuned FMs against RocketPFN across label budgets, with measured cost. The weight-statistics decomposition is dropped as a headline contribution: under the rule committed before the run, the signal check failed S1 (`reports/signal/verdict.md`). Pretrained vs random stays a secondary result, and the statistics-matched controls may be reported only as exploratory pilot data.
Why: in the pilot, RocketPFN matched or beat fine-tuned mantisv2 on all 6 datasets at 100% (4 wins, 2 ties). Pretraining added 0.0858 mean accuracy at 100%, below the 2 × seed-spread bar. Exploratory pilot data; not confirmatory.
Publishability bar for TMLR (agent ruling): breadth and rigour carry the paper, so the main study needs (a) the full equal-length UCR set plus UEA, (b) at least 3 FMs with head, LoRA and full fine-tuning, (c) preregistered equivalence tests against RocketPFN, (d) measured cost Pareto fronts. Cost if wrong: a null result judged too incremental; mitigated by the breadth and the cost analysis.
