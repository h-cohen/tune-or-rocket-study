Implementer agent, git repo /mnt5/home/hadar/tune-or-rocket, branch phase1-pilot (do not switch, push, merge, dispatch sub-agents, or launch GPU jobs). Never read or print secrets.
Two tasks, in this order, separate commits.
A. Read experiments/specs/phase1-signal2.md "Addendum 2026-11-27 — E2b" and implement it in tor/signal/signal2.py (`--only E2b`): moment-large and unishape, both budgets, 20 datasets, arms head, lora, full (+ derived ft_tabpfn) for seeds 0,1,2 and probe for seeds 1,2, using the pilot cell semantics and recipe (tor/signal/pilot.py run_cell, same lr per arm, same epoch rule). Existing ok cells with identical config must be reused (no rerun); existing keys/hashes unchanged. Report the exact new cell count. TDD (plan count, reuse, no collisions).
B. scripts/paper/make_assets.py, per experiments/reviews/paper_r1.md items 7, 9, 21-relevant and consistency:
  - one seed-mean pairing definition for ALL probe-gain numbers (\numProbeGain* and \numProbeRand* and tab_pretrain must agree; drop duplicate macro families, keep \numProbeRand*); test that tab_pretrain gain == macro.
  - add per-model random-probe minus MR-Hydra means (\numRandomProbeMinusMrhydra<Model><Budget>) and Spearman p-values (\numSpearmanBestFmNTrain<Budget>P).
  - table captions: no internal experiment codes (E1, E1b, E1c, E2...); plain words.
  - tab_main must include head and LoRA for all five models once E2b exists (generic over models present; --strict fails if any model lacks an arm the table shows).
  - remove editorial notes from paper/refs.bib `note` fields that are reviewer/provenance notes (keep a plain "Model card" howpublished for Chronos-Bolt; cite MultiRocket-Hydra via the Hydra paper entry only, delete the separate multirockethydra entry).
Do not regenerate assets with --strict yet (E2b cells not run); unit tests must pass.
Fast tests: TOR_CACHE=/mnt5/home/hadar/tor-cache /mnt5/home/hadar/envs/tor/bin/python -m pytest -m "not slow and not network" -q
Commit. Git: only repo-configured identity; no --author, -c user.*, GIT_* env; plain message, no trailers.
Reply with only:
STATUS: DONE | DONE_WITH_CONCERNS | BLOCKED
COMMITS: <shas>
E2B_CELLS: <count>
TESTS: <passed>/<total>
