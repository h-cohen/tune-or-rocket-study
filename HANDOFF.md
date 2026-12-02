# Handoff — 2026-12-01 (paper v5 done; resume only on the user's word)

Previous handoffs: 2026-11-28 resume task and the 2026-11-30 post-run/E2c/fact-check session — both
DONE (details: `experiments/agent_logs/orchestrator.log`, `RESEARCH_STATE.md`, git log).

## State in one paragraph
Phase 1 exploratory experiments are COMPLETE (E2b + recovery, E2c; every reported arm 3 seeds for all
5 FMs; `make_assets --strict` exit 0; assets @ `a989831`, runs @ `57c9754`). The user authorized the
paper pass on 2026-12-01: Claude revised `paper/main.tex` to v5 (`55d1ee3` + follow-up) per fact-check
r2; fact-check r3 (`experiments/reviews/paper_r3.md`, mimo-v2.6-pro) found BUILD ok (4 body pages, 0
LaTeX errors) and 0 wrong facts in the changed sentences; its 3 minor items were then fixed (not
re-checked). `PAPER_EVIDENCE.md` claims matrix now holds the current numbers.

## Read first
`RESEARCH_STATE.md`, `PAPER_EVIDENCE.md` (claims matrix + "Missing inputs"),
`experiments/reviews/paper_r3.md`, `paper/main.tex`, `paper/generated/provenance.md`.

## Update 2026-12-01 (late): items 1-3 DONE via opencode agents
Baseline configs: `paper/baseline_configs.md`; citations: `experiments/reviews/citation_check_r4.md`
(related-work sentence fixed in main.tex); housekeeping (refs.bib, fix3 note) done; fact-check r4
`experiments/reviews/paper_r4.md`: 4 body pages, 0 wrong facts, 3 major reviewer-risk items (scope of
claim on 20 datasets; parity claims need TOST/power; baselines are own re-implementations). Minor
r4 wording items applied after r4 (not re-checked); appendix float order still open. Venue: TMLR or lower.

## Update 2026-12-02: paper v9
Equivalence/power analysis (`reports/equivalence/`) wired into `make_assets.py` (`\numEquiv*`, `tab_equiv`,
appendix B); "parity" wording replaced by "no detectable difference"; MR-Hydra arm validated against aeon
(18/18 cells identical, `reports/baseline_validation/summary.md`; no official RocketPFN code exists).
Fact-check r5 (`paper_r5.md`): 1 wrong fact ("six such comparisons") fixed; build r7: 4 body pages, 0 errors,
0 overfull, appendix order correct. Trimmed for space: auer2025 sentence in Related work, Spearman rho values,
from-scratch note in Limitations. Open: abstract still unscoped ("on 20 UCR datasets"); TMLR needs the
preregistered confirmatory study (needs user authorization + spec); final full r8 fact-check of v9 not run.

## Open items before submission (in order, original list)
1. r2 item 11: baseline configurations ("both at their published defaults") are not recorded. Delegate
   an agent to record the exact MR-Hydra and RocketPFN configs/versions used into provenance (or the
   sentence is reworded).
2. r2 items 10 and 12 (citations): confirm `dempster2023hydra` supports the MultiRocket-Hydra variant
   run; read the two related-work papers (`isiacik2026random`, `jain2026bigmodels`) and quote their
   conclusions precisely. Remove the editorial notes that print from `paper/refs.bib`.
3. r2 item 14: one record line in `experiments/reviews/paper-assets_fix3.md` §4 noting the E2c rerun
   superseded its rank recomputation (agent; outside Claude's write scope).
4. Optional: add C2's new fact (MOMENT-large significant at five per class, p 0.014/0.018) to the text.
5. Final r4 spot check (build + full fact-check) after items 1–4, then the user's submission decision.

## User decisions pending
Submission decision (workshop venue); prereg (TMLR) decisions: margin δ, dataset set, H1 framing,
models; TabPFN v3.5 arm; TIGER; Mantis corpus size; UEA HC2 convention.

## How to run agents (unchanged)
`opencode run --auto -m <slug from AGENT_ROUTING.md> --title <t> -f <prompt file> "Follow the
attached instructions exactly." > experiments/logs/<t>.out 2>&1`, detached with nohup for long jobs;
reviewer for paper fact-checks: `opencode-go/mimo-v2.6-pro`; template prompt
`experiments/specs/next-04-paper-factcheck.prompt.md` (r3 prompt pattern: verify previous round's
items + changed sentences).

## Escalate/stop if
A fact-check finds a claim contradicted that cannot be fixed by quoting current assets; any request to
read the official test split; any new experiment (needs a spec + user authorization).

## Update 2026-12-02 (late): paper v13 released
- Authors: Hadar Cohen and Raja Giryes. Final fact-check r9 (`experiments/reviews/paper_r9.md`): 4 wrong facts, 3 fixed
  in v13 (`9bef13f`), the fourth (empty repo URL) resolved by the release push; changed sentences re-checked OK.
- Repos: this study repo is now `github.com/h-cohen/tune-or-rocket-study` (private; all branches pushed, keeps
  advisor note and full history). Public release `github.com/h-cohen/tune-or-rocket` = one squashed commit `5ca1876`
  (code, splits, run log, paper sources; no agent/advisor files; `advisor/` gitignored there). Local release clone:
  `/mnt5/home/hadar/tune-or-rocket-release`; re-sync paper with `/mnt5/home/hadar/release_sync.sh`.
- Deliverables (v13) live in this repo: `deliverables/paper.pdf`, `deliverables/arxiv_source.tar.gz`,
  `deliverables/advisor_note.pdf`. Nothing is written outside the repo folder.
- Open: `tests/test_probes.py::test_timeout_includes_partial_progress` failed once in the release (passed the run
  before; likely flaky, not diagnosed); acknowledgement/funding statement (user); cite paper 1 once it has an arXiv id;
  arXiv submission (user).
