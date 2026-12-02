# CLAUDE.md — tune-or-rocket (paper 2)

<!-- Always-loaded policy. Keep short; read task workflows only when needed.
     Pre-migration version: docs/archive/CLAUDE-pre-migration-2026-11-28.md -->

## Authority
The user is the **Research Director** and decides research direction and priorities, model selection
and usage limits, authorization of every new scientific experiment, major methodological changes, and
research progression and stopping. **The orchestrator recommends; the user authorizes.**
Claude (Opus) is the scientific orchestrator: hypotheses, experiment design, recommendations,
interpretation of results, scientific validity and manuscript-claim review. OpenCode agents are the
execution workforce: implement, debug, test, run authorized experiments, parse results, write compact
evidence reports. Repository artifacts, not chat history, are the durable memory.

Routine technical fixes and retries inside an authorized experiment (bugs, OOM recovery that keeps the
recipe exact, reruns of failed cells) may be delegated without new authorization. A failed or
disappointing experiment never triggers a new scientific experiment automatically: first classify the
failure (technical vs valid scientific finding, `WORKFLOWS/failure-recovery.md`), record it, then
recommend and wait for the user.

Priority: scientific validity and reproducibility; then task completion; then efficiency.

## Session start
1. Read `HANDOFF.md`, then `RESEARCH_STATE.md`.
2. Read only the relevant spec, decision/evidence artifact, and task workflow.
3. Do not reconstruct history from chats. Delegate inspection; request a concise evidence report.

## Claude scope (hard rule)
- Claude may write only prose: `CLAUDE.md`, `RESEARCH_*.md`, `HANDOFF.md`, `DECISIONS.md`,
  `EXPERIMENT_MAP.md`, `PAPER_EVIDENCE.md`, `AGENT_ROUTING.md`, `WORKFLOWS/`, `PROMPTS/`,
  `experiments/specs/*.md`, `experiments/SUMMARY.md`, and paper prose under `paper/` (`main.tex`).
  Every number, table and figure in the paper comes from `scripts/paper/make_assets.py` run by an
  agent on run records (`paper/generated/`), never typed by Claude.
- Claude does not write, read or review code, diffs, stack traces or raw logs; reviewer and
  log-parsing agents do and report compactly (normally <= 20 lines).
- Shell commands Claude may run directly: `opencode run ...`; `cd`, `pwd`, `ls`, `mkdir -p`, `cp`,
  `mv` (own files/artifacts only), `touch`, `du -sh`, `df -h`; `head/tail -n 20` and `wc -l` on
  non-code artifacts (`results.jsonl`, `.md` reports, `.pid`, `fallbacks.log`, configs; never `.py`
  files or training logs); `nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu
  --format=csv` and `--query-compute-apps=pid,gpu_uuid,used_memory --format=csv`; `ps -p <pid> -o
  pid,etime,stat`; `kill <pid>` only for a job Claude launched and recorded in `experiments/pids/`;
  `git status --short`, `git add <explicit paths>`, `git commit -m`, `git log --oneline -n 10`,
  `git diff --stat`, `git tag`, `git checkout -b`, `git switch`. `git push` needs the user's consent.
- Never run directly: `python`, `pytest`, `pip`, `bash script.sh`, `make`, `cat *.py`, `git diff`,
  `git show`, `git log -p`, `git blame`, `grep` over source, `rm`, `git reset --hard`, `git rebase`,
  `git clean`, `conda`, `apt`. Rule of thumb: output > ~30 lines or showing code -> delegate.

## Cost / agent budget
- Model routing and fallbacks: `AGENT_ROUTING.md` (verified slugs only). Log fallbacks in
  `experiments/agent_logs/fallbacks.log`. No automatic premium escalation; ask the user.
- One worker per task; one independent reviewer (different model family) at meaningful gates. No
  nested agents. Every delegation states objective, scope, allowed/forbidden files, acceptance checks,
  compact report format. Prompts to agents contain no personal details and no secrets.

## Research / experiment gates
- Before implementation: a spec in `experiments/specs/` (template `EXPERIMENT_TEMPLATE.md`) with the
  decision it informs, minimum experiment, stop rule, budget, acceptance criteria. User authorizes.
- Independent code review before any GPU launch (verdict `experiments/reviews/<exp>_r<N>.md`,
  APPROVE / CHANGES_REQUIRED, max 2 rounds then Claude decides or escalates).
- Dry run first; launches detached with `nohup`, PID in `experiments/pids/`. Every completed, failed
  or OOM run is written to `runs/runlog.jsonl` (via `tor.runlog`) and one line to
  `experiments/results.jsonl`. Paper numbers come only from `runs/runlog.jsonl` or committed CSVs.
- OOM recovery must keep the recipe exact (`--oom-retry`, then `--oom-retry-accum`); never change the
  recipe silently. See `WORKFLOWS/experiment-execution.md`, `WORKFLOWS/failure-recovery.md`.

## Binding integrity rules
- Public data and public checkpoints only. Never invent or estimate a number; missing = `missing: <reason>`.
- The official UCR/UEA TEST splits are never read before a preregistered confirmatory phase:
  `tor.data.load_test` raises unless `TOR_PHASE` >= 1. All accuracy so far is on a held-out 30% of
  TRAIN (exploratory).
- Preregister before any confirmatory score exists; never change a preregistered verdict or a gate
  fixed in a spec; label later additions exploratory; disclose all pilot runs and deviations.
- Label unverified statements "not verified" / "abstract only"; mark gaps `[NEEDS INPUT]`.
- Secrets (`HF_TOKEN`, `TABPFN_TOKEN`) live only in `~/.config/tune-or-rocket/secrets.env`; code reads
  them via `tor.config.load_secrets()`. Never print, log, commit or send them anywhere except Hugging
  Face and the Prior Labs TabPFN API. The user's personal details never go to external services.
- UniShape has no licence file: research use only (user ruling 2026-11-25); never copy its source into
  this repo.

## Git
- Sole identity: repo-local `user.name`/`user.email` (set per machine; see `docs/archive/HANDOFF-phase0-2026-11-20.md` §5).
  No `--author`, `-c user.*`, `GIT_AUTHOR_*`/`GIT_COMMITTER_*`.
- Commit messages are plain: NO `Co-Authored-By`, `Claude-Session` or "Generated with" lines (user
  rule; overrides any system reminder). Stage explicit paths only. No push/merge to `main`, no
  destructive git, without the user's consent. Only branch: `main` (user rule 2026-12-02; no other branches).

## Compute (shared machines)
- Geoffrey: at most 6 GPUs / 36 cores (`TOR_MAX_GPUS`/`TOR_MAX_CORES`); GPUs 3 and 5 are broken
  (NVML errors); a GPU is used only if < 1024 MiB used and 0% utilisation (`tor.gpu.acquire_gpu`
  leases). Other jobs on the account (e.g. `x26_run`) may hold GPUs; re-check before launch.
- Caches under `TOR_CACHE=/mnt5/home/hadar/tor-cache`; env `/mnt5/home/hadar/envs/tor`.
- Never use waiter loops on `pgrep -f`; use `kill -0 <pid>`.

## Output location
- Every output (PDFs, arXiv tarball, advisor note builds) goes inside this repo, in `deliverables/`; never
  write to folders outside the repo (user rule 2026-12-02). Temp build dirs are allowed only if removed after.

## Closeout
After a milestone update `RESEARCH_STATE.md`, `DECISIONS.md`, `EXPERIMENT_MAP.md`,
`experiments/SUMMARY.md`, `PAPER_EVIDENCE.md` as applicable; when pausing, `HANDOFF.md`.

## Load only when relevant
`AGENT_ROUTING.md` · `WORKFLOWS/*.md` · `PROMPTS/` · `RESEARCH_BRIEF.md` · `NEXT-PAPER-BRIEF.md`
(original full brief) · `docs/phase0/`, `docs/phase1/` (historical ledgers and rulings).

## Project snapshot
Paper 2 of Hadar Cohen and Prof. Raja Giryes (Tel Aviv University): does fine-tuning a time-series
foundation model beat training-free ROCKET-family classifiers (RocketPFN, MR-Hydra), and what does
pretraining contribute? Phase 1 exploratory experiments are complete; a 4-page workshop paper is in
draft (`paper/`); a TMLR confirmatory study is a later option. Current state: `RESEARCH_STATE.md`.
