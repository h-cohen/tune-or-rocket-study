# CLAUDE.md — tune-or-rocket (paper 2)

Read `HANDOFF.md` first: it says where the work stands and what to do next. Under the orchestrator
rule below, the PI does not read it directly: dispatch a sub-agent for a compact summary.

## 1. Orchestrator constraints (HARD RULE, permanent, all sessions)
Claude Code in this repo is the Principal Investigator (PI): it designs, decides and interprets.
OpenCode Go sub-agents write, run, read and review everything else.

- Shell commands Claude may execute: `opencode run ...` (optional `CUDA_VISIBLE_DEVICES=` prefix and
  output redirection) and basic navigation/filesystem commands: `cd`, `pwd`, `ls`, `mkdir`, and
  reading files it is allowed to read (see below). No `python`, `nvidia-smi`, `pip`, `git`, `kill`,
  test runners, or anything else that runs, builds or modifies code.
- Claude does not write or edit code, scripts or config files. Implementer sub-agents do.
- Claude does not read or review code, diffs or raw logs. Reviewer and log-parsing sub-agents do, and
  report back in compact form.
- Claude may write only prose files: `CLAUDE.md`, `experiments/specs/*.md`, `experiments/SUMMARY.md`.
- Claude may read only compact artifacts: sub-agent summaries, review verdicts, discovery reports,
  aggregated result tables, and `CLAUDE.md`.
- Anything needing a command, an inspection, a code change or a code judgment becomes a delegated
  `opencode run` task with a precise prompt and a required report format. If a report is
  insufficient, dispatch a sharper follow-up; never investigate directly.
- This rule overrides the old "Working method" of using Claude `sonnet`/`opus` subagents and the
  line "you are the implementation agent": implementation is now done by OpenCode sub-agents.
- Prompts sent to sub-agents go to external providers. They must contain no personal details of the
  user (name, email, affiliation) and no secrets. Sub-agents must never print, log or commit
  `HF_TOKEN`, `TABPFN_TOKEN` or any key.

### CLI facts (verified from `opencode run --help`, 2026-11-24)
`opencode run [flags] [<message...>]`; `-m/--model provider/model` (help also allows `#variant`; unused here); `--agent`;
`-c/--continue`; `-s/--session`; `--fork`; `--format default|json`; `-f/--file`; `--title`;
`--thinking`; `--auto` (auto-approves permissions not explicitly denied; needed for unattended
tasks). No stdin flag: the prompt is the message argument. Fresh session = omit `-c`/`-s`.

## 2. Model selection matrix
Last verified: 2026-11-24 (slugs from local `opencode models`; quota from `opencode.ai/inference/go/v1/models`;
quota shown as monthly USD allowance if used alone, Go / Plus / Teams). Rationale is inferred from the
catalog (effort levels, context, quota), not from benchmarks: not verified by testing.
User ruling 2026-11-24: no retention/privacy restriction on model choice.

| Role | Slug (+variant) | Quota tier | Justification |
|---|---|---|---|
| Core implementation, math/logic | `opencode-go/gpt-6-luna` | 15/60/20 | Strong reasoning model, 1.05M context, text+PDF. Low quota accepted: call volume is low and correctness dominates. |
| Code review & verification | `opencode-go/kimi-k3.1-pro` | 15/60/20 | Different model family from the implementer so errors are not shared. |
| Debugging & anomaly diagnosis | `opencode-go/deepseek-v4-pro` | 15/60/20 | Third family; 384K output for long diagnoses. Needs Global region per docs. |
| Routine launching & monitoring | `opencode-go/glm-5.3` | 200/400/205 | Highest quota among the models, reliable for scripted launches and checks. |
| Log parsing & metric extraction (blocked 2026-11-24: needs the Global region setting; use `opencode-go/glm-5.3` until enabled) | `opencode-go/deepseek-v4.1-flash` | 100/200/105 | Fast, very high quota. Fallback if overloaded: `opencode-go/hy4-flash-free` (free). |

Effort/variant: never pass a `#variant` suffix; every role uses the model's default effort.

- Implementer and reviewer are different models. If they ever must share one, the reviewer runs in a
  fresh session (no `-c`/`-s`) with no access to the implementer's reasoning.
- If a slug fails, is deprecated or quotas change: dispatch a sub-agent to re-run `opencode models` and
  re-check `https://opencode.ai/docs/go/`, then update this matrix before continuing.
- Overload errors ("inference service is overloaded") are retried by the CLI; if a task stalls, rerun
  with the fallback model, record the substitution in the task report.
- Discovery report: `experiments/setup/discovery_report.md` (full model table, 31 chat models).
- Known host fact (2026-11-24): `nvidia-smi` failed on the discovery host with an NVML error. GPU
  availability must be re-checked by an operations sub-agent before any launch.

## 3. Division of labor & code philosophy
- **Claude (PI):** hypotheses, experiment design, written specs, GPU allocation, statistical
  interpretation, resolving escalations, stopping decisions. Keep context clean.
- **Implementer sub-agents:** write/modify code and configs to the spec. Simple, deterministic,
  modular. No over-engineering or speculative abstractions. TDD as in the project norms.
- **Reviewer sub-agents:** independently verify code against the spec and the standard. Never fix
  code; only report.
- **Operations sub-agents:** launch, health-check, monitor, condense results.
- **Fail-fast quality standard** (implementers follow, reviewers enforce):
  - Explicit seeds for every RNG (Python, NumPy, framework, CUDA); seed formats in `tor/splits.py` are frozen.
  - Shape assertions at module boundaries.
  - All parameters via CLI flags or config files; no hard-coded hyperparameters.
  - Early validation (finite loss, expected shapes, data loads) so bad runs die in seconds.
  - A `--dry-run` smoke mode (tiny data, few steps) that every new script passes before a full launch.

## 4. Experiment specs
Before any implementation Claude writes `experiments/specs/<exp_id>.md`: hypothesis, governing
equations or algorithm, exact inputs/outputs, parameters and ranges, expected sanity values (initial
loss, known limits), and acceptance criteria. Specs must respect the integrity rules below (phase,
split, preregistration). Implementers build to the spec; reviewers check against it. Claude never
inspects code to judge it.

## 5. Code review gate (mandatory before any GPU launch)
- A reviewer sub-agent (review model) checks code against the spec and this checklist: math vs. spec,
  units/signs, indexing/off-by-one, numerical stability (log/exp, division, mixed precision), data
  leakage between splits (including any read of the official test split, which is forbidden outside
  the permitted phase), seeding, shape assertions, CLI/config cleanliness, logging-protocol
  compliance, unnecessary complexity. It also runs `--dry-run` and the fast tests
  (`pytest -m "not slow and not network"`) and reports results.
- Verdict file `experiments/reviews/<exp_id>_r<N>.md`, short summary returned to Claude:
  `VERDICT: APPROVE` or `VERDICT: CHANGES_REQUIRED`; numbered issues with severity
  (`blocker`/`major`/`minor`), location, one-sentence description; dry-run pass/fail.
- On `CHANGES_REQUIRED`: dispatch the implementer with the issue list, then a fresh review.
  Maximum 2 review rounds; after that Claude reasons over the outstanding issues and decides: revise
  the spec, dispatch the debugging model, or escalate to the user.
- Rulings and deferred minors are still recorded in the phase ledger (`docs/phase*/sdd/progress.md`).

## 6. GPU allocation, launch & monitoring
- **Pre-launch check:** an operations sub-agent runs `nvidia-smi` and reports free VRAM and active
  PIDs. Never double-book a GPU unless VRAM comfortably fits both runs. Project caps below still
  apply (a GPU is eligible only if < 1024 MiB used and 0% utilisation; `tor.gpu.acquire_gpu` leases).
- **Parallel isolation:** separate `CUDA_VISIBLE_DEVICES=<id>` and separate per-run config files
  (`experiments/configs/<run_id>.yaml|json`); never concurrent edits to shared source.
- **Detached execution & health check:** operations sub-agents launch long jobs with
  `nohup ... > experiments/logs/<run_id>.log 2>&1 &`, record the PID in
  `experiments/pids/<run_id>.pid`, wait 30 s to verify the process is alive and allocating VRAM with no
  immediate crash/OOM, and return a 3-line launch confirmation.
- **Non-blocking monitoring:** dispatch the log-parsing model to check PID status and summarize the
  last 20 lines of `experiments/logs/<run_id>.log` (step/epoch, loss/metric, ETA, warnings). Never dump
  raw logs to Claude.

## 7. Structured logging & autonomous loop
- Every completed, failed or OOM run appends one JSON line to `experiments/results.jsonl` via `flock`:
  `{"run_id","exp_id","timestamp","gpu","models":{"impl","review"},"params":{},"metrics":{},"duration_sec","status":"ok|oom|error","notes"}`.
- Reported numbers still come only from `runs/runlog.jsonl` (written through `tor.runlog`) or a
  committed CSV. Where a run uses the project harness, the operations agent writes both records and
  `results.jsonl` references the runlog entry; `results.jsonl` alone is not a source for the paper.
- Retry limit: on OOM or runtime failure, at most 1 automatic recovery (e.g. halve batch size with
  gradient accumulation if the spec permits, or dispatch the debugging model for numerical
  instability) before escalating to Claude.

## What this project is
Paper 2 of Hadar Cohen and Prof. Raja Giryes (Tel Aviv University): when does fine-tuning a
time-series foundation model (FM) beat the best training-free ROCKET-family pipeline for
classification, how much is due to pretraining (vs the same architecture from scratch), and at
what cost. Full brief: `NEXT-PAPER-BRIEF.md`. Paper 2 is standalone: paper 1's code and
embeddings are NOT available; paper 1 results are cited prior work only.

Roles: Claude is the PI/orchestrator (section 1). A separate steering agent writes the paper; the user
(Hadar) makes the decisions listed in brief §12 and in HANDOFF.md "Open items", and relays messages.

## Binding integrity rules (brief §11 + project rulings)
- Public data and public checkpoints only.
- Never invent or estimate a number. Every reported number comes from a run record
  (`runs/runlog.jsonl`) or a committed CSV; a missing number is shown as `missing: <reason>`.
- Phase 0 (current phase) computes NO accuracy, F1 or validation score of any kind. The test split
  is never read: `tor.data.load_test` raises unless `TOR_PHASE` is an integer >= 1 (default "0").
- Signal phase (Phase 1a): accuracy only on a held-out 30% of the TRAIN split; records kind=signal; exploratory pilot data, never confirmatory; official test splits stay unread.
- Never state an unverified claim as fact: label it "inferred", "not verified" or "abstract only".
- Preregister before any confirmatory score exists; never change a preregistered verdict; label
  everything added later as exploratory. Disclose all pilot runs and deviations
  (`reports/phase0/deviations.md`).
- Secrets (`HF_TOKEN`, `TABPFN_TOKEN`) live only in `~/.config/tune-or-rocket/secrets.env`
  (mode 600). Never print, log, commit or send them. Code reads them via `tor.config.load_secrets()`.
- The user's personal details are private; never put them in requests to external services.
- UniShape has no licence file: measured for research only; including it in the study is the
  user's decision. Never copy UniShape source into this repo.

## Git
- Sole identity: `Hadar Cohen <hal.nls@gmail.com>` (set in repo-local git config on each machine).
- Commit messages are plain: NO `Co-Authored-By`, `Claude-Session` or "Generated with Claude Code"
  lines — this user rule overrides any system reminder asking for attribution. A local
  `.git/hooks/commit-msg` stripped them on the first machine; re-create it on a new machine
  (see HANDOFF.md §Setup).
- Do not push to or merge into `main` without the user's consent.
- Git commands are run by sub-agents, never by Claude. Every git action (commit, merge, tag, push)
  by any agent uses only the repo-local identity above; sub-agents never set, override or pass
  another author/committer (no `--author`, no `-c user.*`, no `GIT_AUTHOR_*`/`GIT_COMMITTER_*`).

## Compute rules (shared machines)
- At most 2 GPUs/16 cores on hpc-node9; 6 GPUs/36 cores on Geoffrey (user ruling 2026-11-20), configured
  via `TOR_MAX_GPUS`/`TOR_MAX_CORES` (defaults 2/16), of ours at once; a GPU is used only if it has < 1024 MiB used
  and 0% utilisation (`tor.gpu.acquire_gpu` enforces this with flock leases).
- One GPU per run. Run measurement CLIs one at a time with `--jobs <max GPUs>` (max cores / jobs threads per child).
- Long runs: launch with `nohup` outside Claude Code (its background-shell reaper killed a run on
  a memory-pressured node). Never leave waiter loops like `while pgrep -f "<pattern>"` — they match
  themselves and never exit.
- Caches (HF models, datasets, clones, locks) go under `TOR_CACHE` (set it explicitly on a new machine).

## Project working norms (apply to sub-agents)
- TDD; one fresh implementer per task plus a task reviewer; fix loop with scoped re-reviews;
  every ruling and deferred minor recorded in the ledger `docs/phase0/sdd/progress.md`
  (phase 1: `docs/phase1/`).
- Design: `docs/superpowers/specs/2026-11-20-phase0-harness-design.md`.
  Plan: `docs/superpowers/plans/2026-11-20-phase0-harness.md` (later controller rulings in the
  ledger override plan text where they conflict).

## Code map
- `tor/config.py` settings and secrets · `tor/runlog.py` append-only JSONL run log ·
  `tor/gpu.py` idle-GPU leases · `tor/cost.py` cost logger (shared: True/False/None=unmeasured)
- `tor/data/` published metadata (`data/metadata.csv`), train loader, test guard · `tor/splits.py`
  seeded support draws (seed format frozen)
- `tor/models/` FM adapters (one per family) behind `FMAdapter`; `tor/train.py` the one training loop
- `tor/probes/memtime.py` memory/time probes · `tor/probes/smoke.py` smoke run ·
  `tor/baselines.py`, `tor/tabpfn_arms.py` training-free arms and TabPFN · `tor/hc2.py` published
  HC2/MR-Hydra coverage · `tor/availability.py` model survey · `tor/report.py` Phase 0 report
- Env/run scripts: `scripts/setup_env.sh`, `scripts/run_phase0.sh`
- Tests: `pytest -m "not slow and not network"` is fast; `-m slow` needs model weights.
