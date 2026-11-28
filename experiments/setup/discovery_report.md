# Discovery Report — 2026-11-24

## 1. Repository inspection

| Area | Finding |
|---|---|
| Primary languages | Python 3.11+; Bash; JSON/CSV/Markdown for data, splits, logs, and documentation |
| ML stack | PyTorch 2.14.1+cu126; Transformers 5.23.0; Hugging Face Hub; Accelerate; PEFT; Lightning/PyTorch Lightning; scikit-learn; Aeon; Chronos/GluonTS; TabPFN |
| Scientific stack | NumPy; Pandas; SciPy; scikit-learn; Matplotlib; Numba; joblib |
| Model-specific packages | mantis-tsfm; momentfm; chronos-forecasting; timesfm; toto-ts; reverso; TabPFN; pinned UniShape/NuTime checkouts in `TOR_CACHE` |
| Other frameworks | pytest; setuptools; Pydantic/pydantic-settings; OmegaConf; PyYAML |
| Not found | No JAX or TensorFlow runtime; no web/API framework; `jaxtyping` appears only as a dependency |

| Entry point | Purpose |
|---|---|
| `bash scripts/setup_env.sh` | Recreate the Python 3.11/CUDA environment and pinned model checkouts |
| `bash scripts/run_phase0.sh` | Resumable Phase 0 measurement driver; runs measurement CLIs sequentially |
| `python -m tor.probes.memtime` | Memory/time and FITS probes |
| `python -m tor.probes.smoke` | Smoke runs |
| `python -m tor.baselines` | Training-free baselines and local/hosted TabPFN arms |
| `python -m tor.report` | Render Phase 0 report and probe-grid CSV |
| `python -m tor.availability` | Model availability survey |
| `python -m tor.hc2` | HC2/MR-Hydra coverage |
| `python -m tor.signal.split` | Build signal-phase split artifacts |
| `python -m tor.signal.run` | Run exploratory signal phase |
| `python -m tor.signal.verdict` | Render signal verdict |
| `python -m tor.data.metadata` | Dataset metadata utility |

| Configuration mechanism | Details |
|---|---|
| `pyproject.toml` | setuptools package `tor`; Python `>=3.11`; pytest testpaths and `network`/`slow` markers |
| `requirements.lock` | Full pinned environment; Torch CUDA 12.6 build; model packages intentionally installed with `--no-deps` |
| `tor/config.py` | Dataclass settings from environment; fixed run-log path `runs/runlog.jsonl` |
| Environment settings | `TOR_PHASE` default `0`; `TOR_CACHE`; `TOR_MAX_GPUS` default `2`; `TOR_MAX_CORES` default `16` |
| Secret settings | `HF_TOKEN` and `TABPFN_TOKEN` loaded only from `~/.config/tune-or-rocket/secrets.env` |
| Run-driver settings | `PY`, `TOR_CACHE`, `JOBS`, `THREADS`, `GPU_MODEL`, `LOGS`, `TOR_MAX_GPUS`, `TOR_MAX_CORES` |
| Declarative config | No project YAML/JSON experiment-config system found; configuration is environment-, CLI-, and Python-based |

| Path | Status/content |
|---|---|
| `runs/` | Exists; contains append-only `runlog.jsonl` |
| `reports/phase0/` | Exists; deviations, HC2 coverage, literature, model availability CSV, probe-grid CSV |
| `reports/phase0.md` | Exists |
| `reports/signal/` | Exists; contains `verdict.md` |
| `docs/phase0/` | Exists; SDD briefs, reports, reviews, and ruling ledger |
| `docs/phase1/` | Exists; Phase 1 decisions, design notes, and SDD progress |
| `docs/superpowers/` | Exists; design specs and implementation plans |
| `data/` | Exists; contains `metadata.csv` |
| `splits/signal/` | Exists; seeded JSON split artifacts |
| `.superpowers/` | Exists; local SDD workspace |
| `experiments/` | Absent before this report; `experiments/setup/` created for this report only |

- Root `CLAUDE.md`: present.
- Root `HANDOFF.md`: present; describes Phase 0 state as of 2026-11-20.
- Current Git branch before report: `phase1-pilot`; working tree clean.
- Branch-rule mismatch: `CLAUDE.md` and `HANDOFF.md` refer to `phase0-harness`, while the checked-out branch is `phase1-pilot`.

### `CLAUDE.md` rules summary

- Read `HANDOFF.md` first.
- Use public data and public checkpoints only.
- Every reported number must trace to `runs/runlog.jsonl` or a committed CSV; missing values require `missing: <reason>`.
- Phase 0 computes no accuracy, F1, or validation score; test loading is guarded unless `TOR_PHASE` is an integer `>=1`.
- Signal-phase accuracy is limited to a held-out 30% of TRAIN, is exploratory, and never reads official test splits.
- Label unverified claims; preregister before confirmatory scores; never change a preregistered verdict; disclose pilots and deviations.
- Keep secrets only in the mode-600 secrets file; never print, log, commit, or transmit them; keep personal details private.
- UniShape has no licence file: research measurement only, inclusion is the user's decision, and its source must not be copied into the repo.
- Git identity is `Hadar Cohen <hal.nls@gmail.com>`; commit messages must not contain attribution trailers.
- Work on `phase0-harness`; do not push or merge into `main` without user consent.
- Compute caps: 2 GPUs/16 cores on hpc-node9; 6 GPUs/36 cores on Geoffrey; configure with `TOR_MAX_GPUS`/`TOR_MAX_CORES`.
- Use one GPU per run; eligible GPUs require `<1024 MiB` used and `0%` utilisation, enforced by flock leases.
- Launch long runs with `nohup` outside the Claude background reaper; avoid self-matching waiter loops; place caches under `TOR_CACHE`.
- Working method: Superpowers brainstorming → design → plan → subagent-driven development; TDD; fresh implementer plus task reviewer; record rulings in `docs/phase0/sdd/progress.md`; implementers/reviewers use `sonnet`, final/load-bearing reviews use `opus`.

## 2. GPU hardware

| Check | Result |
|---|---|
| `nvidia-smi` | Failed, exit 255: `Unable to determine the device handle for GPU0000:61:00.0: Unknown Error` |
| `nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv` | Failed with the same NVML/device-handle error |
| GPU count | Unavailable from the current host |
| GPU model | Unavailable from the current host |
| Total VRAM | Unavailable from the current host |
| Current VRAM usage | Unavailable from the current host |

- Current GPU hardware and usage are not verified.
- `HANDOFF.md` mentions historical RTX A6000 48 GB measurements on hpc-node9; this is not evidence for the current host.

## 3. OpenCode Go models

### Plan and quota rules

| Tier | Price | Included usage |
|---|---:|---|
| Go | $10/month | Lower-cost access; model-specific monthly allowances below |
| Go Plus | $40/month | Higher usage limits across the same models |
| Go Teams | $20/member/month; 2-member minimum | Per-member limits; $5/month higher than Go on every model |

- Paid models share one allowance per subscriber/member; switching models draws from the same allowance.
- Rolling 5-hour limit: 20% of monthly allowance, starting on first use.
- Weekly limit: 50% of monthly allowance; resets Monday at 00:00 UTC.
- Monthly allowance resets at the start of a new paid period.
- Free models remain usable after paid limits; optional Extra Usage can draw Console credits.
- Decision and embedding models are list-price with no Go discount: $10 Go, $40 Go Plus, $15 Go Teams monthly allowance.
- Per-model values below are monthly USD allowances if that model alone is used; they are not current remaining usage.
- `K` token values are rounded to the nearest 1K.
- Input legend: `T` text, `I` image, `V` video, `A` audio, `P` PDF.
- All 31 locally listed chat models advertise tool use and reasoning; effort controls vary by model.

### Exact locally listed chat identifiers

| Exact local ID from `opencode models` | Inputs | Context/output (K) | Reasoning effort(s) | Go / Plus / Teams monthly allowance (USD) |
|---|---:|---:|---|---:|
| `opencode-go/beam-free` | T | 1049 / 131 | low, medium, high, xhigh, max | Free |
| `opencode-go/claude-haiku-5-5` | TIP | 1000 / 128 | none, low, medium, high, xhigh, max | 15 / 60 / 20 |
| `opencode-go/deepseek-v4-pro` | T | 1000 / 384 | high, max | 15 / 60 / 20 |
| `opencode-go/deepseek-v4.1-flash` | TI | 1000 / 384 | low, high, max | 100 / 200 / 105 |
| `opencode-go/gemini-4-argon` | TIVAP | 1049 / 66 | low, medium, high | 30 / 120 / 35 |
| `opencode-go/glm-5.3` | T | 1000 / 131 | low, high, max | 200 / 400 / 205 |
| `opencode-go/glm-5.3-flash` | TIV | 1000 / 131 | low, high, max | 60 / 180 / 65 |
| `opencode-go/gpt-5.6-luna` | TIP | 1050 / 128 | none, low, medium, high, xhigh, max | 15 / 60 / 20 |
| `opencode-go/gpt-6-luna` | TIP | 1050 / 128 | none, low, medium, high, xhigh, max | 15 / 60 / 20 |
| `opencode-go/grok-4.7` | TIP | 500 / 500 | low, medium, high, xhigh | 15 / 60 / 20 |
| `opencode-go/hungerg-free` | TIV | 1000 / 66 | default | Free |
| `opencode-go/hy3` | T | 256 / 128 | none, low, high | 60 / 240 / 65 |
| `opencode-go/hy4` | TI | 1049 / 66 | none, high | 60 / 240 / 65 |
| `opencode-go/hy4-flash-free` | TI | 1049 / 66 | none, high | Free |
| `opencode-go/hy4-preview` | T | 1049 / 66 | none, high | 30 / 120 / 35 |
| `opencode-go/iceman-contributor-free` | T | 262 / 131 | default | Free |
| `opencode-go/kimi-k2.7-code` | TIV | 262 / 262 | default | 60 / 180 / 65 |
| `opencode-go/kimi-k3` | TIV | 1049 / 1049 | max | 15 / 60 / 20 |
| `opencode-go/kimi-k3.1-pro` | TIV | 1049 / 1049 | low, high, max | 15 / 60 / 20 |
| `opencode-go/longcat-2.5` | TI | 1000 / 262 | none | 60 / 240 / 65 |
| `opencode-go/mimo-v2.6-flash` | TIAV | 1049 / 131 | default | 60 / 120 / 65 |
| `opencode-go/mimo-v2.6-pro` | TIAV | 1049 / 131 | default | 15 / 60 / 20 |
| `opencode-go/minimax-m3` | TIV | 1000 / 131 | none | 60 / 180 / 65 |
| `opencode-go/minimax-m3.1-flash` | TIV | 1000 / 512 | low, medium, high, xhigh, max | 20 / 80 / 25 |
| `opencode-go/muse-spark-1.2-contributor` | TIVPA | 1049 / 131 | minimal, low, medium, high, xhigh | 60 / 120 / 65 |
| `opencode-go/muse-spark-1.3-contributor` | TIVPA | 1049 / 131 | minimal, low, medium, high, xhigh | 60 / 120 / 65 |
| `opencode-go/qwen3.7-plus` | TIV | 1000 / 66 | none | 60 / 180 / 65 |
| `opencode-go/qwen3.8-flash` | TIV | 1000 / 131 | none, low, medium, xhigh | 30 / 90 / 35 |
| `opencode-go/qwen3.8-max` | TIV | 1000 / 131 | none, low, medium, xhigh | 15 / 60 / 20 |
| `opencode-go/qwen4-max` | TIV | 1000 / 262 | none, low, high, xhigh | 15 / 60 / 20 |
| `opencode-go/step-5-preview` | TIV | 1000 / 66 | low, medium, high | 15 / 60 / 20 |

### Documented non-chat Go API models

| Type | Go API model ID | Inputs | Context (K) | Capability | Go / Plus / Teams allowance (USD) |
|---|---|---:|---:|---|---:|
| Decision | `jev-1.14` | TI | 64 | Typed probabilistic decisions; no tools/reasoning | 10 / 40 / 15 |
| Decision | `gemini-decision-1` | TIAVP | 262 | Typed decisions over text/media; no tools/reasoning | 10 / 40 / 15 |
| Decision | `gpt-6-luna-decision` | TI | 1050 | Typed decisions over text/images; no tools/reasoning | 10 / 40 / 15 |
| Embedding | `text-embedding-3-small` | T | 8 | Text embeddings; no tools/reasoning | 10 / 40 / 15 |
| Embedding | `qwen3-embedding-8b` | T | 33 | Text embeddings; no tools/reasoning | 10 / 40 / 15 |
| Embedding | `gemini-embedding-2` | TIVAP | 8 | Multimodal embeddings; no tools/reasoning | 10 / 40 / 15 |

### Privacy and retention facts from Go documentation

| Group | Models / rule |
|---|---|
| 0-day retention; no training | GLM-5.3; GLM-5.3-Flash; Kimi K3.1 Pro; Kimi K3; Kimi K2.7 Code; LongCat 2.5; MiMo-V2.6-Pro; MiMo-V2.6-Flash; Qwen4 Max; Qwen3.8 Max; Qwen3.8 Flash; Qwen3.7 Plus; MiniMax M3.1 Flash; MiniMax M3; Hy4; Hy4 preview; Hy3; Step 5 Preview; Hy4 flash Free |
| 0-day retention; ZDR agreement valid through 2026-11-30 | DeepSeek V4.1 Flash; DeepSeek V4 Pro |
| 30-day retention | Grok 4.7; GPT 6 Luna; GPT 5.6 Luna; Claude Haiku 5.5; Beam Free |
| 55-day retention | Gemini 4 Argon |
| Training permitted; not ZDR | Muse Spark 1.2 Contributor; Muse Spark 1.3 Contributor; Iceman Contributor Free |
| No training; retention not stated in the documentation table | HungerG Free |
| Privacy/region gates | DeepSeek V4.1 Flash/V4 Pro and LongCat 2.5 require Global regions; Muse Spark contributors require paid training endpoints to be enabled; Beam Free has geographic restrictions |

### Documentation versus local availability

| Comparison | Finding |
|---|---|
| Public Go chat endpoint versus `opencode models` | Exact match: 31 chat IDs on each side; no local-only or documented-chat-only IDs |
| Full model list in `/docs/go/` | Not enumerated inline; page links to the Console and `/inference/go/v1/models`, which supplied the catalog and quotas |
| General `/docs/models/` page | Describes selectors and project-specific availability; does not enumerate the Go catalog |
| Non-chat Go API models | Six decision/embedding IDs appear in the Go endpoint but not in `opencode models`; they are API-only model types, not local chat selectors |
| Current subscription tier and remaining quota | Not exposed by `opencode models`; requires Console or authenticated usage endpoint; not queried to avoid handling secrets |
| Availability meaning | Local output proves catalog/provider visibility for this account and project, not remaining quota or successful inference |

## 4. CLI verification

| Need | Exact verified command/flag |
|---|---|
| Non-interactive execution | `opencode run [flags] [<message...>]` |
| Model selection | `--model, -m string`; format `provider/model#variant` |
| Agent selection | `--agent string` |
| Continue last session | `--continue, -c` |
| Select/create session | `--session, -s string`; session ID to continue, or to create if absent |
| Fork before continuing | `--fork` |
| New worktree session | `--worktree, -w [=name]` |
| Output format | `--format choice`; choices: `default`, `json` |
| Attach file | `--file, -f string` |
| Session title | `--title string` |
| Scripted/CI session visibility | `--archived` |
| Show thinking | `--thinking` |
| Permission automation | `--auto`; auto-approves permissions not explicitly denied |
| Private server | Global `--standalone` |
| Explicit server | Global `--server string` |

- No separate `--non-interactive` flag exists; the `run` subcommand provides non-interactive execution.
- Help shows no stdin-specific flag; the prompt is supplied through the optional message arguments.
- Model, agent, session, and output-format flags above are copied from `opencode run --help`.

## 5. Sources

| Source | Use |
|---|---|
| Repository files and Git status | Language, framework, entry-point, configuration, directory, branch, and rules inspection |
| `nvidia-smi` and queried `nvidia-smi` | GPU verification attempt |
| `https://opencode.ai/docs/go/` | Plans, quota mechanics, privacy, model API categories |
| `https://opencode.ai/docs/models/` | Model selector format, variants, and project-specific availability |
| `https://opencode.ai/inference/go/v1/models` | Exact Go model IDs, modalities, limits, capabilities, quotas, training/ZDR flags |
| `opencode models` | Exact locally visible `opencode-go/` identifiers |
| `opencode run --help` | Exact CLI flags and output-format choices |
