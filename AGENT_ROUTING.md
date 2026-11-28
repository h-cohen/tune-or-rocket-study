# Agent routing — verify model IDs before use

All OpenCode Go slugs below were last verified 2026-11-24 against
`https://opencode.ai/inference/go/v1/models` (user-supplied matrix). Re-verify if a slug errors. Do not
invent slugs. Dispatch: `opencode run --auto -m <slug> --title <t> -f <prompt file> "Follow the attached
instructions exactly." > <out> 2>&1`; read only the tail/report file.

| Role | Primary | Fallback 1 | Fallback 2 |
|---|---|---|---|
| Implementation | `opencode-go/deepseek-v4.1-flash#high` (`#low` for trivial edits) | `opencode-go/glm-5.3-flash#high` | `opencode-go/minimax-m3.1-flash#high` |
| Independent review | `opencode-go/mimo-v2.6-pro` | `opencode-go/glm-5.3#high` | `opencode-go/qwen4-max#high` |
| Debugging | `opencode-go/glm-5.3#high` | `opencode-go/mimo-v2.6-pro` | `opencode-go/deepseek-v4-pro#high` |
| Ops / launch / monitoring | `opencode-go/glm-5.3-flash#low` | `opencode-go/mimo-v2.6-flash` | `opencode-go/deepseek-v4.1-flash#low` |
| Log / result parsing, citations | `opencode-go/hy4-flash-free` | `opencode-go/mimo-v2.6-flash` | `opencode-go/qwen3.8-flash#low` |
| Paper first draft / edits | Claude writes paper prose (user ruling 2026-11-26) | — | — |
| Scientific audit | Opus (this orchestrator), focused single pass | user-approved alternative | — |

`mimo-v2.6-pro`, `mimo-v2.6-flash`, `hy4-flash-free` take no `#effort` suffix. `max` effort is not used.

## Policy
- Fall back on slug/model error, rate limit, or two failures of the same task; log every fallback in
  `experiments/agent_logs/fallbacks.log` (timestamp | role | from | to | reason). Retry primary at the
  start of each new experiment batch.
- Reviewer must be a different family from the implementer (DeepSeek, GLM, MiniMax, MiMo, Qwen, Hy).
- DeepSeek costs 2x weekdays 01:00–04:00 and 06:00–10:00 UTC: start new implementation tasks on
  Fallback 1 then. DeepSeek needs the workspace Global region; its zero-retention term ends 2026-11-30
  [NEEDS INPUT: renewed?]. On entitlement/region error switch to the next fallback and tell the user.
- Observed 2026-11-27: `hy4-flash-free` web search is cancelled under `--auto`; use direct URL fetch.
- No automatic premium escalation; one worker per task; no nested agents.

Verified on: 2026-11-24 | catalog: https://opencode.ai/inference/go/v1/models
