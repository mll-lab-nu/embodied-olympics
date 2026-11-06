# players/

A **player** is a model + the harness it runs in + its play configuration (program play: writes and runs its own
code; direct, no-code play was removed from main on 2026-10-10 and is kept on branch `archive/direct-play`). The design and the player rules are in
[docs/ARCHITECTURE.md](../docs/ARCHITECTURE.md): §2 (the parts, a player's play configuration), the player protocol (the
only channel to a match is the sim container's HTTP service, every model call goes through the metering channel) and
§6 (player rules 1-4). A player knows no sport and never sees match internals.

## Layout

| Path | What |
|---|---|
| `players.toml` | the players list (the only list of entrants: the Runner reads it, no run script keeps its own): one `[[player]]` per player (model, harness, pinned harness version, Harbor agent class, supported play modes, disabled tools, credential variable *names*, config version) |
| `players.py` | loader and checker: `python3 players/players.py check` / `list` (python >= 3.11); `think-model <id>` prints a player's model lock (also on python 3.10) |
| `adapters.toml` | per harness: shell markers, adapter classes, and the persistent format's declarations (how a match of a persistent line opens, the snapshot's paths and the credential paths it never carries); they enter the Entry's digest |
| `harnesses/` | the Harbor agent adapters (each runs its harness under `seat_session.run_seat`: a harness exit is an event, the seat stays until the match is over plus the grace period, a hung harness is reclaimed then): `claude_think.py` (Claude Code), `codex_openrouter.py`, `codex_azure_think.py`, `codex_chatgpt_think.py` (Codex; `codex_chatgpt_think.py` = players `astra-sub` / `sol-sub` / `luna-sub` / `terra-sub`, Codex logged in with a ChatGPT subscription whose credentials only its seat's proxy holds (`account_scope = "seat"`)), `or_proxy.py`, `wake.py` + `wake_watch.py` (the re-wake of a seat whose harness has exited, decided 10-24: at each review window due from it and once at full time, on its own session, event-driven (the seat's watch blocks on the world's `wait`), one prompt text for every harness, a per-wake budget of model calls and time and a per-match cap from the TaskSpec's `review.wake`; record `/logs/agent/harness_wakes.jsonl`; tests in `test_seat_session.py`), `model_guard.py` (every adapter puts it in the agent container between the CLI and its seat's proxy: a model request with no response byte after 120 s is sent again, at most 3 more times, the earlier attempts kept open and the first to answer relayed; `RCB_MODEL_GUARD_FIRST_BYTE_S` / `RCB_MODEL_GUARD_RETRIES`, 0 = off; log `/logs/agent/model_guard.log`; tests: `python3 players/harnesses/test_model_guard.py`) |
| `nocode/` | `nocode_audit.py`, the verifier's post-match no-code audit: every task ships it in `tests/`, `core/grading.py` applies it only to direct play (archived; the `game` MCP tool and the Codex gateway are on branch `archive/direct-play`) |
| `metering/think_proxy.py` | the metering proxy (it speaks each harness's provider API, so it lives here; the core keeps only `think_clock.py` / `api_errors.py`). Anti-cheat screen (2026-10-08): only the harnesses' model endpoints are forwarded, the seat's model is locked (`THINK_MODEL_<seat>`, set by every run script, see [Model lock](#model-lock); the first model used only as a safety net), provider-run tools (web search / fetch, code execution, remote MCP, OpenRouter plugins and `:online`) are stripped; refusals are logged as `blocked` in `think_calls_<seat>.jsonl`. Self-hosted model routes (`selfhost_glm`, `selfhost_deepseek`) have no built-in upstream: the operator sets `EO_SELFHOST_ROUTES=selfhost_glm=http://HOST:PORT,selfhost_deepseek=http://HOST:PORT` in the sim container's environment (the same variable the framework's egress allow-list reads; `THINK_<ROUTE>_UPSTREAM` overrides one route); a seat on such a route without one stops at start. Context guard (11-06): on the ~1M-window routes (moonshot, kimi_code, deepseek, selfhost_deepseek, gemini, cloudcode, selfhost_glm) a model request whose estimated input passes 950,000 tokens is answered with the vendor's own "context too long" error in the dialect its harness compacts on (never truncated by the proxy), recorded as `blocked` "context_guard" with `context_guard` {tokens, limit, basis} in think_calls and `context_guard_trips` in the usage file (`test_context_guard.py`). Tests: `python3 players/metering/test_think_proxy.py`, `test_vendor_routes.py` (fake upstreams) |

`metering/think_proxy.py` is the source: `tools/generate.py` copies it into every task byte for byte
(`tools/generate.py check` keeps the copies identical), as it copies `nocode/nocode_audit.py` into every task's `tests/`.

The old import path `harbor_agents.<module>` is gone (its shims were removed in the root tidy-up); use
`players.harnesses.<module>:<Class>`.

## Model lock

Every model seat plays exactly one model: its metering proxy refuses (403, logged as `blocked`) any request that names
another model. The lock is set **explicitly** (user decision 2026-10-08, P21 point 2):

* **Value**: `python3 players/players.py think-model <id>`, from the player's row in `players.toml`: the model the
  harness names on the wire with provider prefixes dropped (`anthropic/claude-opus-5-5` -> `claude-opus-5-5`,
  `openrouter/openai/gpt-6-luna` -> `gpt-6-luna`), plus the Azure `deployment` when it differs (sol:
  `gpt-6-sol,gpt-6.1-sol`). Built-in players (`oracle`, `nop`) have none.
* **Set by the Runner**: every run goes through the framework Runner (`eo run`, and the run scripts
  `run_solo.sh`, `run_duel.sh`, `run_race.sh`, `run_team.sh` / `run_round.py`, which are its wrappers since
  IMPL-RUN 10-20): `framework/run/entries.py seat_env` exports `THINK_MODEL_<seat>` (with the seat's shell markers,
  player mode, route and pinned ChatGPT model) for every seat it starts, from this file; the task's compose passes it
  to that seat's proxy only (`RO_SEAT_ENV_THINK_MODEL_<seat>`, `core/launch.py`). A model player without a lock (or an
  unknown player) stops the run before Harbor starts; a value inherited from the caller's shell is always overwritten.
* **Safety net only**: without `THINK_MODEL` the proxy locks the seat to the first model it calls. No runner of ours
  relies on it; a new runner must call `seat_model` too.
* **Checked**: `tools/ci/check-model-lock.sh` (in `run_all.sh`) runs `tools/olympiad/test_model_lock.py`: each
  runner with a fake Harbor, every model seat must carry the lock from `players.toml` and the lock must admit the
  seat's model and refuse the other players' models; then the proxy under those locks against a fake upstream.

Unchanged by this rule: a malformed action is the player's own refusal (counted, no forfeit), and provider-run web
search stays off for every player.

## Adding a player

1. **Adapter** (only for a new harness): a Harbor agent class in `players/harnesses/<name>.py`. It must route every
   model call through the task's metering proxy (`think_proxy_url` seat kwarg), pin the harness version, disable web
   search.
2. **One row** in `players.toml` (a new model on an existing harness needs only this). Credentials stay in `.env`;
   the row names the variables. Its `model` (and `deployment`) are the seat's model lock: check
   `python3 players/players.py think-model <id>` prints the name the harness sends.
3. **Checks**: `python3 players/players.py check`; a smoke match (the player against `oracle` on one task, valid trial).
