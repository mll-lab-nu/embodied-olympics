# Players

A **player** is one entrant: a coding agent (the **harness**, at a pinned version) running one **model** with fixed
settings (reasoning effort, disabled tools). A player plays by writing and running its own programs. Each player is
one row of [`players.toml`](players.toml); its Entry ID is `<id>@v<config_version>`.

How a seat reaches its model is the player's **access**. There are two mechanisms:

| Access | What the seat uses | Where the credential lives |
|---|---|---|
| `subscription` | the vendor's own login for its coding agent (a Claude, ChatGPT, Google or Kimi plan) | a token in the runner's environment, given to that seat's metering proxy only; or, for agents that must read their own login file, a copy of the login in that seat only |
| `api` | an API key and a base URL | the key in the runner's environment, given to that seat's metering proxy only; the base URL selects the endpoint (the vendor, a cloud deployment, a model router or a self-hosted server) |

Whoever runs the matches chooses the access per vendor in a file outside the repository
(`~/.config/eo/credentials.toml`; template [`credentials.example.toml`](credentials.example.toml),
reader [`credentials.py`](credentials.py), login helper `tools/eo_login.py`). Without that file every vendor uses its
API key from its default variable, except Claude Code, whose `CLAUDE_CODE_OAUTH_TOKEN` holds a Claude subscription
token in either mode (an Anthropic API key does not work there; "Credential names" below). No credential value is ever in the repository: rows and files name environment
variables only.

```
 seat ──(harness: model + effort)──► metering proxy ──► subscription login   or   API key + base URL
              one model per seat        model lock, only the model endpoints, usage metering
```

## Harnesses and the board entrants

The adapters in `harnesses/` (one table each in `adapters.toml`) support six vendor coding agents: Claude Code
(`claude-code`), Codex (`codex`), Antigravity CLI (`antigravity`), Kimi Code CLI (`kimi-code`), DeepSeek Harness
(`deepseek-harness`) and ZCode (`zcode`, Z.ai). `testseat` and `builtin` are the platform's own seats (test seats, `oracle`,
`nop`) and run no model.

The ten board entrants are the first group of `players.toml`. Each row pins its model, harness and version; the
access follows from its fields (section "Today's fields and the two mechanisms"):

| Row (`players.toml`) | Model | Harness | Version | Access |
|---|---|---|---|---|
| `opus` | `anthropic/claude-opus-5-5` | Claude Code (`claude-code`) | 2.1.318 | subscription (Claude plan) |
| `astra-sub` | `openai/gpt-6-astra` | Codex (`codex`) | 0.166.0 | subscription (ChatGPT plan) |
| `gemini` | `google/gemini-4-argon` | Antigravity CLI (`antigravity`) | 1.4.12 | vendor `google`: subscription or API key, as your credentials file says |
| `kimi` | `moonshot/kimi-31-pro-nuvora` | Kimi Code CLI (`kimi-code`) | 2.4.1 | vendor `moonshot`: subscription or API key, as your credentials file says |
| `deepseek-flash-sh` | `selfhost/deepseek-v4.1-flash` | DeepSeek Harness (`deepseek-harness`) | 0.2.1-rc.5 | API key, self-hosted server (`selfhost_deepseek`) |
| `glm-flash-sh` | `selfhost/glm-5.3-flash` | ZCode (`zcode`) | 3.17.2 | API key, self-hosted server (`selfhost_glm`) |
| `fable52-cc322` | `anthropic/claude-fable-5-2` | Claude Code (`claude-code`) | 2.1.322 | subscription (Claude plan) |
| `astra62-sub` | `openai/gpt-6.2-astra` | Codex (`codex`) | 0.169.0 | subscription (ChatGPT plan) |
| `gemini-carbon` | `google/gemini-4-carbon` | Antigravity CLI (`antigravity`) | 1.4.12 | vendor `google`: subscription or API key, as your credentials file says |
| `gemini-neon` | `google/gemini-4-neon` | Antigravity CLI (`antigravity`) | 1.4.12 | vendor `google`: subscription or API key, as your credentials file says |

## The metering proxy

Every model call of a seat goes through that seat's metering proxy ([`metering/think_proxy.py`](metering/think_proxy.py)):

- **Model lock.** A seat plays exactly one model. The proxy refuses (HTTP 403, logged) any request that names another
  model. The lock is the row's `model` (and `deployment`, when the endpoint names the model differently);
  `python3 players/players.py think-model <id>` prints it. The Runner sets it for every seat it starts.
- **Model endpoints only.** The seat has no other network access. The proxy forwards the vendor's model endpoints
  (and, for a login copied into the seat, its authentication hosts) and nothing else; provider-run web search stays
  off for every player.
- **Usage.** It meters tokens and cost from every response, the same way for both access mechanisms.

## Files

| Path | What |
|---|---|
| `players.toml` | the players, grouped: board entrants, built-in players, test seats |
| `players.py` | loader and checker: `python3 players/players.py check`, `list`, `think-model <id>`, `entry <id>` |
| `adapters.toml` | per harness: what its adapter declares (shell markers, how a persistent line resumes, which paths a program snapshot keeps and which credential paths it never carries) |
| `harnesses/` | one adapter per harness: runs the vendor's coding agent in the seat, routes every model call through the proxy, pins the version, turns web search off |
| `credentials.py` | which access each vendor uses for the person running the matches |
| `metering/` | the metering proxy |
| `nocode/` | the post-match audit every task ships |

## Add a model on an existing harness

One row in `players.toml`, for example a new Claude model in Claude Code (copy the harness fields from a row of the
same harness, then change the id and the model):

```toml
[[player]]
id = "claude-next"
model = "anthropic/claude-next"
harness = "claude-code"
harness_version = "2.1.318"
agent_import_path = "players.harnesses.claude_think:ClaudeThink"
play = ["program"]
agent_kwargs = { reasoning_effort = "high", version = "2.1.318", disallowed_tools = "WebSearch,WebFetch,ScheduleWakeup,CronCreate,CronDelete,CronList,RemoteTrigger" }
disabled_tools = ["WebSearch", "WebFetch", "ScheduleWakeup", "CronCreate", "CronDelete", "CronList", "RemoteTrigger"]
account_env = ["CLAUDE_CODE_OAUTH_TOKEN"]
config_version = "1"
```

Then `python3 players/players.py check` and `python3 players/players.py think-model claude-next`, and a short match
against the reference player: `./eo run --task <task> --entry A=claude-next --entry B=oracle`.

`account_env` takes names from the credential names every Task passes to its seats' proxies (`tools/generate.py`
`COMPOSE_CREDENTIALS`; `SEAT_ONLY_CREDENTIALS` need `account_scope = "seat"`). They are part of every Task's release,
so a row cannot bring a new name: the generator stops with what to do.

## Credential names

These are the 17 names of the v1 compose contract. A row's `account_env` and your credential files use them, and
[`.env.example`](../.env.example) lists the same names (both are written from the sources by
`tools/ci/check-credentials-doc.py --write`; CI checks that they agree). The compose and apptainer backends give each
model seat's proxy only the names its own row declares, each as `<NAME>_<seat>`. The last column says how the Task's
compose file declares a name: a per-seat name never appears unsuffixed, so in a match with several model seats no other
seat's proxy can hold it.

<!-- credential-names:begin (tools/ci/check-credentials-doc.py --write) -->
| Name | Holds | Rows of `players.toml` that use it | Vendor access (`credentials.py`) | In the Task's compose file |
|---|---|---|---|---|
| `AZURE_AI_API_KEY` | Azure AI Foundry key (route azure) | none in this release | - | shared |
| `AZURE_AI_ENDPOINT` | Azure AI Foundry endpoint (route azure) | none in this release | - | shared |
| `AZURE_DEPLOYMENTS` | comma-separated Azure deployments to fail over between (route azure) | none in this release | - | shared |
| `AZURE_SOL_API_KEY` | the second Azure resource's key (route azure_sol) | none in this release | - | shared |
| `AZURE_SOL_DEPLOYMENTS` | the second Azure resource's pinned deployments (route azure_sol) | none in this release | - | shared |
| `AZURE_SOL_ENDPOINT` | a second Azure resource's endpoint (route azure_sol) | none in this release | - | shared |
| `CLAUDE_CODE_OAUTH_TOKEN` | Claude subscription token (`claude setup-token`) | `opus`, `fable52-cc322` | anthropic subscription only (both modes of `credentials.py` read this name; the proxy sends it as an OAuth bearer token, so an Anthropic API key does not work here) | shared |
| `CLAUDE_CODE_OAUTH_TOKEN_2` | a second Claude subscription token, used when the first is at its limit | `opus` | - | shared |
| `CODEX_ACCESS_TOKEN` | ChatGPT subscription access token for Codex (`codex login`) | `astra-sub`, `astra62-sub` | openai subscription | per seat (`<NAME>_<seat>`) |
| `CODEX_ACCOUNT_ID` | the ChatGPT account id that goes with CODEX_ACCESS_TOKEN | `astra-sub`, `astra62-sub` | openai subscription | per seat (`<NAME>_<seat>`) |
| `DEEPSEEK_API_KEY` | DeepSeek API key (DeepSeek Harness's api_key mode) | none in this release | deepseek api_key | per seat (`<NAME>_<seat>`) |
| `GEMINI_API_KEY` | Gemini API key (Google's api_key mode; the subscription mode uses a login directory instead) | `gemini`, `gemini-carbon`, `gemini-neon` | google api_key | per seat (`<NAME>_<seat>`) |
| `META_API_KEY` | Meta API key | none in this release | - | per seat (`<NAME>_<seat>`) |
| `MOONSHOT_API_KEY` | Moonshot (Kimi) API key | `kimi` | moonshot api_key | per seat (`<NAME>_<seat>`) |
| `OPENROUTER_API_KEY` | OpenRouter API key (Codex's api_key mode) | none in this release | openai api_key | shared |
| `SELFHOST_API_KEY` | API key of your own OpenAI-compatible model server (the self-hosted DeepSeek and GLM rows) | `deepseek-flash-sh`, `glm-flash-sh` | - | per seat (`<NAME>_<seat>`) |
| `XAI_API_KEY` | xAI API key | none in this release | - | per seat (`<NAME>_<seat>`) |
<!-- credential-names:end -->

When the credentials file `~/.config/eo/credentials.toml` exists, `credentials.py` reads it each time a model seat is
set up, to choose each vendor's mode: subscription, or API key. Without it, every vendor uses its API key from the
default variable in the "Vendor access" column, except Claude Code: `CLAUDE_CODE_OAUTH_TOKEN` holds a Claude
subscription token in either mode.

An API-key entrant on a self-hosted server (the DeepSeek and GLM rows) needs `SELFHOST_API_KEY` and the server's base
URL. The base URL goes in `EO_SELFHOST_ROUTES` (`ROUTE=URL`, the row's `route`; docs/ENV.md), which is also the
seat's egress allow-list. For example:

```bash
export EO_SELFHOST_ROUTES=selfhost_glm=http://203.0.113.10:8080
./eo run --task soccer-ssl-duel-engineer --entry A=glm-flash-sh --entry B=oracle \
         --credential A:SELFHOST_API_KEY=$HOME/.config/eo/selfhost.env
```

## Add a harness

1. An adapter `harnesses/<name>_think.py`: a Harbor agent class that installs the vendor's coding agent at a pinned
   version, points its model traffic at the seat's proxy (`think_proxy_url`), sets the reasoning effort and turns web
   search off. [`native_think.py`](harnesses/native_think.py) is the shared base of the vendor agents.
2. A table `[<name>]` in `adapters.toml`: its shell markers, persistent-start policy and snapshot paths.
3. If the vendor is new: its entry in `credentials.py` (`VENDORS`: the default API-key variable, and the subscription
   login if the vendor sells one) and its model routes in the proxy (`metering/think_proxy.py`, `VENDOR_ROUTES`).
4. One row in `players.toml` with `harness = "<name>"`, then the checks above.

## Today's fields and the two mechanisms

The rows keep the fields they played with (they enter the Entry digests, below). Read them as follows:

| Field in a row | Access | Meaning |
|---|---|---|
| `route = "chatgpt"` | `subscription` | the ChatGPT plan behind Codex; `deployment` is the backend model the proxy pins |
| `account_env = ["CLAUDE_CODE_OAUTH_TOKEN", ...]` (Claude Code, no `route`) | `subscription` | the Claude plan's token |
| `vendor = "..."` (native harnesses) | `subscription` or `api` | as the runner's credentials file says for that vendor |
| `route = "openrouter"` | `api` | base URL of a model router |
| `route = "azure"`, `"azure_sol"` | `api` | base URL of a cloud deployment; `deployment` is the model's name there |
| `route = "selfhost_glm"`, `"selfhost_deepseek"` | `api` | base URL of a self-hosted server |

A later version can name the access directly in each row (`access = "subscription" | "api"`, `base_url_env`); until
then this table is the mapping, and no row changes.

## Reproducibility: what enters an Entry's digest

A row becomes a frozen Entry record (`framework/run/entries.py`): its fields, the digest of its adapter module's file
and its harness's table in `adapters.toml`. The record's SHA-256 is the Entry digest that every match record names.
Comments, the order of the rows and this README do not enter it. Changing any field of a row that has played, its
adapter file or its harness table changes the digest: make a new row with a new `config_version` instead.
