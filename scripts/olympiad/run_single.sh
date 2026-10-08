#!/bin/bash
# Run one configuration of a single-player Olympiad task (default tasks/tabletennis-match-wallclock-program-standard).
#   run_single.sh [--task NAME] --agent opus|fable|astra|luna|oracle|nop --level L [--slowdown S] [--seed N] [--tag TAG]
# (--slowdown for real-time sports; precision sports have none and take --level 1 when they have no levels)
# Table tennis' seed defaults to the level's first official seed (L1 101, L2 202, L3 303, L4 404); other sports need
# --seed. Players:
#   opus   Claude Code 2.1.284, claude-opus-5-5, on the Claude subscription token in .env
#   fable  Claude Code 2.1.284, claude-fable-5-1, on the same subscription
#   astra  Codex 0.158.0, gpt-6-astra, reasoning effort medium, on Azure with failover over gpt-6-astra/-2/-3
#          (one Astra match per key at a time)
#   luna   Codex 0.158.0, openai/gpt-6-luna, reasoning effort medium, on OpenRouter
# The sim's metering proxy holds the credentials and strips the provider prefix for Azure.
# Job: jobs/<tag>-<agent>-L<L>-x<S>-s<seed>-<UTC time>; prints the job and its reward.json.
set -euo pipefail
task=tabletennis-match-wallclock-program-standard agent= level= slowdown= seed= tag=tt
while [ $# -gt 0 ]; do
  case $1 in
    --task) task=$2; shift 2;; --agent) agent=$2; shift 2;; --level) level=$2; shift 2;; --slowdown) slowdown=$2; shift 2;;
    --seed) seed=$2; shift 2;; --tag) tag=$2; shift 2;; *) echo "unknown argument $1" >&2; exit 2;;
  esac
done
[ -n "$agent" ] && [ -n "$level" ] || { sed -n 2,3p "$0" >&2; exit 2; }
source "$(dirname "$0")/v02_run.sh"     # task paths and per-seat accounts of v0.2 tasks
name=$(basename "$task")
if [ -z "$seed" ]; then
  case $name in tabletennis-*) seed=$((level * 101));; *) echo "--seed is required for $task" >&2; exit 2;; esac
fi
repo=$(cd "$(dirname "$0")/../.." && pwd)
cd "$repo"
export PYTHONPATH=$repo     # players/harnesses/ (the metering adapters; harbor_agents/ keeps shims)
# Harbor with multi-seat support (docs/benchmarks/olympiad.md):
#   uv tool install git+https://github.com/CHIGUI0/harbor@3fc74678123a2eb1845938b099e9d7856f2c6f6d
HARBOR=${HARBOR:-harbor}
export RCB_LEVEL=$level RCB_SEED=$seed
[ -z "$slowdown" ] || export RCB_SLOWDOWN=$slowdown     # real-time sports only
sport=${name%%-*}
seat_model A $agent     # the seat's model lock THINK_MODEL_A (players.toml; v02_run.sh)
task=$(task_dir "$task")
[ -d "$task" ] || { echo "no task $task" >&2; exit 2; }
job=$tag-$sport-$agent-L$level${slowdown:+-x$slowdown}-s$seed-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p jobs
# The task has one Harbor seat (A, service `main`): the agent is installed with internet, then plays offline.
# With a second Claude subscription configured (CLAUDE_CODE_OAUTH_TOKEN_2 in .env, and .env.acct2), Opus runs on it by
# default and Fable on the first (the second account has no Fable allowance).
if [ -z "${OPUS_ACCOUNT:-}" ] && [ -f .env.acct2 ] && grep -q '^CLAUDE_CODE_OAUTH_TOKEN_2=.' .env 2>/dev/null; then OPUS_ACCOUNT=2; fi
# No web search for the model (PROTOCOL §5: it runs at the provider, past the network isolation).
# Direct (no-code) play (docs/benchmarks/roboolympics-modes.md): Claude Code may only run `game ...` and open images;
# anything else is denied by the harness (dontAsk) and, if it got through, forfeited by the verifier's audit.
# Direct (no-code) play, docs/benchmarks/roboolympics-modes.md §17: DIRECT_HARNESS=native (default, direct-native/1.0:
# the coding agent with code execution disabled and only the `game` MCP tool; players/harnesses/direct_native.py),
# player (direct-player, players/harnesses/direct_player.py) or allowlist (the first runs: `game` via Bash + Read).
direct_kwargs() {
  [[ $task == *-direct* ]] || return 0
  case ${DIRECT_HARNESS:-native} in
    native) echo "--seat-kwarg $1:direct_native=true";;
    allowlist) [ "${2:-claude}" = claude ] && echo "--seat-kwarg $1:permission_mode=dontAsk --seat-kwarg $1:allowed_tools=Bash(game:*),Read,TodoWrite";;
  esac
}
claude() {   # claude <model> <account 1|2>: account 2 runs from .env.acct2 (.env with CLAUDE_CODE_OAUTH_TOKEN_2's token)
  envf=.env; [ "$2" = 2 ] && envf=.env.acct2
  RCB_PLAYER_MODE=model RCB_RENDER_VIDEO=${RCB_RENDER_VIDEO:-1} $HARBOR run -p $task \
    --seat A=players.harnesses.claude_think:ClaudeThink@anthropic/$1 --seat-kwarg A:version=2.1.284 \
    --seat-kwarg A:disallowed_tools=WebSearch,WebFetch $(direct_kwargs A) \
    --env-file $envf -k 1 -n 1 -r 0 -o jobs --job-name $job
}
codex() {   # codex <route azure|openrouter> <openrouter-style model>
  RCB_PLAYER_MODE=model THINK_OPENAI_ROUTE=$1 RCB_RENDER_VIDEO=${RCB_RENDER_VIDEO:-1} \
    AZURE_DEPLOYMENTS=${AZURE_DEPLOYMENTS:-gpt-6-astra,gpt-6-astra-2,gpt-6-astra-3} $HARBOR run -p $task \
    --seat A=players.harnesses.codex_openrouter:CodexOpenRouter@$2 \
    --seat-kwarg A:version=0.158.0 --seat-kwarg A:reasoning_effort=medium --seat-kwarg A:web_search=disabled \
    $(direct_kwargs A codex) --env-file .env -k 1 -n 1 -r 0 -o jobs --job-name $job
}
# Direct (no-code) tasks run the models in direct-player (players/harnesses/direct_player.py, the no-code harness chosen
# 2026-10-06), not in the coding agents; DIRECT_HARNESS=coding restores Claude Code / Codex with the tool allow-list.
direct_player() {   # direct_player <model as harbor model id> <route> <env file>
  RCB_PLAYER_MODE=model THINK_OPENAI_ROUTE=$2 RCB_RENDER_VIDEO=${RCB_RENDER_VIDEO:-1} \
    AZURE_DEPLOYMENTS=${AZURE_DEPLOYMENTS:-gpt-6-astra,gpt-6-astra-2,gpt-6-astra-3} $HARBOR run -p $task \
    --seat A=players.harnesses.direct_player:DirectPlayer@$1 --env-file $3 -k 1 -n 1 -r 0 -o jobs --job-name $job
}
acct_env() { [ "$1" = 2 ] && echo .env.acct2 || echo .env; }
if [[ $task == *-direct* ]] && [ "${DIRECT_HARNESS:-native}" = player ]; then
  case $agent in
    opus)  direct_player anthropic/claude-opus-5-5 openrouter $(acct_env ${OPUS_ACCOUNT:-1}) ;;
    fable) direct_player anthropic/claude-fable-5-1 openrouter $(acct_env ${FABLE_ACCOUNT:-1}) ;;
    astra) direct_player openrouter/openai/gpt-6-astra azure .env ;;
    luna)  direct_player openrouter/openai/gpt-6-luna openrouter .env ;;
  esac > jobs/$job.log 2>&1
fi
[[ $task == *-direct* ]] && [ "${DIRECT_HARNESS:-native}" = player ] && [[ $agent != oracle && $agent != nop ]] || case $agent in
  opus)  claude claude-opus-5-5 ${OPUS_ACCOUNT:-1} ;;
  fable) claude claude-fable-5-1 ${FABLE_ACCOUNT:-1} ;;
  astra) codex azure openrouter/openai/gpt-6-astra ;;
  luna)  codex openrouter openrouter/openai/gpt-6-luna ;;
  oracle|nop)
    RCB_PLAYER_MODE=oracle RCB_RENDER_VIDEO=${RCB_RENDER_VIDEO:-0} $HARBOR run -p $task --seat A=$agent \
      -k 1 -n 1 -r 0 -o jobs --job-name $job ;;
  *) echo "agent must be opus, fable, astra, luna, oracle or nop" >&2; exit 2;;
esac > jobs/$job.log 2>&1
r=$(ls jobs/$job/*/verifier/reward.json 2>/dev/null | head -1 || true)
echo "$job: $( [ -n "$r" ] && python3 -c "import json,sys;print(json.load(open(sys.argv[1])))" "$r" || echo NO-REWARD)"
