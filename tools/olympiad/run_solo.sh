#!/bin/bash
# Run one configuration of a single-player Olympiad task (default tasks/badminton_g1-match-athlete-standard).
#   run_solo.sh [--task NAME] --agent ENTRANT [--level L] [--slowdown S] [--seed N|hidden:I] [--tag TAG]
# (--level for a format with levels, else omitted; --slowdown for real-time sports, default the task's own)
# A thin wrapper of the framework Runner (framework/run/legacy.py; IMPL-RUN 10-20): one Fixture (a public dev seed:
# ad-hoc; hidden:I: an official fixture bound to the hidden pool), run by the Runner on HarborBackend, with its Run record,
# sealed evidence and verdict under runs/<fixture>/run-<n>/ and the Runner's reruns of the same fixture.
# ENTRANT: any id of players/players.toml (the one list of entrants; `python3 players/players.py list`), e.g. opus,
# fable52-cc322 (Claude Code on the Claude subscription in .env; an operator's second account: below), astra-sub /
# astra62-sub (Codex on a ChatGPT subscription: CODEX_ACCESS_TOKEN / CODEX_ACCOUNT_ID from $CODEX_ENV_FILE, default
# .env, to this seat's metering proxy only), oracle and nop (built-in). (The sol / luna branches below served
# Season 1 rows that are no longer in players.toml; the script leaves with the Harbor backend.) The seat's Harbor arguments, model lock, shell markers and route come from
# players.toml through the Runner; this script keeps what reads credential files.
# Without --seed: the first official seed of the task at that level and slowdown (plan.py).
# Prints `<job>: <reward.json>` last (the Harbor job of the last Run, linked as jobs/<job>).
set -euo pipefail
task=badminton_g1-match-athlete-standard agent= level= slowdown= seed= tag=bm
while [ $# -gt 0 ]; do
  case $1 in
    --task) task=$2; shift 2;; --agent) agent=$2; shift 2;; --level) level=$2; shift 2;; --slowdown) slowdown=$2; shift 2;;
    --seed) seed=$2; shift 2;; --tag) tag=$2; shift 2;; *) echo "unknown argument $1" >&2; exit 2;;
  esac
done
[ -n "$agent" ] || { sed -n 2,3p "$0" >&2; exit 2; }
source "$(dirname "$0")/v02_run.sh"     # the guard, the per-seat accounts, eo_legacy
name=$(basename "$task")
if [ -z "$seed" ]; then
  seed=$(python3 "$(dirname "$0")/plan.py" seed "$name" ${level:+--level $level} ${slowdown:+--slowdown $slowdown}) \
    || { echo "no official seed for $task: give --seed" >&2; exit 2; }
fi
repo=$(cd "$(dirname "$0")/../.." && pwd)
cd "$repo"
export PYTHONPATH=$repo     # players/harnesses/ (the metering adapters)
HARBOR=${HARBOR:-harbor}; export HARBOR
harbor_guard     # the pinned multi-seat fork, or stop: upstream harbor would run the agent with internet (v02_run.sh)
seat_codex A "$agent"     # *-sub: the ChatGPT subscription (and pinned model) for seat A's proxy only; else cleared
seatenv=() envf=
sol_dep=gpt-6.1-sol; case $agent in luna|luna-minish) [ "${LUNA_ROUTE:-}" = azure_sol ] && sol_dep=gpt-6-luna;; esac
if [ "$agent" = sol ] || [ "$sol_dep" = gpt-6-luna ]; then   # GPT-6.1 SOL on its Azure resource: credentials from $SOL_ENV_FILE to seat A's proxy only
  f=${SOL_ENV_FILE:-.env.sol}; vals=()
  [ -r "$f" ] || { echo "sol needs $f (AZURE_SOL_ENDPOINT, AZURE_SOL_API_KEY)" >&2; exit 2; }
  while IFS= read -r -d '' v; do vals+=("$v"); done < <(set -a; . "$f"; printf '%s\0' "${AZURE_SOL_ENDPOINT:-}" "${AZURE_SOL_API_KEY:-}" "${AZURE_SOL_DEPLOYMENTS:-}")
  [ -n "${vals[0]}" ] && [ -n "${vals[1]}" ] || { echo "$f lacks AZURE_SOL_ENDPOINT or AZURE_SOL_API_KEY" >&2; exit 2; }
  export "AZURE_SOL_ENDPOINT_A=${vals[0]}" "AZURE_SOL_API_KEY_A=${vals[1]}" "AZURE_SOL_DEPLOYMENTS_A=$([ $sol_dep = gpt-6-luna ] && echo gpt-6-luna || echo ${vals[2]:-gpt-6.1-sol})"
  seatenv+=(--seat-env A:THINK_OPENAI_ROUTE=azure_sol)
  unset vals v f
fi
if { [ "$agent" = luna ] || [ "$agent" = luna-minish ]; } && [ "${LUNA_ROUTE:-openrouter}" = azure ]; then   # GPT-6 Luna on the Azure deployments of .env (AZURE_AI_*), failover pool
  export AZURE_DEPLOYMENTS=${LUNA_DEPLOYMENTS:-gpt-6-luna,gpt-6-luna-2,gpt-6-luna-3}
  export AZURE_DEPLOYMENTS_A=$AZURE_DEPLOYMENTS
  seatenv+=(--seat-env A:THINK_OPENAI_ROUTE=azure)
fi
case $agent in
  oracle|nop) export RCB_RENDER_VIDEO=${RCB_RENDER_VIDEO:-0} ;;
  *) export RCB_RENDER_VIDEO=${RCB_RENDER_VIDEO:-1} THINK_OPENAI_ROUTE=${THINK_OPENAI_ROUTE:-azure}
     export AZURE_DEPLOYMENTS=${AZURE_DEPLOYMENTS:-gpt-6-astra,gpt-6-astra-2,gpt-6-astra-3}
     envf=.env
     # Operator-only: an optional second Claude subscription (CLAUDE_CODE_OAUTH_TOKEN_2 in .env, and .env.acct2) of the
     # operator who ran Season 1; not part of the documented path (./eo run takes --credential per seat); to be removed
     # or generalised in v1.0.2 (docs/KNOWN_ISSUES.md). Opus ran on it, Fable on the first.
     if [ -z "${OPUS_ACCOUNT:-}" ] && [ -f .env.acct2 ] && grep -q '^CLAUDE_CODE_OAUTH_TOKEN_2=.' .env 2>/dev/null; then OPUS_ACCOUNT=2; fi
     case $agent in opus) [ "${OPUS_ACCOUNT:-1}" = 2 ] && envf=.env.acct2 ;; fable|fable52-cc322) [ "${FABLE_ACCOUNT:-1}" = 2 ] && envf=.env.acct2 ;; esac ;;
esac
watch=()
[ "${RO_SNAPSHOTS:-1}" = 0 ] || watch+=(--watch snapshots)
if [ -d "$(task_dir "$task")/environment/practice_sandbox" ] || grep -q 'DEVWORLD_GATE' "$(task_dir "$task")/environment/docker-compose.yaml" 2>/dev/null; then watch+=(--watch audit); fi
seat_opus_token A     # the seat's own Claude account, if set (v02_run.sh)
eo_legacy --script solo --task "$(task_dir "$task")" --seat "A=$agent" --seed "$seed" ${level:+--level "$level"} \
  ${slowdown:+--slowdown "$slowdown"} --tag "$tag" ${envf:+--env-file "$envf"} "${seatenv[@]}" "${watch[@]}"
