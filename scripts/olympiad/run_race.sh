#!/bin/bash
# Run one configuration of a multi-car race (default tasks/racing-race-wallclock-program-standard): one agent per car.
#   run_race.sh [--task NAME] --players P1,P2,...(3-6, one per car in seat order A, B, ...) [--slowdown S] [--seed N] [--first A] [--tag TAG]
# Each player is opus, fable, astra, luna or oracle (as in run_duel.sh); the task declares seats A-F, the seats beyond
# the number of players get Harbor's `nop` agent and the race has RACE_CARS = number of players cars.
# Job: jobs/<tag>-<sport>-race-x<S>-s<seed>-<p1>-<p2>-...-<UTC time>.
set -euo pipefail
task=racing-race-wallclock-program-standard players= slowdown= seed=1 first=A tag=race
while [ $# -gt 0 ]; do
  case $1 in
    --task) task=$2; shift 2;; --players) players=$2; shift 2;; --slowdown) slowdown=$2; shift 2;; --seed) seed=$2; shift 2;;
    --first) first=$2; shift 2;; --tag) tag=$2; shift 2;; *) echo "unknown argument $1" >&2; exit 2;;
  esac
done
IFS=, read -r -a P <<< "$players"
n=${#P[@]}
[ "$n" -ge 3 ] && [ "$n" -le 6 ] || { sed -n 2,4p "$0" >&2; exit 2; }
source "$(dirname "$0")/v02_run.sh"     # task paths and per-seat accounts of v0.2 tasks
repo=$(cd "$(dirname "$0")/../.." && pwd)
cd "$repo"
export PYTHONPATH=$repo     # players/harnesses/ (the metering adapters; harbor_agents/ keeps shims)
HARBOR=${HARBOR:-harbor}
export DUEL_SEED=$seed FIRST_PLAYER=$first RACE_CARS=$n THINK_OPENAI_ROUTE=azure
[ -z "$slowdown" ] || export RCB_SLOWDOWN=$slowdown
export AZURE_DEPLOYMENTS=${AZURE_DEPLOYMENTS:-gpt-6-astra,gpt-6-astra-2,gpt-6-astra-3} RCB_RENDER_VIDEO=${RCB_RENDER_VIDEO:-1}
# No web search for the model (PROTOCOL §5: it runs at the provider, past the network isolation).
seat() {   # seat <seat> <agent>: the harbor --seat/--seat-kwarg arguments
  case $2 in
    opus)   echo "--seat $1=players.harnesses.claude_think:ClaudeThink@anthropic/claude-opus-5-5 --seat-kwarg $1:version=2.1.284 --seat-kwarg $1:disallowed_tools=WebSearch,WebFetch";;
    fable)  echo "--seat $1=players.harnesses.claude_think:ClaudeThink@anthropic/claude-fable-5-1 --seat-kwarg $1:version=2.1.284 --seat-kwarg $1:disallowed_tools=WebSearch,WebFetch";;
    astra)  echo "--seat $1=players.harnesses.codex_openrouter:CodexOpenRouter@openrouter/openai/gpt-6-astra --seat-kwarg $1:version=0.158.0 --seat-kwarg $1:reasoning_effort=medium --seat-kwarg $1:web_search=disabled";;
    luna)   echo "--seat $1=players.harnesses.codex_openrouter:CodexOpenRouter@openrouter/openai/gpt-6-luna --seat-kwarg $1:version=0.158.0 --seat-kwarg $1:reasoning_effort=medium --seat-kwarg $1:web_search=disabled";;
    oracle) echo "--seat $1=oracle";;
    nop)    echo "--seat $1=nop";;
    *) echo "agent must be opus, fable, astra, luna or oracle" >&2; exit 2;;
  esac
}
route() { [ "$1" = astra ] && echo azure || echo openrouter; }
mode() { [ "$1" = oracle ] && echo oracle || echo model; }
if [ -z "${OPUS_ACCOUNT:-}" ] && [ -f .env.acct2 ] && grep -q '^CLAUDE_CODE_OAUTH_TOKEN_2=.' .env 2>/dev/null; then OPUS_ACCOUNT=2; fi
account() { case $1 in opus) echo ${OPUS_ACCOUNT:-1};; fable) echo ${FABLE_ACCOUNT:-1};; *) echo 1;; esac; }
args=""
i=0
for s in A B C D E F; do
  if [ $i -lt $n ]; then
    p=${P[$i]}
    [ "$p" != nop ] || { echo "a racing car needs a player (nop only fills the unused seats)" >&2; exit 2; }
    export THINK_OPENAI_ROUTE_$s=$(route $p) PLAYER_MODE_$s=$(mode $p)
    seat_account $s $(account $p)
  else
    p=nop
  fi
  seat_model $s $p     # the seat's model lock THINK_MODEL_<seat> (players.toml; v02_run.sh)
  args="$args $(seat $s $p)"
  i=$((i + 1))
done
tdir=$(task_dir "$task"); task=$(basename "$tdir")
job=$tag-${task%%-*}-race${slowdown:+-x$slowdown}-s$seed-$(echo "$players" | tr , -)-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p jobs
[ -d "$tdir" ] || { echo "no task $tdir" >&2; exit 2; }
# shellcheck disable=SC2086
$HARBOR run -p "$tdir" $args --env-file .env -n 1 -k 1 -r 0 -o jobs --job-name $job > jobs/$job.log 2>&1
r=$(ls jobs/$job/*/verifier/reward.json 2>/dev/null | head -1 || true)
echo "$job: $( [ -n "$r" ] && python3 -c "import json,sys;print(json.load(open(sys.argv[1])))" "$r" || echo NO-REWARD)"
