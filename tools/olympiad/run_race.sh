#!/bin/bash
# Run one configuration of a multi-player race (default tasks/drone-race-athlete-standard): one agent per seat.
#   run_race.sh [--task NAME] --players P1,P2,... (one per seat in seat order A, B, ...) [--slowdown S] [--seed N|hidden:I] [--first A] [--tag TAG]
# Each player is any id of players/players.toml; one player per seat of the task (its task.toml [[seats]]).
# A thin wrapper of the framework Runner (framework/run/legacy.py; IMPL-RUN 10-20), as run_duel.sh.
set -euo pipefail
task=drone-race-athlete-standard players= slowdown= seed=1 first=A tag=race
while [ $# -gt 0 ]; do
  case $1 in
    --task) task=$2; shift 2;; --players) players=$2; shift 2;; --slowdown) slowdown=$2; shift 2;; --seed) seed=$2; shift 2;;
    --first) first=$2; shift 2;; --tag) tag=$2; shift 2;; *) echo "unknown argument $1" >&2; exit 2;;
  esac
done
IFS=, read -r -a P <<< "$players"
n=${#P[@]}
[ "$n" -ge 1 ] || { sed -n 2,4p "$0" >&2; exit 2; }
source "$(dirname "$0")/v02_run.sh"     # the guard, the per-seat accounts, eo_legacy
repo=$(cd "$(dirname "$0")/../.." && pwd)
cd "$repo"
tdir=$(task_dir "$task")
[ -d "$tdir" ] || { echo "no task $tdir" >&2; exit 2; }
read -r -a SEATS <<< "$(task_seats "$tdir")"
[ "$n" -eq "${#SEATS[@]}" ] || { echo "$(basename "$tdir") has ${#SEATS[@]} seats (${SEATS[*]}): give one player per seat" >&2; exit 2; }
export PYTHONPATH=$repo
HARBOR=${HARBOR:-harbor}; export HARBOR
harbor_guard     # the pinned multi-seat fork, or stop: upstream harbor would run the agent with internet (v02_run.sh)
export FIRST_PLAYER=$first THINK_OPENAI_ROUTE=azure
export AZURE_DEPLOYMENTS=${AZURE_DEPLOYMENTS:-gpt-6-astra,gpt-6-astra-2,gpt-6-astra-3} RCB_RENDER_VIDEO=${RCB_RENDER_VIDEO:-1}
# Operator-only: an optional second Claude subscription of the operator who ran Season 1 (.env.acct2 with
# CLAUDE_CODE_OAUTH_TOKEN_2). Not part of the documented path (./eo run takes --credential per seat); to be removed
# or generalised in v1.0.2 (docs/KNOWN_ISSUES.md).
if [ -z "${OPUS_ACCOUNT:-}" ] && [ -f .env.acct2 ] && grep -q '^CLAUDE_CODE_OAUTH_TOKEN_2=.' .env 2>/dev/null; then OPUS_ACCOUNT=2; fi
account() { case $1 in opus) echo ${OPUS_ACCOUNT:-1};; fable|fable52-cc322) echo ${FABLE_ACCOUNT:-1};; *) echo 1;; esac; }
args=()
i=0
for s in "${SEATS[@]}"; do
  p=${P[$i]}
  seat_account "$s" "$(account "$p")"
  seat_opus_token "$s"     # the seat's own Claude account, if set (v02_run.sh)
  seat_codex "$s" "$p"     # no ChatGPT subscription inherited from the shell reaches this seat (v02_run.sh)
  args+=(--seat "$s=$p")
  i=$((i + 1))
done
eo_legacy --script race --task "$tdir" "${args[@]}" --seed "$seed" --first "$first" ${slowdown:+--slowdown "$slowdown"} \
  --tag "$tag" --env-file .env $([ "${RO_SNAPSHOTS:-1}" = 0 ] || echo --watch snapshots)
