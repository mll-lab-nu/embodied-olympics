#!/bin/bash
# Run one configuration of a one-agent-per-robot team task: the six-seat soccer_hsl `team` task (A1-A3 vs B1-B3)
# or a task whose B side is the scripted team (--task soccer_hsl-team_match-athlete-standard --level L).
#   run_team.sh [--task NAME] --a ENTRANT [--b ENTRANT] [--level L] [--slowdown S] [--seed N|hidden:I] [--first A|B] [--tag TAG]
#   run_team.sh [--task NAME] --players A1=P,A2=Q[,B1=R,B2=S] [...]      (any player per seat: a mixed team)
# Side A's seats are played by entrant --a, side B's by --b (a side = one entrant); a task without B seats plays side A
# against the scripted team of --level (default 2). ENTRANT: any id of players/players.toml. --players names each seat's
# player instead (on the Runner wrapper: routes, model locks and markers come from players.toml).
# A thin wrapper of the framework Runner (framework/run/legacy.py; IMPL-RUN 10-20), as run_duel.sh.
set -euo pipefail
task=soccer_hsl-team-athlete-standard a= b= level= slowdown= seed=1 first=A tag=team players=
while [ $# -gt 0 ]; do
  case $1 in
    --task) task=$2; shift 2;; --a) a=$2; shift 2;; --b) b=$2; shift 2;; --level) level=$2; shift 2;; --slowdown) slowdown=$2; shift 2;; --seed) seed=$2; shift 2;;
    --first) first=$2; shift 2;; --tag) tag=$2; shift 2;; --players) players=$2; shift 2;; *) echo "unknown argument $1" >&2; exit 2;;
  esac
done
if [ -n "$players" ] && [ -z "$a" ]; then a=mixed; case ",$players" in *,B1=*) b=mixed;; esac; fi
[ -n "$a" ] || { sed -n 2,5p "$0" >&2; exit 2; }
source "$(dirname "$0")/v02_run.sh"     # the guard, the per-seat accounts, eo_legacy
repo=$(cd "$(dirname "$0")/../.." && pwd)
cd "$repo"
export PYTHONPATH=$repo
HARBOR=${HARBOR:-harbor}; export HARBOR
harbor_guard     # the pinned multi-seat fork, or stop: upstream harbor would run the agent with internet (v02_run.sh)
tdir=$(task_dir "$task")
seats=$(task_seats "$tdir")
case " $seats " in *" B1 "*) [ -n "$b" ] || { echo "--b is required: the task has B seats" >&2; exit 2; }; [ -z "$level" ] || { echo "--level: only for a task against the scripted team" >&2; exit 2; };;
  *) [ -z "$b" ] || { echo "--b: the task has no B seats (team A plays the scripted team)" >&2; exit 2; }; level=${level:-2};; esac
# FIRST_PLAYER: what the v0.2 tasks read (RO_FIRST); FIRST_KICKOFF: the legacy name
export FIRST_PLAYER=$first FIRST_KICKOFF=$first THINK_OPENAI_ROUTE=azure
export AZURE_DEPLOYMENTS=${AZURE_DEPLOYMENTS:-gpt-6-astra,gpt-6-astra-2,gpt-6-astra-3} RCB_RENDER_VIDEO=${RCB_RENDER_VIDEO:-1}
# Operator-only: an optional second Claude subscription of the operator who ran Season 1 (.env.acct2 with
# CLAUDE_CODE_OAUTH_TOKEN_2). Not part of the documented path (./eo run takes --credential per seat); to be removed
# or generalised in v1.0.2 (docs/KNOWN_ISSUES.md).
if [ -z "${OPUS_ACCOUNT:-}" ] && [ -f .env.acct2 ] && grep -q '^CLAUDE_CODE_OAUTH_TOKEN_2=.' .env 2>/dev/null; then OPUS_ACCOUNT=2; fi
account() { case $1 in opus) echo ${OPUS_ACCOUNT:-1};; fable|fable52-cc322) echo ${FABLE_ACCOUNT:-1};; *) echo 1;; esac; }
args=()
for s in $seats; do
  p=$a; [ "${s:0:1}" = B ] && p=$b
  if [ -n "$players" ]; then             # --players: this seat's own player
    p=$(echo ",$players," | sed -n "s/.*,$s=\([^,]*\),.*/\1/p"); [ -n "$p" ] || { echo "--players: no player for seat $s" >&2; exit 2; }
  fi
  seat_account "$s" "$(account "$p")"
  seat_opus_token "$s"     # the seat's own Claude account, if set (v02_run.sh)
  seat_codex "$s" "$p"     # no ChatGPT subscription inherited from the shell reaches this seat (v02_run.sh)
  args+=(--seat "$s=$p")
done
eo_legacy --script team --task "$tdir" "${args[@]}" --seed "$seed" --first "$first" ${level:+--level "$level"} \
  ${slowdown:+--slowdown "$slowdown"} --tag "$tag" --env-file .env $([ "${RO_SNAPSHOTS:-1}" = 0 ] || echo --watch snapshots)
