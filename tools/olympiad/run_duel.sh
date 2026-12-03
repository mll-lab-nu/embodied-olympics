#!/bin/bash
# Run one configuration of a two-player Olympiad task (default tasks/badminton_g1-duel-athlete-standard).
#   run_duel.sh [--task NAME] --a ENTRANT --b ENTRANT [--slowdown S] [--seed N|hidden:I] [--first A|B] [--tag TAG]
# A thin wrapper of the framework Runner (framework/run/legacy.py; IMPL-RUN 10-20), as run_solo.sh: one Fixture run on
# HarborBackend, its Run record and evidence under runs/<fixture>/run-<n>/, reruns of the same fixture by the Runner.
# ENTRANT: any id of players/players.toml (as run_solo.sh); *-sub: the ChatGPT subscription of $CODEX_ENV_FILE to its
# own seat's proxy only. (The sol / luna branches below served Season 1 rows no longer in players.toml.)
# Prints `<job>: <reward.json>` last.
set -euo pipefail
task=badminton_g1-duel-athlete-standard a= b= slowdown= seed=1 first=A tag=bm
while [ $# -gt 0 ]; do
  case $1 in
    --task) task=$2; shift 2;; --a) a=$2; shift 2;; --b) b=$2; shift 2;; --slowdown) slowdown=$2; shift 2;; --seed) seed=$2; shift 2;;
    --first) first=$2; shift 2;; --tag) tag=$2; shift 2;; *) echo "unknown argument $1" >&2; exit 2;;
  esac
done
[ -n "$a" ] && [ -n "$b" ] || { sed -n 2,3p "$0" >&2; exit 2; }
source "$(dirname "$0")/v02_run.sh"     # the guard, the per-seat accounts, eo_legacy
repo=$(cd "$(dirname "$0")/../.." && pwd)
cd "$repo"
export PYTHONPATH=$repo     # players/harnesses/ (the metering adapters)
HARBOR=${HARBOR:-harbor}; export HARBOR
harbor_guard     # the pinned multi-seat fork, or stop: upstream harbor would run the agent with internet (v02_run.sh)
export FIRST_RECEIVER=$first FIRST_PLAYER=$first FIRST_KICKOFF=$first THINK_OPENAI_ROUTE=azure
export AZURE_DEPLOYMENTS=${AZURE_DEPLOYMENTS:-gpt-6-astra,gpt-6-astra-2,gpt-6-astra-3} RCB_RENDER_VIDEO=${RCB_RENDER_VIDEO:-1}
# sol's Azure deployment. Codex sends its own slug for the family, gpt-6-sol (Codex 0.158.0 has metadata for it, none for
# gpt-6.1-sol), and the seat's pinned route azure_sol serves every request with this deployment (players.toml).
SOL_DEPLOYMENT=${SOL_DEPLOYMENT:-gpt-6.1-sol}
seatenv=()
if [ "${LUNA_ROUTE:-}" = azure ]; then   # GPT-6 Luna on Azure (.env AZURE_AI_*): its seat's failover pool
  ld=${LUNA_DEPLOYMENTS:-gpt-6-luna,gpt-6-luna-2,gpt-6-luna-3}
  [ "$a" != luna ] || { export AZURE_DEPLOYMENTS_A=$ld; seatenv+=(--seat-env A:THINK_OPENAI_ROUTE=azure); }
  [ "$b" != luna ] || { export AZURE_DEPLOYMENTS_B=$ld; seatenv+=(--seat-env B:THINK_OPENAI_ROUTE=azure); }
  case " $a $b " in *" astra "*) ;; *) export AZURE_DEPLOYMENTS=$ld;; esac
elif [ "${LUNA_ROUTE:-}" = azure_sol ]; then
  [ "$a" != luna ] || seatenv+=(--seat-env A:THINK_OPENAI_ROUTE=azure_sol)
  [ "$b" != luna ] || seatenv+=(--seat-env B:THINK_OPENAI_ROUTE=azure_sol)
fi
# sol: the second Azure resource's credentials go to its seat only (AZURE_SOL_<VAR>_<seat>; never exported unsuffixed)
sol_seat() {
  local f=${SOL_ENV_FILE:-.env.sol} v vals=()
  [ -r "$f" ] || { echo "sol needs $f (AZURE_SOL_ENDPOINT, AZURE_SOL_API_KEY)" >&2; exit 2; }
  while IFS= read -r -d '' v; do vals+=("$v"); done < <(set -a; . "$f"; printf '%s\0' "${AZURE_SOL_ENDPOINT:-}" "${AZURE_SOL_API_KEY:-}" "${AZURE_SOL_DEPLOYMENTS:-}")
  [ -n "${vals[0]}" ] && [ -n "${vals[1]}" ] || { echo "$f lacks AZURE_SOL_ENDPOINT or AZURE_SOL_API_KEY" >&2; exit 2; }
  export "AZURE_SOL_ENDPOINT_$1=${vals[0]}" "AZURE_SOL_API_KEY_$1=${vals[1]}" "AZURE_SOL_DEPLOYMENTS_$1=${vals[2]:-$SOL_DEPLOYMENT}"
}
[ "$a" != sol ] || sol_seat A; [ "$b" != sol ] || sol_seat B
seat_codex A "$a"; seat_codex B "$b"     # *-sub: the ChatGPT subscription (and pinned model) for its own seat's proxy only
# Claude subscription per seat: OPUS_ACCOUNT / FABLE_ACCOUNT (1 = CLAUDE_CODE_OAUTH_TOKEN, 2 = CLAUDE_CODE_OAUTH_TOKEN_2)
# Operator-only: an optional second Claude subscription of the operator who ran Season 1 (.env.acct2 with
# CLAUDE_CODE_OAUTH_TOKEN_2). Not part of the documented path (./eo run takes --credential per seat); to be removed
# or generalised in v1.0.2 (docs/KNOWN_ISSUES.md).
if [ -z "${OPUS_ACCOUNT:-}" ] && [ -f .env.acct2 ] && grep -q '^CLAUDE_CODE_OAUTH_TOKEN_2=.' .env 2>/dev/null; then OPUS_ACCOUNT=2; fi
account() { case $1 in opus) echo ${OPUS_ACCOUNT:-1};; fable|fable52-cc322) echo ${FABLE_ACCOUNT:-1};; *) echo 1;; esac; }
seat_account A "$(account "$a")"; seat_account B "$(account "$b")"
tdir=$(task_dir "$task")
watch=()
[ "${RO_SNAPSHOTS:-1}" = 0 ] || watch+=(--watch snapshots)
if [ -d "$tdir/environment/seat/practice_sandbox" ] || grep -q 'DEVWORLD_GATE' "$tdir/environment/docker-compose.yaml" 2>/dev/null; then watch+=(--watch audit); fi
seat_opus_token A; seat_opus_token B     # each seat's own Claude account, if set (v02_run.sh)
eo_legacy --script duel --task "$tdir" --seat "A=$a" --seat "B=$b" --seed "$seed" --first "$first" \
  ${slowdown:+--slowdown "$slowdown"} --tag "$tag" --env-file .env "${seatenv[@]}" "${watch[@]}"
