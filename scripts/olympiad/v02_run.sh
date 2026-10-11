# Sourced by run_single.sh, run_duel.sh, run_team.sh, run_race.sh: what a v0.2 task (tools/generate.py; the sim runs
# core/launch.py) needs beyond a legacy one.
#   task_dir NAME|PATH     tasks/NAME, or a task directory given as a path (e.g. build/tasks/<id> of an unpublished sport)
#   task_seats DIR         the task's seats (task.toml [[seats]] names, generated from the format's seats), space-separated
#   seat_account SEAT N    the Claude subscription of a seat: CLAUDE_ACCOUNT_<seat>=N for the legacy launchers, and for
#                          the v0.2 launcher RO_SEAT_SELECT_<seat> ("VAR=SOURCE": that seat's metering proxy takes
#                          CLAUDE_CODE_OAUTH_TOKEN from CLAUDE_CODE_OAUTH_TOKEN_2 when N = 2)
#   seat_model SEAT PLAYER   the seat's model lock THINK_MODEL_<seat> (its metering proxy refuses every other model) from
#                          players/players.toml (`players.py think-model`); empty for the built-in players oracle and
#                          nop. Every run script sets it for every seat it starts (user decision 2026-10-08: explicit
#                          lock; the proxy's first-model lock is only the safety net); a model player without one stops
#                          the run before Harbor starts.
#   run_seed VAR SEED TASK_DIR [LEVEL]  the match seed: a number, or hidden:I = entry I of the cell (format x level)
#                          of the sport's registered hidden official seed set (core 0.2.14), resolved on this host from
#                          the private set (tools/seeds.py resolve; RO_SEEDS_DIR): VAR = the seed, RCB_SEED_SALT = its
#                          salt and RCB_SEED_INDEX = I, which only the sim service gets; no record shows the seed.
#                          Sets seed_tag, the job name's seed part: the seed, or hI (a hidden seed never names a job)
task_dir() { case $1 in */*) echo "${1%/}";; *) echo "tasks/$1";; esac; }
task_seats() { sed -n '/^\[\[seats\]\]/,/^name/s/^name = "\(.*\)"$/\1/p' "$1/task.toml" | tr '\n' ' '; }
seat_account() {
  export "CLAUDE_ACCOUNT_$1=$2"
  if [ "$2" = 2 ]; then export "RO_SEAT_SELECT_$1=CLAUDE_CODE_OAUTH_TOKEN=CLAUDE_CODE_OAUTH_TOKEN_2"; else export "RO_SEAT_SELECT_$1="; fi
}
_v02_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
seat_model() {
  local m
  m=$(python3 "$_v02_root/players/players.py" think-model "$2") || { echo "seat $1: no model lock for player $2 (players/players.toml)" >&2; exit 2; }
  case $2 in
    oracle|nop) m= ;;
    *) [ -n "$m" ] || { echo "seat $1: player $2 plays a model but has no model lock" >&2; exit 2; } ;;
  esac
  export "THINK_MODEL_$1=$m"
}
run_seed() {
  local out
  case $2 in
    hidden:*)
      out=$(python3 "$_v02_root/tools/seeds.py" resolve "$3" "${2#hidden:}" ${4:+--level $4}) \
        || { echo "seed $2 of $3${4:+ at level $4}: not resolved" >&2; exit 2; }
      export "$1=${out%% *}" "RCB_SEED_SALT=${out#* }" "RCB_SEED_INDEX=${2#hidden:}"; seed_tag=h${2#hidden:} ;;
    *) export "$1=$2"; unset RCB_SEED_SALT RCB_SEED_INDEX; seed_tag=$2 ;;
  esac
}
