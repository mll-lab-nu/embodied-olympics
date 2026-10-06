# Sourced by run_single.sh, run_duel.sh, run_team.sh, run_race.sh: what a v0.2 task (tools/generate.py; the sim runs
# core/launch.py) needs beyond a legacy one.
#   task_dir NAME|PATH     tasks/NAME, or a task directory given as a path (e.g. build/tasks/<id> of an unpublished sport)
#   seat_account SEAT N    the Claude subscription of a seat: CLAUDE_ACCOUNT_<seat>=N for the legacy launchers, and for
#                          the v0.2 launcher RO_SEAT_SELECT_<seat> ("VAR=SOURCE": that seat's metering proxy takes
#                          CLAUDE_CODE_OAUTH_TOKEN from CLAUDE_CODE_OAUTH_TOKEN_2 when N = 2)
task_dir() { case $1 in */*) echo "${1%/}";; *) echo "tasks/$1";; esac; }
seat_account() {
  export "CLAUDE_ACCOUNT_$1=$2"
  if [ "$2" = 2 ]; then export "RO_SEAT_SELECT_$1=CLAUDE_CODE_OAUTH_TOKEN=CLAUDE_CODE_OAUTH_TOKEN_2"; else export "RO_SEAT_SELECT_$1="; fi
}
