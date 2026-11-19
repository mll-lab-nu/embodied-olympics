#!/usr/bin/env bash
# Run a heavy CI step (golden replays, sport tests, the core tests in the sim image) only when the shared host is quiet
# and no other heavy step of this repository's CI runs on it: wait until the 1-minute load is below LOAD (wait_load.sh,
# at most MAX_WAIT seconds), then hold the host's heavy-step lock ($EO_CI_LOCK, default
# /tmp/eo-ci-heavy-<uid>.lock; flock, waited for at most LOCK_WAIT seconds, then the step runs anyway with a warning).
# Every runner on one host (several runner instances, several repositories) that uses this script runs one heavy
# step at a time.
#     tools/ci/runner/heavy.sh LOAD MAX_WAIT LOCK_WAIT -- COMMAND...
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
load="$1"; max="$2"; lockwait="$3"; shift 3
[ "${1:-}" = "--" ] && shift
lock="${EO_CI_LOCK:-/tmp/eo-ci-heavy-$(id -u).lock}"
t0=$SECONDS
exec 9>>"$lock"
if ! flock -w "$lockwait" 9; then
  echo "::warning::heavy.sh: another heavy step still holds $lock after ${lockwait}s; going on"
else
  echo "heavy.sh: host lock after $((SECONDS - t0)) s"
fi
bash "$here/wait_load.sh" "$load" "$max"
"$@"
