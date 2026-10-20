#!/usr/bin/env bash
# Run a CI step under a resource cap on the self-hosted runner (fw CI, IMPL-JUDGE 10-20): a transient systemd user
# scope with a CPU quota, a memory cap and a task (pid) cap. The runner process itself stays light; every job step
# that does real work goes through this or runs in docker with --cpus / --memory / --pids-limit.
#     ci_checks/runner/limit.sh CPU_QUOTA MEMORY TASKS -- COMMAND...      e.g. limit.sh 400% 8G 2048 -- python3 x.py
set -euo pipefail
quota="$1"; mem="$2"; tasks="$3"; shift 3
[ "${1:-}" = "--" ] && shift
if command -v systemd-run >/dev/null 2>&1 && systemd-run --user --scope -q -p MemoryMax=64M true 2>/dev/null; then
  exec systemd-run --user --scope -q --same-dir -p CPUQuota="$quota" -p MemoryMax="$mem" -p MemorySwapMax=0 \
       -p TasksMax="$tasks" -- "$@"
fi
# no user systemd: at least the address space and the process count (ulimit applies to this shell and its children)
ulimit -v "$(( $(numfmt --from=iec "$mem") / 1024 * 2 ))" -u "$tasks"
exec nice -n 10 "$@"
