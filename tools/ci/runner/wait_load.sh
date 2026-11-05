#!/usr/bin/env bash
# Wait until the host's 1-minute load average is below LIMIT (a shared host's rule, e.g. no heavy work above 40), at most
# MAX_WAIT seconds; then go on anyway with a warning (a CI step never hangs forever on a busy host).
#     tools/ci/runner/wait_load.sh LIMIT MAX_WAIT
limit="${1:-40}"; max="${2:-1800}"; waited=0
while :; do
  load=$(cut -d' ' -f1 /proc/loadavg)
  if awk -v l="$load" -v m="$limit" 'BEGIN { exit !(l < m) }'; then echo "load $load < $limit: go"; exit 0; fi
  if [ "$waited" -ge "$max" ]; then echo "::warning::load $load still >= $limit after ${max}s; going on"; exit 0; fi
  echo "load $load >= $limit: waiting"; sleep 60; waited=$((waited + 60))
done
