#!/usr/bin/env bash
# The metering files of the v0.2 parts stay byte-identical to the legacy reference copies (rule I2 of
# docs/benchmarks/roboolympics-rules.md): core/metering/think_clock.py and players/metering/think_proxy.py = table
# tennis duel's, core/metering/api_errors.py = scripts/olympiad/api_errors.py. The generators and the players list
# check themselves.
set -uo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"; rc=0
ref="$root/scripts/olympiad/tabletennis/duel/environment/sim"
for pair in "core/metering/think_clock.py:$ref/think_clock.py" "players/metering/think_proxy.py:$ref/think_proxy.py" \
            "core/metering/api_errors.py:$root/scripts/olympiad/api_errors.py"; do
  a="$root/${pair%%:*}"; b="${pair#*:}"
  cmp -s "$a" "$b" || { echo "FAIL [v0.2 shared] ${pair%%:*} differs from ${b#$root/}"; rc=1; }
done
python3 "$root/tools/generate.py" check || rc=1                  # v0.2 tasks are what tools/generate.py writes
python3 "$root/players/players.py" check || rc=1                 # the players list
python3 "$root/tools/capabilities.py" check || rc=1             # every sport's [capabilities]
[ $rc -eq 0 ] && echo "v0.2 shared files: identical; generator and players list ok"; exit $rc
