#!/usr/bin/env bash
# Golden replays (tools/golden.py replay SPORT): every case of every sport bit-identical. Each case runs in the
# sport's simulator image (docker --network none, the sport's limits from tools/docker_limits.py).
#     ci_checks/runner/golden.sh [--except a,b] [--only a,b]
set -uo pipefail
cd "$(dirname "$0")/../.."
py="$(bash ci_checks/runner/venv.sh)"
except=""; only=""
while [ $# -gt 0 ]; do
  case "$1" in --except) except=",$2,"; shift 2 ;; --only) only=",$2,"; shift 2 ;; *) shift ;; esac
done
fail=0; n=0
for d in sports/*/golden; do
  s=$(basename "$(dirname "$d")")
  ls -d "$d"/*/ >/dev/null 2>&1 || continue
  [ -n "$only" ] && [[ "$only" != *",$s,"* ]] && continue
  [ -n "$except" ] && [[ "$except" == *",$s,"* ]] && continue
  n=$((n + 1))
  echo "::group::golden $s"
  if "$py" tools/golden.py replay "$s"; then echo "::endgroup::"; else echo "::endgroup::"; echo "::error::golden $s differs"; fail=1; fi
done
echo "golden: $n sport(s), $([ $fail = 0 ] && echo all bit-identical || echo DIFFERENCES)"
exit $fail
