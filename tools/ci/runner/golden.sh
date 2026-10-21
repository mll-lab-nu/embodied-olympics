#!/usr/bin/env bash
# Golden replays (tools/golden.py replay SPORT): every case of every sport bit-identical. Each case runs in the
# sport's simulator image (docker --network none, the sport's limits from tools/docker_limits.py); EO_GOLDEN_JOBS
# sports at a time (default 4; a replay is one process, mostly one core).
#     tools/ci/runner/golden.sh [--except a,b] [--only a,b]
set -uo pipefail
cd "$(dirname "$0")/../../.."
py="$(bash tools/ci/runner/venv.sh)"
except=""; only=""
while [ $# -gt 0 ]; do
  case "$1" in --except) except=",$2,"; shift 2 ;; --only) only=",$2,"; shift 2 ;; *) shift ;; esac
done
sports=()
for d in sports/*/golden; do
  s=$(basename "$(dirname "$d")")
  ls -d "$d"/*/ >/dev/null 2>&1 || continue
  [ -n "$only" ] && [[ "$only" != *",$s,"* ]] && continue
  [ -n "$except" ] && [[ "$except" == *",$s,"* ]] && continue
  sports+=("$s")
done
logs="$(mktemp -d)"
export py logs
printf '%s\n' "${sports[@]}" | xargs -P "${EO_GOLDEN_JOBS:-4}" -I{} bash -c \
  '"$py" tools/golden.py replay {} > "$logs/{}.log" 2>&1; echo $? > "$logs/{}.rc"'
fail=0
for s in "${sports[@]}"; do
  echo "::group::golden $s"; cat "$logs/$s.log"; echo "::endgroup::"
  if [ "$(cat "$logs/$s.rc" 2>/dev/null)" != 0 ]; then echo "::error::golden $s differs"; fail=1; fi
  tail -1 "$logs/$s.log"
done
rm -rf "$logs"
echo "golden: ${#sports[@]} sport(s), $([ $fail = 0 ] && echo all bit-identical || echo DIFFERENCES)"
exit $fail
