#!/usr/bin/env bash
# World-builds smoke (tools/ci/world_smoke.py) of the given sports, or of every sport: each task's world built in the
# sport's simulator image (framework.task.facts probe) and the seat toolkit's one-step smoke where the sport has one.
# Soccer and soccer_hsl are included (their golden replays run nightly; the smoke is cheap). EO_SMOKE_JOBS sports at a
# time (default 4).
#     tools/ci/runner/world_smoke.sh [--only a,b]
set -uo pipefail
cd "$(dirname "$0")/../../.."
py="$(bash tools/ci/runner/venv.sh)" || exit 1      # no CI venv: stop (never another python)
only=""
while [ $# -gt 0 ]; do
  case "$1" in --only) only=",$2,"; shift 2 ;; *) shift ;; esac
done
sports=()
for f in sports/*/sport.toml; do
  s=$(basename "$(dirname "$f")")
  [ -n "$only" ] && [[ "$only" != *",$s,"* ]] && continue
  sports+=("$s")
done
logs="$(mktemp -d)"
export py logs
printf '%s\n' "${sports[@]}" | xargs -P "${EO_SMOKE_JOBS:-4}" -I{} bash -c \
  '"$py" tools/ci/world_smoke.py {} > "$logs/{}.log" 2>&1; echo $? > "$logs/{}.rc"'
fail=0
for s in "${sports[@]}"; do
  echo "::group::world smoke $s"; cat "$logs/$s.log"; echo "::endgroup::"
  if [ "$(cat "$logs/$s.rc" 2>/dev/null)" != 0 ]; then echo "::error::world smoke $s failed (the world or the seat toolkit does not build)"; fail=1; fi
done
rm -rf "$logs"
echo "world smoke: ${#sports[@]} sport(s), $([ $fail = 0 ] && echo all build || echo FAILURES)"
exit $fail
