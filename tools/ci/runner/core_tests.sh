#!/usr/bin/env bash
# The core's unit tests (core/tests/test_*.py) in the sim image, each unit in its own container (4 CPUs, 6 GiB, 1024
# pids, no network, HOME and TMPDIR in the container's own /tmp).
#   core_tests.sh [--select FILE]    FILE: JSON "all" or the test files tools/ci/scope.py picked (fw-ci job core)
# Units (tools/ci/runner/tiers.py core-units, tools/ci/runner/test_seconds.toml): a file whole, or for the longest
# files (test_core.py: 4 min alone) a part of its test functions (tools/ci/run_test_funcs.py). Two phases:
#   parallel  EO_CORE_JOBS units at a time (default: test_seconds.toml [core] jobs), longest first
#   serial    the wall-clock-sensitive functions ([core.serial]: each failed on a loaded host), alone, on a quiet host
#   skip      the known failures of test_seconds.toml [core.skip] (each with its reason, printed): run, alone; the job
#             fails when one passes (its skip has outlived its reason); the file's other functions run as usual
# A unit that fails runs its whole file once more, alone, on a quiet host (less its [core.skip] functions): a pass
# then is reported as a warning (it failed beside other tests or on wall-clock timing), a second failure fails the job.
set -uo pipefail
cd "$(dirname "$0")/../../.."
# core 0.5.41: the native sim image (tools/images/native/; the first pin with `natives`), so the native modules' tests run
# against the modules the sports' worlds load (EO_NATIVES_REQUIRED=1: a module that does not load fails its tests)
native_img="$(python3 -c 'import json; p = json.load(open("tools/images/digests.json"))["images"]
print(next((v["digest"] for k, v in sorted(p.items()) if v.get("natives") and "sumatra" not in k), ""))')"
img="${EO_SIM_IMAGE:-${native_img:-ghcr.io/mll-lab-nu/eai-olympiad:0.1.0}}"
req=0; [ -n "$native_img" ] && [ "$img" = "$native_img" ] && req=1
sel=()
if [ "${1:-}" = --select ]; then
  [ -n "${2:-}" ] && [ -f "$2" ] || { echo "::error::core_tests.sh --select: no selection file ${2:-(none given)}"; exit 1; }
  sel=(--select "$2")
fi
py="$(bash tools/ci/runner/venv.sh)" || exit 1      # no CI venv: stop (never another python)
selected="$(mktemp)"
# the selection first, into a file: testmap's own exit status (an unknown id, an unreadable file) fails the job
"$py" tools/ci/testmap.py list core "${sel[@]}" > "$selected" || { rm -f "$selected"; echo "::error::testmap.py failed"; exit 1; }
mapfile -t tests < "$selected"; rm -f "$selected"
echo "core tests: ${#tests[@]} of $(ls core/tests/test_*.py | wc -l)"
[ ${#tests[@]} -gt 0 ] && [ -n "${tests[0]}" ] || { echo "core tests: none selected"; exit 0; }
work="$(mktemp -d)"
names="$work/containers"; : > "$names"
cleanup() { while read -r n; do docker rm -f "$n" >/dev/null 2>&1; done < "$names"; rm -rf "$work"; }
trap cleanup EXIT
trap 'cleanup; exit 143' TERM
trap 'cleanup; exit 130' INT
"$py" tools/ci/runner/tiers.py core-units "${tests[@]}" > "$work/units" || { echo "::error::tiers.py core-units failed"; exit 1; }
jobs="${EO_CORE_JOBS:-$("$py" -c 'import sys, tomllib; print(tomllib.load(open(sys.argv[1], "rb"))["core"]["jobs"])' tools/ci/runner/test_seconds.toml)}"
echo "core units: $(grep -c '^parallel' "$work/units") parallel ($jobs at a time), $(grep -c '^serial' "$work/units") serial, $(grep -c '^skip' "$work/units") skipped (known failures, run to see they still fail)"
# run unit $1 (line $1 of $work/units, or the whole file $2 when given): output, exit code, seconds in $work/<tag>.*
one() {
  local i="$1" whole="${2:-}" phase est f fn extra tag cmd
  IFS=$'\t' read -r phase est f fn extra < <(sed -n "${i}p" "$work/units")
  if [ -n "$whole" ]; then                       # the whole file, less its [core.skip] functions
    fn=""; [[ "$extra" == whole:* ]] && fn="${extra#whole:}"; tag="$i.again"
  else tag="$i"; fi
  if [ -n "$fn" ]; then cmd=(python3 tools/ci/run_test_funcs.py "$f" --names "$fn"); else cmd=(python3 "$f"); fi
  local name="eo-core-${RO_CI_TAG:-local}-$$-$tag"; name="${name//./-}"
  echo "$name" >> "$work/containers"
  local t0=$SECONDS
  docker run --rm --name "$name" --network none --cpus 4 --memory 6g --pids-limit 1024 --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e TMPDIR=/tmp -e MUJOCO_GL=osmesa -e PYOPENGL_PLATFORM=osmesa -e EO_NATIVES_REQUIRED="$req" \
      -v "$PWD:/w" -w /w "$img" "${cmd[@]}" > "$work/$tag.log" 2>&1
  echo $? > "$work/$tag.rc"; echo "$((SECONDS - t0))" > "$work/$tag.s"
}
export -f one
export work img req
npar=$(grep -c '^parallel' "$work/units")
[ "$npar" -gt 0 ] && seq 1 "$npar" | xargs -r -P "$jobs" -I{} bash -c 'one {}'
total=$(wc -l < "$work/units")
for i in $(seq $((npar + 1)) "$total"); do
  [ "$(cut -f1 <(sed -n "${i}p" "$work/units"))" = skip ] || bash tools/ci/runner/wait_load.sh 32 900 >/dev/null
  one "$i"
done
fail=0 flaky=0 retried=" "
for i in $(seq 1 "$total"); do
  IFS=$'\t' read -r phase est f fn extra < <(sed -n "${i}p" "$work/units")
  if [ "$phase" = skip ]; then                   # a known failure: said with its reason, and it must still fail
    echo "::group::$f $fn (skipped: a known failure, run to see it still fails) $(cat "$work/$i.s" 2>/dev/null || echo '?') s"
    cat "$work/$i.log" 2>/dev/null; echo "::endgroup::"
    echo "::notice::core tests: skipped $f $fn: $extra"
    if [ "$(cat "$work/$i.rc" 2>/dev/null)" = 0 ]; then
      echo "::error::$f $fn passes now: remove its [core.skip] entry (tools/ci/runner/test_seconds.toml) and its KNOWN_ISSUES note"; fail=1
    fi
    continue
  fi
  label="$f${fn:+ (part: $(tr ',' '\n' <<< "$fn" | wc -l) functions)}${phase/parallel/}"
  echo "::group::$label $(cat "$work/$i.s" 2>/dev/null || echo '?') s"; cat "$work/$i.log" 2>/dev/null; echo "::endgroup::"
  [ "$(cat "$work/$i.rc" 2>/dev/null)" = 0 ] && continue
  if [[ "$retried" == *" $f "* ]]; then continue; fi        # this file already ran again whole
  retried="$retried$f "
  bash tools/ci/runner/wait_load.sh 32 900
  one "$i" whole
  echo "::group::$f (again, whole, alone on a quiet host) $(cat "$work/$i.again.s") s"; cat "$work/$i.again.log"; echo "::endgroup::"
  if [ "$(cat "$work/$i.again.rc")" = 0 ]; then
    flaky=$((flaky + 1)); echo "::warning::$f failed once (beside other tests or on wall-clock timing) and passed whole, alone"
  else
    echo "::error::FAILED: $f"; fail=1
  fi
done
echo "core tests: ${#tests[@]} file(s) in $total unit(s), $([ $fail = 0 ] && echo all passed || echo FAILURES)$([ $flaky = 0 ] || echo ", $flaky passed only alone")"
exit $fail
