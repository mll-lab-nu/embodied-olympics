#!/usr/bin/env bash
# The unit tests that need no simulator (tools/ci/testmap.py UNIT: the framework packages' tests, the tools, scripts
# and players tests, the per-task copies check), with the CI venv's Python 3.12. The backends' contract tests
# (test_contract*.py: real compose and Harbor stacks) are left out; every test file gets at most TEST_TIMEOUT seconds
# (default 1200).
#   unit.sh [--select FILE]    FILE: JSON "all" or the test ids tools/ci/scope.py picked (fw-ci job unit-tests)
# EO_UNIT_JOBS test files at a time (default 6; fw-ci.yml caps the step at 4 CPUs: the tests mostly wait), the longest
# first (tools/ci/runner/test_seconds.toml [unit.file_s]): the whole list took about 12 min one at a time. A file that fails runs once more alone after the others: a pass then is reported as a
# warning (it failed beside other tests or on wall-clock timing, e.g. framework/run/tests/test_run.py's credential
# re-delivery test, 5 failures on unrelated branches 11-07 to 11-13), a second failure fails the job.
set -uo pipefail
cd "$(dirname "$0")/../../.."
sel=()
if [ "${1:-}" = --select ]; then
  [ -n "${2:-}" ] && [ -f "$2" ] || { echo "::error::unit.sh --select: no selection file ${2:-(none given)}"; exit 1; }
  sel=(--select "$2")
fi
py="$(bash tools/ci/runner/venv.sh)" || exit 1      # no CI venv: stop (never another python)
export PATH="$(dirname "$py"):$PATH"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
# the selection first (a missing file, an unreadable one or an id no unit test has fails here, before anything runs)
python3 tools/ci/testmap.py list unit "${sel[@]}" > "$work/selected" || { echo "::error::testmap.py failed"; exit 1; }
# gen-2 (impl/task-cutover): a task's Harbor package is a build product (.gitignore); write the packages first, so the
# per-task tests below (test_program_play over tasks/*/) find them on a fresh checkout
python3 tools/generate.py > /dev/null || { echo "::error::tools/generate.py failed"; exit 1; }
mapfile -t tests < "$work/selected"
echo "unit tests: ${#tests[@]} of $(python3 tools/ci/testmap.py list unit | wc -l), ${EO_UNIT_JOBS:-6} at a time"
fail=0 n=0
: > "$work/list"
for t in "${tests[@]}"; do
  [ -n "$t" ] || continue
  read -r -a argv <<< "$t"
  [ -f "${argv[0]}" ] || { echo "::error::no such test file: ${argv[0]}"; fail=1; continue; }
  n=$((n + 1)); printf '%s\n' "$t" >> "$work/list"
done
python3 tools/ci/runner/tiers.py unit-order < "$work/list" > "$work/list.sorted" && mv "$work/list.sorted" "$work/list"
one() {   # test number $1 (line $1 of $work/list): its output, exit code and seconds
  local t; t="$(sed -n "${1}p" "$work/list")"
  local -a argv; read -r -a argv <<< "$t"
  local t0=$SECONDS
  timeout -k 30 "$TEST_TIMEOUT" python3 "${argv[@]}" > "$work/$1.log" 2>&1; echo $? > "$work/$1.rc"
  echo "$((SECONDS - t0))" > "$work/$1.s"
}
export -f one
export work TEST_TIMEOUT="${TEST_TIMEOUT:-1200}"
[ "$n" -gt 0 ] && seq 1 "$n" | xargs -r -P "${EO_UNIT_JOBS:-6}" -I{} bash -c 'one {}'
flaky=0
for i in $(seq 1 "$n"); do
  t="$(sed -n "${i}p" "$work/list")"
  echo "::group::python3 $t ($(cat "$work/$i.s" 2>/dev/null || echo '?') s)"; cat "$work/$i.log" 2>/dev/null; echo "::endgroup::"
  [ "$(cat "$work/$i.rc" 2>/dev/null)" = 0 ] && continue
  echo "::group::python3 $t (again, alone)"
  one "$i"; cat "$work/$i.log"; echo "::endgroup::"
  if [ "$(cat "$work/$i.rc")" = 0 ]; then
    flaky=$((flaky + 1)); echo "::warning::python3 $t failed beside other tests and passed alone (timing or a shared resource)"
  else
    echo "::error::FAILED: python3 $t"; fail=1
  fi
done
echo "unit tests: $n file(s), $([ $fail = 0 ] && echo all passed || echo FAILURES)$([ $flaky = 0 ] || echo ", $flaky passed only alone")"
exit $fail
