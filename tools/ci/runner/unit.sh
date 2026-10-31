#!/usr/bin/env bash
# The unit tests that need no simulator (tools/ci/testmap.py UNIT: the framework packages' tests, the tools, scripts
# and players tests, the per-task copies check), with the CI venv's Python 3.12. The backends' contract tests
# (test_contract*.py: real compose and Harbor stacks) are left out; every test file gets at most TEST_TIMEOUT seconds
# (default 1200).
#   unit.sh [--select FILE]    FILE: JSON "all" or the test ids tools/ci/scope.py picked (fw-ci job unit-tests)
set -uo pipefail
cd "$(dirname "$0")/../../.."
py="$(bash tools/ci/runner/venv.sh)"
export PATH="$(dirname "$py"):$PATH" BILLIARDS_HELPER_TEST=0
sel=()
if [ "${1:-}" = --select ]; then sel=(--select "$2"); fi
# gen-2 (impl/task-cutover): a task's Harbor package is a build product (.gitignore); write the packages first, so the
# per-task tests below (test_program_play over tasks/*/) find them on a fresh checkout
python3 tools/generate.py > /dev/null || { echo "::error::tools/generate.py failed"; exit 1; }
mapfile -t tests < <(python3 tools/ci/testmap.py list unit "${sel[@]}") || { echo "::error::testmap.py failed"; exit 1; }
echo "unit tests: ${#tests[@]} of $(python3 tools/ci/testmap.py list unit | wc -l)"
fail=0
run() { echo "::group::$*"; if timeout -k 30 "${TEST_TIMEOUT:-1200}" "$@"; then echo "::endgroup::"; else echo "::endgroup::"; echo "::error::FAILED: $*"; fail=1; fi; }
for t in "${tests[@]}"; do
  [ -n "$t" ] || continue
  read -r -a argv <<< "$t"
  [ -f "${argv[0]}" ] || { echo "::error::no such test file: ${argv[0]}"; fail=1; continue; }
  run python3 "${argv[@]}"
done
echo "unit tests: $([ $fail = 0 ] && echo all passed || echo FAILURES)"
exit $fail
