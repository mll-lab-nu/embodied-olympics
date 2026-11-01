#!/usr/bin/env bash
# The core's unit tests (core/tests/test_*.py) in the sim image, each in its own container with the limits its
# docstring names (no network). Several tests time wall-clock deadlines: run them on a quiet host (wait_load.sh).
#   core_tests.sh [--select FILE]    FILE: JSON "all" or the test files tools/ci/scope.py picked (fw-ci job core)
set -uo pipefail
cd "$(dirname "$0")/../../.."
img="${EO_SIM_IMAGE:-ghcr.io/mll-lab-nu/eai-olympiad:0.1.0}"
py="$(bash tools/ci/runner/venv.sh)"
sel=()
if [ "${1:-}" = --select ]; then sel=(--select "$2"); fi
mapfile -t tests < <("$py" tools/ci/testmap.py list core "${sel[@]}") || { echo "::error::testmap.py failed"; exit 1; }
echo "core tests: ${#tests[@]} of $(ls core/tests/test_*.py | wc -l)"
run() {
  docker run --rm --network none --cpus 4 --memory 6g --pids-limit 1024 --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e MUJOCO_GL=osmesa -e PYOPENGL_PLATFORM=osmesa -v "$PWD:/w" -w /w "$img" python3 "$1"
}
fail=0
for t in "${tests[@]}"; do
  [ -n "$t" ] || continue
  echo "::group::$t"
  if run "$t"; then
    echo "::endgroup::"
  else
    # some tests time wall-clock deadlines and fail on a loaded host (FWRACE 10-20, problem 6): once more when it
    # is quiet; a pass then is reported as flaky, a second failure fails the job
    echo "::endgroup::"; echo "::group::$t (again, on a quiet host)"
    bash tools/ci/runner/wait_load.sh 32 900
    if run "$t"; then
      echo "::endgroup::"; echo "::warning::$t failed once and passed on the retry (wall-clock timing on a loaded host)"
    else
      echo "::endgroup::"; echo "::error::FAILED: $t"; fail=1
    fi
  fi
done
echo "core tests: $([ $fail = 0 ] && echo all passed || echo FAILURES)"
exit $fail
