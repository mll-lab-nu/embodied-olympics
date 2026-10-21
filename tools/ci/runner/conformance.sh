#!/usr/bin/env bash
# The framework conformance cases (tools/conformance.py, tools/conformance.toml) one after another; results under
# OUT (default _conformance/). P2 needs the soccer joint-level v5 task in build/pilot_tasks (built here when absent).
#     tools/ci/runner/conformance.sh [P0 P1 ...]
set -uo pipefail
cd "$(dirname "$0")/../../.."
py="$(bash tools/ci/runner/venv.sh)"
out="${OUT:-_conformance}"; mkdir -p "$out"
cases=("$@"); [ ${#cases[@]} -eq 0 ] && cases=(P0 P1 P2 P3 P4 P5)
fail=0
for c in "${cases[@]}"; do
  if [ "$c" = P2 ] && [ ! -d build/pilot_tasks ]; then
    "$py" tools/pilots/soccer_joint/make_v5_tasks.py build/pilot_tasks || { echo "::error::P2: cannot build the v5 task"; fail=1; continue; }
  fi
  echo "::group::conformance $c"
  bash tools/ci/runner/wait_load.sh 40 3600
  if "$py" tools/conformance.py --case "$c" --out "$out/$c"; then echo "::endgroup::"; else echo "::endgroup::"; echo "::error::conformance $c failed"; fail=1; fi
  [ -f "$out/$c/results.md" ] && cat "$out/$c/results.md"
done
exit $fail
