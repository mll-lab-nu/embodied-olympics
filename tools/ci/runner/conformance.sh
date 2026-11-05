#!/usr/bin/env bash
# The framework conformance cases (tools/conformance.py, tools/conformance.toml) one after another; results under
# OUT (default _conformance/).
#     tools/ci/runner/conformance.sh [P0 P1 ...]
set -uo pipefail
cd "$(dirname "$0")/../../.."
py="$(bash tools/ci/runner/venv.sh)"
out="${OUT:-_conformance}"; mkdir -p "$out"
cases=("$@"); [ ${#cases[@]} -eq 0 ] && cases=(P0 P1 P3 P4 P5)
fail=0
for c in "${cases[@]}"; do
  echo "::group::conformance $c"
  bash tools/ci/runner/wait_load.sh 40 3600
  if "$py" tools/conformance.py --case "$c" --out "$out/$c"; then echo "::endgroup::"; else echo "::endgroup::"; echo "::error::conformance $c failed"; fail=1; fi
  [ -f "$out/$c/results.md" ] && cat "$out/$c/results.md"
done
exit $fail
