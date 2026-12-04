#!/usr/bin/env bash
# The framework conformance cases (tools/conformance.py, tools/conformance.toml) one after another; results under
# OUT (default _conformance/). A case whose stack does not fit on this host (tools/conformance.py exit 3, "skipped:
# no capacity") is a warning, not a failure; the nightly runs on the 90-vCPU runners (eo-gcp) where every case fits.
#     tools/ci/runner/conformance.sh [P0 P1 ...]
set -uo pipefail
cd "$(dirname "$0")/../../.."
py="$(bash tools/ci/runner/venv.sh)" || exit 1      # no CI venv: stop (never another python)
out="${OUT:-_conformance}"; mkdir -p "$out"
cases=("$@"); [ ${#cases[@]} -eq 0 ] && cases=(P0 P1 P3 P4 P5)
fail=0; skipped=()
for c in "${cases[@]}"; do
  echo "::group::conformance $c"
  bash tools/ci/runner/wait_load.sh 40 3600
  "$py" tools/conformance.py --case "$c" --out "$out/$c"; rc=$?
  echo "::endgroup::"
  case $rc in
    0) ;;
    3) echo "::warning::conformance $c skipped: no capacity on $(hostname) (its stack needs more CPUs than this host has free; see the SKIP row)"
       skipped+=("$c") ;;
    *) echo "::error::conformance $c failed"; fail=1 ;;
  esac
  [ -f "$out/$c/results.md" ] && cat "$out/$c/results.md"
done
[ ${#skipped[@]} -gt 0 ] && echo "skipped (no capacity): ${skipped[*]}"
[ -n "${GITHUB_STEP_SUMMARY:-}" ] && [ ${#skipped[@]} -gt 0 ] && \
  echo "conformance skipped for lack of capacity on $(hostname): ${skipped[*]}" >> "$GITHUB_STEP_SUMMARY"
exit $fail
