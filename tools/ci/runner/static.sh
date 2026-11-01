#!/usr/bin/env bash
# fw-ci job `static`: tools/generate.py check and the repository's static checks (tools/ci/run_all.sh), scoped by
# tools/ci/scope.py (its output `static`):
#   static.sh all          every task (the generator, the core, framework/, ... changed): as before
#   static.sh S1,S2        only these sports changed: the generate check and the per-task checks of their tasks; the
#                          repository-wide checks all run (every task's package is written first, as they expect)
#   static.sh none         no task can have changed (docs/, a top-level README): the repository-wide checks only
# The generate check runs first, on the fresh checkout (it compares the committed Task files; writing the packages
# first would overwrite them). run_all.sh's second generate check (check-v02-shared.sh) is then skipped
# (RO_GENERATE_CHECKED), and the run scripts' model-lock test runs with the unit tests (RO_MODEL_LOCK_IN_UNIT:
# tools/ci/testmap.py), not here.
set -uo pipefail
cd "$(dirname "$0")/../../.."
py="$(bash tools/ci/runner/venv.sh)"
export PATH="$(dirname "$py"):$PATH" RO_GENERATE_CHECKED=1 RO_MODEL_LOCK_IN_UNIT=1
scope="${1:-all}"; rc=0
echo "static scope: $scope"
[ "$scope" = none ] && scope=""
if [ "$scope" = all ]; then
  python3 tools/generate.py check || rc=1
  bash tools/ci/run_all.sh || rc=1                          # writes every package first
  exit $rc
fi
read -r -a sports <<< "${scope//,/ }"
if [ ${#sports[@]} -gt 0 ]; then python3 tools/generate.py check "${sports[@]}" || rc=1; fi
python3 tools/generate.py > /dev/null || { echo "FAIL tools/generate.py"; rc=1; }
dirs=()
for s in "${sports[@]}"; do
  for d in tasks/"$s"-*/; do [ -f "$d/task.toml" ] && dirs+=("${d%/}"); done
done
if [ ${#dirs[@]} -gt 0 ]; then
  echo "per-task checks: ${#dirs[@]} task(s) of ${sports[*]}"
  bash tools/ci/run_all.sh "${dirs[@]}" || rc=1
else
  bash tools/ci/run_all.sh --repo-only || rc=1
fi
exit $rc
