#!/usr/bin/env bash
# fw-ci job `static`: tools/generate.py check and the repository's static checks (tools/ci/run_all.sh), scoped by
# tools/ci/scope.py (its output `static`):
#   static.sh all          every task (the generator, the core, framework/, ... changed): as before
#   static.sh S1,S2        only these sports changed: the generate check and the per-task checks of their tasks; the
#                          repository-wide checks all run (every task's package is written first, as they expect)
#   static.sh none         no task can have changed (docs/, a top-level README): the repository-wide checks only
# The generate check runs on a fresh second worktree of the commit, beside the other checks (it compares the committed
# Task files; writing the packages first would overwrite them). run_all.sh's second generate check (check-v02-shared.sh) is then skipped
# (RO_GENERATE_CHECKED), and the run scripts' model-lock test runs with the unit tests (RO_MODEL_LOCK_IN_UNIT:
# tools/ci/testmap.py), not here.
set -uo pipefail
cd "$(dirname "$0")/../../.."
py="$(bash tools/ci/runner/venv.sh)" || exit 1      # no CI venv: stop (never another python)
export PATH="$(dirname "$py"):$PATH" RO_GENERATE_CHECKED=1 RO_MODEL_LOCK_IN_UNIT=1
scope="${1:-all}"; rc=0
echo "static scope: $scope"
[ "$scope" = none ] && scope=""
# The generate check compares the committed Task files with what tools/generate.py writes, so it needs a tree the
# packages were not written into: it runs in a second worktree of this commit, beside the checks below (it took
# 66-78 s of the 4-minute job before them).
gen_check() {   # gen_check [SPORT...]: start the check in the background; gen_wait collects it
  gwt="$(mktemp -d)/tree"
  git worktree add -q --detach "$gwt" HEAD || { echo "FAIL git worktree add"; return 1; }
  ( cd "$gwt" && python3 tools/generate.py check "$@" ) > "$gwt.log" 2>&1 &
  gpid=$!
}
gen_wait() {
  [ -n "${gpid:-}" ] || return 0
  wait "$gpid" || rc=1
  cat "$gwt.log"
  git worktree remove --force "$gwt" >/dev/null 2>&1 || rm -rf "$gwt"
}
if [ "$scope" = all ]; then
  gen_check || rc=1
  bash tools/ci/run_all.sh || rc=1                          # writes every package first
  gen_wait
  exit $rc
fi
read -r -a sports <<< "${scope//,/ }"
if [ ${#sports[@]} -gt 0 ]; then gen_check "${sports[@]}" || rc=1; fi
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
gen_wait
exit $rc
