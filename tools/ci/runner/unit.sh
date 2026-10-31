#!/usr/bin/env bash
# The unit tests that need no simulator (the framework packages, the tools, scripts and players tests; the list of
# .github/workflows/static-checks.yml plus framework/*/tests), with the CI venv's Python 3.12. The backends' contract
# tests (test_contract*.py: real compose and Harbor stacks) are left out; every test file gets at most TEST_TIMEOUT
# seconds (default 1200).
set -uo pipefail
cd "$(dirname "$0")/../../.."
py="$(bash tools/ci/runner/venv.sh)"
export PATH="$(dirname "$py"):$PATH" BILLIARDS_HELPER_TEST=0
# gen-2 (impl/task-cutover): a task's Harbor package is a build product (.gitignore); write the packages first, so the
# per-task tests below (test_program_play over tasks/*/) find them on a fresh checkout
python3 tools/generate.py > /dev/null || { echo "::error::tools/generate.py failed"; exit 1; }
fail=0
run() { echo "::group::$*"; if timeout -k 30 "${TEST_TIMEOUT:-1200}" "$@"; then echo "::endgroup::"; else echo "::endgroup::"; echo "::error::FAILED: $*"; fail=1; fi; }
for t in framework/*/tests/test_*.py; do
  case "$(basename "$t")" in test_contract*) echo "skip $t (real backends)"; continue;; esac
  [ -f "$t" ] && run python3 "$t"
done
run python3 tools/olympiad/test_dispatch.py
run python3 tools/olympiad/test_program_play.py
for t in tasks/*/; do run python3 tools/olympiad/test_program_play.py "$t"; done
for t in tools/olympiad/test_sol_route.py tools/olympiad/test_codex_sub.py tools/olympiad/test_harbor_guard.py \
         tools/olympiad/test_run_plan.py tools/ci/test_robot_limits.py tools/ci/test_hidden_seeds.py tools/ci/test_scope.py tools/test_golden.py \
         tools/test_check.py tools/test_seed_count.py tools/test_docker_limits.py tools/olympiad/test_live_queue_resume.py \
         players/metering/test_think_proxy.py players/harnesses/test_model_guard.py bodies/tests/test_limits.py \
         bodies/tests/test_opencontrol.py bodies/tests/test_booster_models.py bodies/tests/test_sensing.py bodies/tests/test_gain_bounds.py framework/skilleval/tests/test_skilleval.py tools/test_generate.py \
         tools/test_conformance.py tools/test_pool.py tools/olympiad/test_matchrun.py tools/test_collect.py \
         players/harnesses/test_seat_session.py players/harnesses/test_stub_wake.py players/harnesses/test_minish.py players/harnesses/test_persistence.py; do
  run python3 "$t"
done
for t in airhockey audience billiards delivery program quality racing soccer; do
  run python3 "tools/olympiad/test_broadcast_$t.py"
done
echo "unit tests: $([ $fail = 0 ] && echo all passed || echo FAILURES)"
exit $fail
