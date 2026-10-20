#!/usr/bin/env bash
# The core's unit tests (core/tests/test_*.py) in the sim image, each in its own container with the limits its
# docstring names (no network). Several tests time wall-clock deadlines: run them on a quiet host (wait_load.sh).
set -uo pipefail
cd "$(dirname "$0")/../.."
img="${EO_SIM_IMAGE:-ghcr.io/mll-lab-nu/eai-olympiad:0.1.0}"
fail=0
for t in core/tests/test_*.py; do
  echo "::group::$t"
  if docker run --rm --network none --cpus 4 --memory 6g --pids-limit 1024 --user "$(id -u):$(id -g)" \
       -e HOME=/tmp -e MUJOCO_GL=osmesa -e PYOPENGL_PLATFORM=osmesa -v "$PWD:/w" -w /w "$img" python3 "$t"; then
    echo "::endgroup::"
  else
    echo "::endgroup::"; echo "::error::FAILED: $t"; fail=1
  fi
done
echo "core tests: $([ $fail = 0 ] && echo all passed || echo FAILURES)"
exit $fail
