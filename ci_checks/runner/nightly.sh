#!/usr/bin/env bash
# Start the fw nightly workflow on fw-v2 (crontab of host-1 while fw-nightly.yml is not on the default branch,
# whose `schedule` GitHub alone honours):  0 3 * * * bash /data/user/roboolympics-judge/ci_checks/runner/nightly.sh
set -euo pipefail
gh workflow run fw-nightly.yml --repo "${EO_RUNNER_REPO:-CHIGUI0/roboolympics}" --ref "${EO_NIGHTLY_REF:-fw-v2}"
