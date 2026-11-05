#!/usr/bin/env bash
# Start the fw nightly workflow (.github/workflows/fw-nightly.yml) on fw-v2's code: point the branch ci/fw-nightly at
# fw-v2's head (that push is the workflow's trigger while the file is not on the default branch, whose `schedule`
# GitHub alone honours). A crontab line on the host that starts it (paths are placeholders):
#     0 3 * * * bash /path/to/checkout/tools/ci/runner/nightly.sh >> /path/to/nightly.log 2>&1
#     tools/ci/runner/nightly.sh [REF]          (REF: default origin/fw-v2)
set -euo pipefail
repo="$(cd "$(dirname "$0")/../../.." && pwd)"
ref="${1:-origin/${EO_NIGHTLY_BRANCH:-fw-v2}}"
git -C "$repo" fetch -q origin
sha=$(git -C "$repo" rev-parse "$ref")
git -C "$repo" push -q --force origin "$sha:refs/heads/ci/fw-nightly"
echo "$(date -u +%FT%TZ) fw-nightly started on $ref ($sha)"
