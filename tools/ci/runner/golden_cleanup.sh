#!/usr/bin/env bash
# Remove the containers one CI job started for golden replays, the world smoke and the sport tests: the names
# golden-TAG-*, eo-facts-TAG-*, eo-smoke-TAG-* and eo-stest-TAG-* (tools/golden.py, framework/task/facts.py,
# tools/ci/world_smoke.py, tools/ci/runner/sport_tests.sh with
# RO_CI_TAG=TAG; fw-ci.yml sets TAG = ci<run id>-<attempt>). Only those, by exact name: never another job's or anyone
# else's container. A replay that outlived its job (10-30: the docker client was killed, the container ran 6-9 h on)
# ends here at the latest.
#     tools/ci/runner/golden_cleanup.sh TAG
set -uo pipefail
tag="${1:?usage: golden_cleanup.sh TAG}"
case "$tag" in *[!A-Za-z0-9_.-]*) echo "golden_cleanup: bad tag $tag" >&2; exit 2 ;; esac
n=0
for prefix in "golden-$tag-" "eo-facts-$tag-" "eo-smoke-$tag-" "eo-stest-$tag-"; do
  while read -r name; do
    case "$name" in
      "$prefix"*) docker rm -f "$name" >/dev/null && { echo "removed $name"; n=$((n + 1)); } ;;
    esac
  done < <(docker ps -a --filter "name=^$prefix" --format '{{.Names}}')
done
echo "golden_cleanup: $n container(s) of job $tag removed"
