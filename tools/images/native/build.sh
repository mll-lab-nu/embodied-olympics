#!/usr/bin/env bash
# Build the native variants of the sim images (tools/images/native/Dockerfile): each base image of VARIANTS, by its
# pinned ID (tools/images/digests.json), plus one layer with the core's native modules. The context is this directory
# plus core/native/ (the C sources and build.py), staged in a temporary directory.
#   tools/images/native/build.sh [TAG]     TAG: the tag of the new images (default: VERSION); e.g. a candidate tag
# Prints each new image's ID; pin it with `python3 -m framework.task.images pin TAG` (or by hand) before generating.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"; cd "$ROOT"
HERE=tools/images/native
TAG="${1:-$(cat $HERE/VERSION)}"
ctx="$(mktemp -d)"; trap 'rm -rf "$ctx"' EXIT
cp $HERE/Dockerfile $HERE/check.py "$ctx/"
mkdir "$ctx/native"; cp core/native/*.c core/native/build.py "$ctx/native/"
while read -r base out; do
  case "$base" in ''|'#'*) continue ;; esac
  # the base by its pinned image ID (any local tag of that ID: e.g. the CI hosts' eo-ci-pin/<name>:<id12>)
  want="$(python3 -c 'import json,sys; print(json.load(open("tools/images/digests.json"))["images"][sys.argv[1]]["digest"])' "$base")"
  ref="$(docker image inspect --format '{{index .RepoTags 0}}' "$want" 2>/dev/null)" \
      || { echo "base $base ($want) is not on this host" >&2; exit 1; }
  echo "+ docker build --build-arg BASE=$ref (= $base, $want) -t $out:$TAG"
  docker build --pull=false --build-arg "BASE=$ref" -t "$out:$TAG" -f "$ctx/Dockerfile" "$ctx"
  [ "$(docker image inspect --format '{{.Id}}' "$ref")" = "$want" ] || { echo "base $ref moved during the build" >&2; exit 1; }
  echo "$out:$TAG $(docker image inspect --format '{{.Id}}' "$out:$TAG")"
done < $HERE/VARIANTS
