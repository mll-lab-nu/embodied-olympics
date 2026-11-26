#!/usr/bin/env bash
# Build the Embodied Olympics simulator images from tools/images/<name>/ (build context: the image directory):
#   tools/images/olympiad/            -> eai-olympiad            (every sport's `sim` service except the ones below)
#   tools/images/olympiad-soccer/     -> eai-olympiad-soccer     (soccer_hsl)
#   tools/images/olympiad-ssl-sumatra/ -> eai-olympiad-ssl-sumatra (soccer_ssl's practice player: TIGERs Mannheim's
#                                       Sumatra, unmodified; their non-commercial licence; NOTICE + sources inside)
#   tools/images/train-kit/           -> eai-train-kit           (the GPU training kit's /opt/train)
#   tools/images/train-base/          -> eai-train-base          (python base + /opt/train: the FROM of kit seat images;
#                                                                  built after train-kit)
#   tools/images/native/              -> eai-<base>-native       (a base above plus the core's native modules; its own
#                                                                  script: tools/images/native/build.sh, run after them)
# Tag: $RCB_IMAGE_REGISTRY/eai-<name>:<tools/images/<name>/VERSION> (default registry: the one the tasks pin).
# Usage: tools/build_images.sh [name ...]      (default: every tools/images/*/)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
REG="${RCB_IMAGE_REGISTRY:-ghcr.io/mll-lab-nu}"
names=("$@"); [ ${#names[@]} -eq 0 ] && names=($(cd tools/images && ls -d */ | tr -d / | grep -vx -e train-base -e native) train-base)
for name in "${names[@]}"; do
  if [ "$name" = native ]; then bash tools/images/native/build.sh; continue; fi
  dir=tools/images/$name; VER="$(cat "$dir/VERSION")"
  echo "+ docker build -t $REG/eai-$name:$VER -f $dir/Dockerfile $dir"
  docker build -t "$REG/eai-$name:$VER" -f "$dir/Dockerfile" "$dir"
done
