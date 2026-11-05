#!/usr/bin/env bash
# Build the Embodied Olympics simulator images from tools/images/<name>/ (build context: the image directory):
#   tools/images/olympiad/            -> eai-olympiad            (every sport's `sim` service except billiards)
#   tools/images/olympiad-billiards/  -> eai-olympiad-billiards  (billiards)
#   tools/images/olympiad-soccer/     -> eai-olympiad-soccer     (soccer)
#   tools/images/olympiad-tennis-h1/  -> eai-olympiad-tennis-h1  (tennis_h1)
#   tools/images/olympiad-sim3d/      -> eai-olympiad-sim3d      (sim3d: rcssservermj + Apollo3D)
#   tools/images/olympiad-ssl-sumatra/ -> eai-olympiad-ssl-sumatra (soccer_ssl's practice player: TIGERs Mannheim's
#                                       Sumatra, unmodified; their non-commercial licence; NOTICE + sources inside)
#   tools/images/train-kit/           -> eai-train-kit           (the GPU training kit's /opt/train)
#   tools/images/train-base/          -> eai-train-base          (python base + /opt/train: the FROM of kit seat images;
#                                                                  built after train-kit)
# Tag: $RCB_IMAGE_REGISTRY/eai-<name>:<tools/images/<name>/VERSION> (default registry: the one the tasks pin).
# Usage: tools/build_images.sh [name ...]      (default: every tools/images/*/)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
REG="${RCB_IMAGE_REGISTRY:-ghcr.io/mll-lab-nu}"
names=("$@"); [ ${#names[@]} -eq 0 ] && names=($(cd tools/images && ls -d */ | tr -d / | grep -vx train-base) train-base)
for name in "${names[@]}"; do
  dir=tools/images/$name; VER="$(cat "$dir/VERSION")"
  echo "+ docker build -t $REG/eai-$name:$VER -f $dir/Dockerfile $dir"
  docker build -t "$REG/eai-$name:$VER" -f "$dir/Dockerfile" "$dir"
done
