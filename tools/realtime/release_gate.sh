#!/usr/bin/env bash
# The real-time path's release gate (core 0.5.41): whole matches, not the CI's slices. Run in the native sim image with
# the repository at the working directory, e.g.
#   docker run --rm --network none --cpus 4 --memory 6g --pids-limit 1024 -v $PWD:/w -w /w \
#       ghcr.io/mll-lab-nu/eai-olympiad-native:<tag> bash tools/realtime/release_gate.sh [OUT]
# 1. every native module loads as the world loads it (tools/images/native/check.py, core/tests/test_natives.py)
# 2. soccer_ssl's golden duel and match replay identically on the native and the Python path, every step, portable
#    float mode (tools/realtime/replay_identity.py; about 15 minutes each on one core)
# 3. delta observation replies rebuild the plain replies' objects over the whole golden duel, hidden and public seed
#    (tools/realtime/wire_identity.py)
# Exit 0 only when all pass; results in OUT (default: a temporary directory).
set -uo pipefail
cd "$(dirname "$0")/../.."
OUT="${1:-$(mktemp -d)}"; mkdir -p "$OUT"; rc=0
step() { echo "== $*"; "$@" || { echo "FAILED: $*"; rc=1; }; }
step python3 /opt/eo-native/check.py
step env EO_NATIVES_REQUIRED=1 python3 core/tests/test_natives.py
for case in duel-s1-A-reference match-L2-s1-reference; do
  step python3 tools/realtime/replay_identity.py "sports/soccer_ssl/golden/$case/episode.jsonl.gz" --out "$OUT/$case"
done
for mode in hidden dev; do
  step python3 tools/realtime/wire_identity.py sports/soccer_ssl/golden/duel-s1-A-reference/episode.jsonl.gz "$mode" \
      "$OUT/wire_$mode.json"
done
echo "release gate: $([ $rc = 0 ] && echo PASS || echo FAIL) (results in $OUT)"
exit $rc
