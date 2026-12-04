#!/usr/bin/env bash
# Golden replays (tools/golden.py replay SPORT): every case of every sport bit-identical. Each case runs in the
# sport's simulator image (docker --network none, the sport's limits from tools/docker_limits.py); EO_GOLDEN_JOBS
# sports at a time (default 4; a replay is one process, mostly one core).
#     tools/ci/runner/golden.sh [--except a,b] [--only a,b] [--shard I/N] [--mode full|pr|rep]
# --mode (fw-ci.yml, the scope's golden_mode): full (default) every case through tools/golden.py replay; pr every case but
# the long ones, rep the representative subset (tools/ci/runner/tiers.py replay, tools/ci/runner/golden_tiers.toml).
# fw-ci.yml now splits the work with tools/ci/runner/tiers.py plan and passes --only; --shard stays for a manual run.
# --shard I/N (fw-ci.yml: the golden job is N parallel shards on whichever runners are free): of the sports
# left, only those of shard I (0-based): the sports sorted by their replay seconds (SECONDS_OF below: a full fw-ci run
# on a CI host, 10-31; a sport not listed counts 30 s per case), heaviest first, each to the shard with the fewest
# seconds so far (shard N-1 starts with PRELOAD_LAST seconds: the world smoke and the sport tests run there). The
# shards of one N cover every sport exactly once; a shard with no sport passes.
set -uo pipefail
cd "$(dirname "$0")/../../.."
py="$(bash tools/ci/runner/venv.sh)" || exit 1      # no CI venv: stop (never another python)
except=""; only=""; shard=""; mode=full
while [ $# -gt 0 ]; do
  case "$1" in --except) except=",$2,"; shift 2 ;; --only) only=",$2,"; shift 2 ;; --shard) shard="$2"; shift 2 ;;
    --mode) mode="$2"; shift 2 ;; *) shift ;; esac
done
case "$mode" in full|pr|rep) ;; *) echo "golden.sh: --mode full|pr|rep, not $mode" >&2; exit 2 ;; esac
sports=()
for d in sports/*/golden; do
  s=$(basename "$(dirname "$d")")
  ls -d "$d"/*/ >/dev/null 2>&1 || continue
  [ -n "$only" ] && [[ "$only" != *",$s,"* ]] && continue
  [ -n "$except" ] && [[ "$except" == *",$s,"* ]] && continue
  [ "$mode" = full ] || [ -n "$("$py" tools/ci/runner/tiers.py cases "$s" "$mode")" ] || continue
  sports+=("$s")
done
if [ -n "$shard" ] && [ ${#sports[@]} -gt 0 ]; then
  mapfile -t sports < <("$py" - "$shard" "${sports[@]}" <<'PY'
import sys
from pathlib import Path
SECONDS_OF = {"soccer_ssl": 1223, "beachvolleyball": 731, "basketball3x3": 638, "soccer_hsl": 532, "drone": 171,
              "javelin": 168, "stuntcar": 32, "racing_full": 13}
PRELOAD_LAST = 300
i, n = (int(x) for x in sys.argv[1].split("/"))
assert 0 <= i < n, sys.argv[1]
def secs(s):
    return SECONDS_OF.get(s) or 30 * sum(1 for p in Path("sports", s, "golden").iterdir() if p.is_dir())
load = [0] * n
load[n - 1] = PRELOAD_LAST if n > 1 else 0
mine = []
for s in sorted(sys.argv[2:], key=lambda s: (-secs(s), s)):
    j = min(range(n), key=lambda j: (load[j], j))
    load[j] += secs(s)
    if j == i:
        mine.append(s)
print(f"shard {i}/{n}: {len(mine)} sport(s), ~{load[i]} s ({', '.join(f'{x}' for x in load)})", file=sys.stderr)
for s in sorted(mine):
    print(s)
PY
  )
  [ ${#sports[@]} -gt 0 ] || { echo "golden: shard $shard has no sport"; exit 0; }
fi
[ ${#sports[@]} -gt 0 ] || { echo "golden ($mode): no sport with a case to replay"; exit 0; }
# the job budget EO_GOLDEN_JOBS over the sports: few sports replay several of their cases at once (tiers.py replay)
gj="${EO_GOLDEN_JOBS:-4}"
export EO_GOLDEN_CASE_JOBS="${EO_GOLDEN_CASE_JOBS:-$(( gj / ${#sports[@]} > 0 ? gj / ${#sports[@]} : 1 ))}"
logs="$(mktemp -d)"
export py logs mode
printf '%s\n' "${sports[@]}" | xargs -P "${EO_GOLDEN_JOBS:-4}" -I{} bash -c \
  'if [ "$mode" = full ]; then "$py" tools/golden.py replay {}; else "$py" tools/ci/runner/tiers.py replay {} "$mode"; fi \
     > "$logs/{}.log" 2>&1; echo $? > "$logs/{}.rc"'
fail=0
for s in "${sports[@]}"; do
  echo "::group::golden $s"; cat "$logs/$s.log"; echo "::endgroup::"
  if [ "$(cat "$logs/$s.rc" 2>/dev/null)" != 0 ]; then echo "::error::golden $s differs"; fail=1; fi
  tail -1 "$logs/$s.log"
done
rm -rf "$logs"
echo "golden ($mode): ${#sports[@]} sport(s), $([ $fail = 0 ] && echo all bit-identical || echo DIFFERENCES)"
exit $fail
