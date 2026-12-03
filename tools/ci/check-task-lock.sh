#!/usr/bin/env bash
# gen-2 (framework/task): every task's package matches its own lock file and release (the component digests of its
# files, the TaskSpec and instruction digests, the release digest; framework/task/verify.py, what the Runner checks
# at the start of a match), no seat image or practice sidecar holds a file of the secret set (framework/task/
# secretset.py: reference players and skills, graders, hidden data, official opponents), no practice service exposes
# an official opponent (framework/task/practice.py; decided 10-21), and every sport's image is
# pinned by digest (tools/images/digests.json). Plugin facts that are stale only warn. Usage: check-task-lock.sh [TASK ...]
set -uo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"; rc=0
cd "$root" || exit 2
tasks=("$@")
if [ ${#tasks[@]} -eq 0 ]; then                        # variant Tasks (tasks/<id>__<variant>/, gitignored: e.g. the champion Task) are no published Task
  for d in tasks/*/; do case "$d" in *__*) ;; *) tasks+=("$d") ;; esac; done
fi
n=0
for t in "${tasks[@]}"; do
  t="${t%/}"; [ -f "$t/manifest.lock.json" ] || continue
  out=$(python3 -m framework.task.verify "$t" 2>&1) || { echo "FAIL [task lock] $out"; rc=1; }
  n=$((n + 1))
done
python3 -m framework.task.secretset scan "${tasks[@]}" > /tmp/eo_secret_scan.$$ 2>&1 || { cat /tmp/eo_secret_scan.$$; rc=1; }
rm -f /tmp/eo_secret_scan.$$
python3 -m framework.task.practice check "${tasks[@]}" > /tmp/eo_practice.$$ 2>&1 || { cat /tmp/eo_practice.$$; rc=1; }
grep -E '^practice check' /tmp/eo_practice.$$ || true    # decided 10-21: practice shows public content only (marked
rm -f /tmp/eo_practice.$$                                # Tasks: a gap, not freezable; unmarked: FAIL)
python3 -m framework.task.images check > /dev/null || { python3 -m framework.task.images check | grep -v '^ok'; rc=1; }
python3 -m framework.task.facts check 2>/dev/null | sed 's/^/WARN [plugin facts] /'
[ $rc -eq 0 ] && echo "task locks: $n task(s) match their lock and release; secret-set scan clean; images pinned"
exit $rc
