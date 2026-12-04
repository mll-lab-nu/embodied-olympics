#!/usr/bin/env bash
# Whether this repository's self-hosted CI runners are online, for a watchdog: lists every runner (name, status, busy,
# labels) through the gh CLI's own login (no token in any file) and exits non-zero when, for a required label, no
# runner with it is online. All four runners of the repository were once offline for days after a host reboot,
# unnoticed (setup.sh failed at boot); a cron line or watchdog calling this alerts on it.
#
#   tools/ci/runner/check_online.sh [LABEL ...]   default labels: eo-ci eo-ci-light (the heavy and the light jobs)
#
# Settings: EO_RUNNER_REPO=OWNER/REPO (default: this checkout's GitHub origin), or EO_RUNNER_ENV (a site file, as
# setup.sh). Exit 0: each label has an online runner; 1: a label has none (named on stderr); 2: gh could not list them.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
if [ -n "${EO_RUNNER_ENV:-}" ]; then set -a; . "$EO_RUNNER_ENV"; set +a; fi
repo="${EO_RUNNER_REPO:-$(git -C "$here/../../.." remote get-url origin 2>/dev/null \
  | sed -E 's#^(git@github\.com:|https://github\.com/)##; s#\.git$##')}"
[ -n "$repo" ] || { echo "check_online: set EO_RUNNER_REPO=OWNER/REPO (no GitHub origin in this checkout)" >&2; exit 2; }
labels=("$@"); [ ${#labels[@]} -gt 0 ] || labels=(eo-ci eo-ci-light)
rows="$(gh api --paginate "repos/$repo/actions/runners" \
  --jq '.runners[] | "\(.name)\t\(.status)\tbusy=\(.busy)\t\([.labels[].name] | join(","))"')" || {
  echo "check_online: gh could not list the runners of $repo (gh auth status; admin rights on the repository)" >&2; exit 2; }
printf '%s\n' "$rows" | sed '/^$/d' | column -t -s $'\t' 2>/dev/null || printf '%s\n' "$rows"
rc=0
for l in "${labels[@]}"; do
  n=$(printf '%s\n' "$rows" | awk -F'\t' -v l="$l" '$2 == "online" { split($4, a, ","); for (i in a) if (a[i] == l) { c++; break } } END { print c + 0 }')
  if [ "$n" -gt 0 ]; then
    echo "label $l: $n runner(s) online"
  else
    echo "check_online: no runner with label $l is online in $repo: after a reboot start them (tools/ci/runner/README.md, \"After a reboot\")" >&2
    rc=1
  fi
done
exit $rc
