#!/usr/bin/env bash
# Run every per-task check on the given task dirs (default: all of tasks/*), then repo-level checks.
# Needs python3 >= 3.11 (tomllib).
#   run_all.sh [TASK_DIR ...]    run_all.sh --repo-only (fw CI, a change no task can see: the repo-level checks only)
# fw CI (tools/ci/runner/static.sh) sets RO_GENERATE_CHECKED=1 (it ran tools/generate.py check itself: no second one in
# check-v02-shared.sh) and RO_MODEL_LOCK_IN_UNIT=1 (test_model_lock.py runs with the unit tests, tools/ci/testmap.py).
set -uo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"; rc=0
repo_only=0
if [ "${1:-}" = --repo-only ]; then repo_only=1; shift; fi
# gen-2: a task's Harbor package is a build product (.gitignore; only the Task's own files are committed): write the
# packages first, so that every check below sees them; check-task-lock.sh then checks each against its lock
if [ $# -eq 0 ] && [ $repo_only = 0 ]; then python3 "$root/tools/generate.py" > /dev/null || { echo "FAIL tools/generate.py"; rc=1; }; fi
tasks=("$@")
if [ ${#tasks[@]} -eq 0 ] && [ $repo_only = 0 ]; then   # variant Tasks (tasks/<id>__<variant>/, gitignored: e.g. the champion Task) are no published Task
  for d in "$root"/tasks/*/; do case "$(basename "$d")" in *__*) ;; *) tasks+=("$d") ;; esac; done
fi
for t in "${tasks[@]}"; do
  t="${t%/}"; [ -f "$t/task.toml" ] || continue
  for c in check-task-structure check-task-fields check-dockerfile check-instruction check-verifier-isolation \
           check-instance-copies check-standard-agent-image check-seat-isolation; do
    bash "$root/tools/ci/$c.sh" "$t" || rc=1
  done
done
bash "$root/tools/ci/check-dataset-manifest.sh" || rc=1
bash "$root/tools/ci/check-standard-client.sh" || rc=1              # agent + verifier images: the pinned client base and pins
if [ "${RO_MODEL_LOCK_IN_UNIT:-0}" != 1 ]; then
  bash "$root/tools/ci/check-model-lock.sh" || rc=1             # every model seat a run script starts has THINK_MODEL_<seat>
fi
python3 "$root/tools/ci/check-robot-limits.py" || rc=1            # robot library: limits with sources, one limit / servo path (bodies/README.md)
python3 "$root/tools/ci/check-skilleval.py" || rc=1               # two modes: [modes.high] / [modes.low], toolkit sha256, hidden requests (framework/skilleval/README.md)
# v0.2 framework (docs/ARCHITECTURE.md §6): core purity, sport isolation, one part per PR (needs RO_PR_BASE), no host
# paths or secrets in the v0.2 parts, shared metering copies + the generator's check mode (tools/generate.py check:
# tasks/ is what it writes) + the players list
for c in check-core-purity check-sport-isolation check-pr-scope check-no-host-paths check-v02-shared check-hidden-seeds; do
  bash "$root/tools/ci/$c.sh" || rc=1
done
# fw-v1: the legacy framework (skill containers, on-board controllers) only in tasks marked legacy = true or listed in
# tasks/STALE (tools/legacy/; tools/generate.py check reports the stale ones)
bash "$root/tools/ci/check-legacy-isolation.sh" || rc=1
# gen-2 (framework/task): every package matches its lock file and release, no seat or practice sidecar holds a file of
# the secret set, every sport image is pinned by digest
if [ $repo_only = 1 ]; then :; elif [ $# -eq 0 ]; then bash "$root/tools/ci/check-task-lock.sh" || rc=1; else bash "$root/tools/ci/check-task-lock.sh" "$@" || rc=1; fi
# core 0.4.0: core/taskspec.py is the one reader of the process environment (no other core module touches os.environ;
# every name read is declared in taskspec.ENV)
python3 "$root/tools/ci/check-core-env.py" "$root" || rc=1
# every RO_ / RCB_ / EO_ environment variable the code reads or sets has a row in docs/ENV.md, and no row is stale
python3 "$root/tools/ci/check-env-doc.py" || rc=1
# Protocol v1.0 task conventions (README, task.toml, tests/test.sh as tools/task_conventions.py writes them; also a
# step of .github/workflows/static-checks.yml, kept here so a local run catches it)
if [ $repo_only = 1 ]; then :; elif [ $# -eq 0 ]; then python3 "$root/tools/task_conventions.py" --check "${tasks[@]}" || rc=1; else python3 "$root/tools/task_conventions.py" --check "$@" || rc=1; fi
# Protocol v1.0: `legacy:` rules (image move, the task protocol v1.0) warn; all other rules fail. RCB_PROTOCOL_STRICT=1 fails on legacy too.
if [ $repo_only = 1 ]; then :; elif [ $# -eq 0 ]; then python3 "$root/tools/ci/check-protocol-v1.py" || rc=1; else python3 "$root/tools/ci/check-protocol-v1.py" "$@" || rc=1; fi
# public-release hygiene (tools/ci/check-public-clean.py): CJK, site/person names (tools/ci/public_denylist.txt), public
# IPs, secret-shaped tokens, credential files; verbatim attributions in tools/ci/public_allowlist.txt. A failing check
# (any finding fails); RO_PUBLIC_CLEAN_STRICT=0 makes it report-only for a local look. Bodies over 2 MiB (recorded
# episodes) are skipped here.
# unfilled placeholders in the docs (<CONTACT>, TODO- URLs, "to be added"): each must be in
# tools/ci/placeholders_allowed.txt, where the owner's open items are listed until they are filled
python3 "$root/tools/ci/check-placeholders.py" || rc=1
python3 "$root/tools/ci/check-credentials-doc.py" || rc=1    # credential names: players/README.md table and .env.example = the compose contract
python3 "$root/tools/ci/check-doc-tags.py" || rc=1             # docs send readers to the published tag only (v1.0.1)
# release identity (tools/release): every Task release and every Entry digest equals the as-run value of v1.0.1
# (releases/as_run_v1.0.1.json), or is a successor declared with an equivalence certificate
# (releases/successors_v1.0.1.json); reads only committed files, so it runs in every scope
python3 "$root/tools/release/identity_gate.py" || rc=1
python3 "$root/tools/release/entry_gate.py" || rc=1
# The repository's denylist holds generic rules only; a site's own names (hosts, clusters, people) come from a list
# outside the repository named by RO_PUBLIC_DENYLIST (CI: set in the runners' environment).
[ -n "${RO_PUBLIC_DENYLIST:-}" ] || echo "public-clean: generic rules only (RO_PUBLIC_DENYLIST names no site list)"
if [ "${RO_PUBLIC_CLEAN_STRICT:-1}" = 1 ]; then
  python3 "$root/tools/ci/check-public-clean.py" --max-mb 2 || rc=1
else
  python3 "$root/tools/ci/check-public-clean.py" --max-mb 2 --summary --report-only || true
fi
[ $rc -eq 0 ] && echo "all checks passed"; exit $rc
