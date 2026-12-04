#!/usr/bin/env bash
# A self-hosted GitHub Actions runner for this repository's fw CI (.github/workflows/fw-ci.yml, fw-nightly.yml), one per
# host. The runner process is light; the jobs cap their own steps (limit.sh, docker --cpus/--memory/--pids-limit) and
# wait for a quiet host (wait_load.sh). Labels: self-hosted, linux, x64, eo-ci, and the runner's own name. fw-ci.yml
# runs on any eo-ci runner. A runner's .env may set EO_GOLDEN_JOBS (golden.sh).
# A new host needs the pinned sim images of tools/images/digests.json (docker save IMAGE_ID | ssh HOST docker load);
# tools/ci/runner/pin_images.sh pulls the missing ones it can and tags and anchors every pin against the shared
# daemon's prunes (run it on each runner host after a cleanup; --check reports only). README.md has the whole setup.
#
#   tools/ci/runner/setup.sh install   download the pinned runner (sha256 checked), register it with a registration
#                                       token fetched through the gh CLI's own login (repository admin; valid 1 h),
#                                       start it
#   tools/ci/runner/setup.sh start | stop | status
#   tools/ci/runner/setup.sh remove    stop it and unregister it (a removal token through gh)
#
# Settings (environment, or a site file of KEY=VALUE lines named by EO_RUNNER_ENV, kept outside the repository):
#   EO_RUNNER_REPO    OWNER/REPO the runner serves (default: this checkout's GitHub origin)
#   EO_RUNNER_NAME    the runner's name and own label (default: eo-<short host name>)
#   EO_RUNNER_DIR     where the runner lives (default: ~/actions-runner/<name>)
#   EO_RUNNER_LABELS  its labels (default: eo-ci,<name>)
#
# The runner runs as this user: jobs can read what this user can read. Only workflows of this repository reach it
# (fork pull requests do not run workflows on self-hosted runners of a private repository by default; fw-ci.yml also
# skips them). Stop it by PID (stop), never by process name. It is not a system service: after a reboot run
# `setup.sh start` (README.md, "After a reboot"); `check_online.sh` says whether any runner is online.
#   EO_RUNNER_START_WAIT_S  seconds `start` waits to see the runner alive (default 8)
set -euo pipefail
# a boot context (an @reboot crontab line, a bare `sh -c`) may lack the login variables: under `set -u` a missing USER
# stopped every runner of a host after a reboot, unnoticed for days
USER="${USER:-$(id -un)}"
HOME="${HOME:-$(getent passwd "$(id -u)" | cut -d: -f6)}"
LOGNAME="${LOGNAME:-$USER}"
export USER HOME LOGNAME
here="$(cd "$(dirname "$0")" && pwd)"
if [ -n "${EO_RUNNER_ENV:-}" ]; then set -a; . "$EO_RUNNER_ENV"; set +a; fi
origin_repo() {
  git -C "$here/../../.." remote get-url origin 2>/dev/null | sed -E 's#^(git@github\.com:|https://github\.com/)##; s#\.git$##' || true
}
REPO="${EO_RUNNER_REPO:-$(origin_repo)}"
[ -n "$REPO" ] || { echo "set EO_RUNNER_REPO=OWNER/REPO (no GitHub origin in this checkout)" >&2; exit 2; }
NAME="${EO_RUNNER_NAME:-eo-$(hostname -s)}"
DIR="${EO_RUNNER_DIR:-$HOME/actions-runner/$NAME}"
LABELS="${EO_RUNNER_LABELS:-eo-ci,$NAME}"
VERSION=2.338.0
SHA256=af4b794c1bc41d73d40535e3fe092a39f9679cd8d965954c2aca25a05ca41d32
TARBALL="actions-runner-linux-x64-$VERSION.tar.gz"

pid() { [ -f "$DIR/runner.pid" ] && kill -0 "$(cat "$DIR/runner.pid")" 2>/dev/null && cat "$DIR/runner.pid"; }

start() {
  if p=$(pid); then echo "runner already running (pid $p)"; return; fi
  cd "$DIR"
  # a clean environment: the jobs get HOME and PATH, nothing of the shell that started the runner
  local rt="/run/user/$(id -u)"
  setsid env -i HOME="$HOME" USER="$USER" LANG=C.UTF-8 PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin" \
      XDG_RUNTIME_DIR="$rt" DBUS_SESSION_BUS_ADDRESS="unix:path=$rt/bus" \
      RUNNER_ALLOW_RUNASROOT=0 nohup ./run.sh >> runner.log 2>&1 < /dev/null &
  echo $! > runner.pid
  # alive after a few seconds, or the start failed (it once logged "runner started" for a process already gone)
  local i p; p="$(cat runner.pid)"
  for i in $(seq "${EO_RUNNER_START_WAIT_S:-8}"); do
    sleep 1
    kill -0 "$p" 2>/dev/null || break
  done
  if ! kill -0 "$p" 2>/dev/null; then
    rm -f runner.pid
    echo "runner did not stay up (pid $p ended); the last lines of $DIR/runner.log:" >&2
    tail -n 20 runner.log >&2 || true
    exit 1
  fi
  echo "runner started (pid $p, alive after ${EO_RUNNER_START_WAIT_S:-8} s); log $DIR/runner.log"
}

stop() {
  if p=$(pid); then
    kill -TERM -- "-$p" 2>/dev/null || kill -TERM "$p"       # the session setsid made: run.sh and its listener
    rm -f "$DIR/runner.pid"; echo "runner stopped (pid $p)"
  else
    echo "runner not running"
  fi
}

case "${1:-status}" in
  install)
    mkdir -p "$DIR"; cd "$DIR"
    if [ ! -x ./config.sh ]; then
      curl -fsSL -o "$TARBALL" "https://github.com/actions/runner/releases/download/v$VERSION/$TARBALL"
      echo "$SHA256  $TARBALL" | sha256sum -c -
      tar xzf "$TARBALL" && rm -f "$TARBALL"
    fi
    if [ ! -f .runner ]; then
      token=$(gh api -X POST "repos/$REPO/actions/runners/registration-token" --jq .token)
      ./config.sh --unattended --url "https://github.com/$REPO" --token "$token" --name "$NAME" \
          --labels "$LABELS" --work _work --replace
    fi
    start ;;
  start) start ;;
  stop) stop ;;
  status)
    if p=$(pid); then echo "running (pid $p)"; else echo "not running"; fi
    gh api "repos/$REPO/actions/runners" --jq '.runners[] | "\(.name) \(.status) busy=\(.busy) \([.labels[].name] | join(","))"' ;;
  remove)
    stop
    cd "$DIR"
    token=$(gh api -X POST "repos/$REPO/actions/runners/remove-token" --jq .token)
    ./config.sh remove --token "$token" ;;
  *) echo "usage: $0 install | start | stop | status | remove" >&2; exit 2 ;;
esac
