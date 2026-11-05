# Self-hosted CI runners

The fw CI workflows (`.github/workflows/fw-ci.yml`, `fw-nightly.yml`) run on self-hosted GitHub Actions runners: the
golden replays, the core tests and the conformance cases need docker, the pinned sim images and a lot of CPU.
`static-checks.yml` runs on GitHub-hosted runners and needs none of this.

The scripts here are generic. Everything that names one installation (the repository the runner serves, host names,
runner directories, crontab lines) stays outside the repository, in a small site file of `KEY=VALUE` lines.

## Set up a runner host

Requirements: Linux x64, docker + docker compose v2, `uv` (the CI venv, `venv.sh`, is Python 3.12 built with uv), the
`gh` CLI logged in with admin rights on the repository (only for `install` and `remove`).

1. Write a site file outside the checkout, for example `~/.config/embodied-olympics/runner.env`:

   ```sh
   EO_RUNNER_REPO=OWNER/REPO          # default: this checkout's GitHub origin
   EO_RUNNER_NAME=eo-host-1           # default: eo-<short host name>
   EO_RUNNER_DIR=/srv/actions-runner/eo-host-1   # default: ~/actions-runner/<name>
   EO_RUNNER_LABELS=eo-ci,eo-host-1   # default: eo-ci,<name>; add the label fw-nightly.yml asks for on one host
   ```

2. Install and start it: `EO_RUNNER_ENV=~/.config/embodied-olympics/runner.env bash tools/ci/runner/setup.sh install`.
   Later: `... setup.sh start | stop | status | remove` with the same `EO_RUNNER_ENV`.
3. Load the pinned sim images (`tools/images/digests.json`): `bash tools/ci/runner/pin_images.sh` pulls what it can,
   tags each pin and anchors it against `docker image prune`; copy what it cannot pull from a host that has it
   (`ssh HOST docker save eo-ci-pin/NAME:ID12 | docker load`).
4. Optional, in the runner directory's `.env` (read by the runner, passed to every job): `EO_GOLDEN_JOBS` (parallel
   golden replays, default 4), `EO_DOCKER_NETWORK_POOL` (docker networks the tests may create).

The runner is not a system service: after a reboot run `setup.sh start` again (or add an `@reboot` crontab line).
Stop it with `setup.sh stop` (by its PID).

## Nightly run

`nightly.sh [REF]` points the branch `ci/fw-nightly` at REF (default `origin/fw-v2`, or `origin/$EO_NIGHTLY_BRANCH`);
that push starts `fw-nightly.yml`. Run it from a crontab line on one host:

```
0 3 * * * bash /path/to/checkout/tools/ci/runner/nightly.sh >> /path/to/nightly.log 2>&1
```

## The job scripts

| Script | Job |
|---|---|
| `static.sh` | `tools/generate.py check` and the repository checks (`tools/ci/run_all.sh`), scoped by `tools/ci/scope.py` |
| `unit.sh` | the unit tests that need no simulator (`tools/ci/testmap.py`) |
| `core_tests.sh`, `sport_tests.sh`, `world_smoke.sh` | the simulator tests in the sim images |
| `golden.sh`, `golden_cleanup.sh` | the golden replays (sharded) |
| `conformance.sh` | the framework conformance cases (`tools/conformance.py`) |
| `limit.sh`, `wait_load.sh` | cap a step's resources; wait for a quiet shared host |
| `venv.sh` | the CI venv (`requirements.txt`), cached under `$EO_CI_CACHE` (default `~/.cache/eo-ci`) |
