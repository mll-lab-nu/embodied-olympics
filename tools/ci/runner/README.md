# Self-hosted CI runners

The fw CI workflows (`.github/workflows/fw-ci.yml`, `fw-nightly.yml`) run on self-hosted GitHub Actions runners: the
golden replays, the core tests and the conformance cases need docker, the pinned sim images and a lot of CPU.
`static-checks.yml` runs on GitHub-hosted runners and needs none of this.

The scripts here are generic. Everything that names one installation (the repository the runner serves, host names,
runner directories, crontab lines) stays outside the repository, in a small site file of `KEY=VALUE` lines.

## What runs when

`fw-ci.yml` calls the jobs of `fw-ci-jobs.yml` on every pull request and push; `tools/ci/scope.py` picks the tier:

| Tier | When | Runs |
|---|---|---|
| docs | only prose (`*.md`, `docs/`, issue forms) | static (repository-wide checks) |
| code | framework, players, tools, competitions | static, the unit tests the change reaches (`testmap.py`); a generator change also every world smoke |
| sport | `sports/<sport>/` | the above, plus each touched sport's own tests, world smoke and golden replays (every case but `[long]` in `golden_tiers.toml`) |
| shared | core, bodies, renderers, the kit, the images, the toolchain, the CI itself | static, unit tests, the core tests the change reaches (`testmap.py`; core tests in parallel parts), the representative golden cases and world smoke of the sports the change reaches (`tiers.py rep_sports`: the core or the kit every sport, `bodies/<robot>/` the sports of that robot, the CI's own files the `[canary]` sports); no sport tests |
| full | `fw-full.yml`: label `full-ci` on a pull request, nightly on main when it moved, a `v*` tag, a manual run | every golden case, every sport's tests, all core and unit tests |

`tiers.py plan` splits the sport work into at most three `sports (i)` shards by the measured seconds in
`golden_tiers.toml` (refresh them when cases change; `tiers.py check` lists what has no time). Required checks of main:
`ci / required` (one summary of every job). Light jobs (scope, static, unit-tests) run on the `eo-ci-light` runners inside `limit.sh` caps; heavy
steps (core tests, sport tests, world smoke, golden replays) go through `heavy.sh`: a 1-minute load below 40 and one
heavy step per host at a time (a lock file), so several runner instances on one host never run two heavy steps at once.
A release: run `gh workflow run fw-full --ref <branch>` on the release commit and tag it after that run passed (the
tag's own full run then finds it and does nothing again).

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

   Each host runs two instances: one with the label `eo-ci` (heavy jobs) and one with `eo-ci-light` instead (scope,
   static, unit-tests, required); a second site file with its own name, directory and labels.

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
| `limit.sh`, `wait_load.sh`, `heavy.sh` | cap a step's resources; wait for a quiet shared host; one heavy step per host |
| `tiers.py`, `golden_tiers.toml` | the golden cases of each tier and the shard plan |
| `venv.sh` | the CI venv (`requirements.txt`), cached under `$EO_CI_CACHE` (default `~/.cache/eo-ci`) |
