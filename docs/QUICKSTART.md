# Quickstart

Every command for running Embodied Olympics: setup, one match, a series, looking at a match, competitions, judging
again, the tests, and how to add a sport. The overview and the first local match (`hello`, no Docker):
[README.md](../README.md), "Quick start". The two formats: **Episodic** (every match from a fresh workspace; Task ids
without `persistent`) and **Continual** (the workspace kept from match to match; Task ids with `-persistent-`, run as
a series). The Tasks are committed under `tasks/`: running a match needs no generation step.

## 0. Setup

- Python >= 3.11 for the generator and the checks (`tomllib`); `./eo` finds python3.12 / 3.11 itself (`EO_PYTHON`
  overrides). Docker and docker compose v2. A full match of a release sport needs a large Linux host (a duel about 48
  vCPUs).
- The simulator images. They are public from the release day on; no `docker login` is needed. Pull the ones of the
  sports you run (recipes in `tools/images/`, `tools/build_images.sh`):

  ```bash
  docker pull ghcr.io/mll-lab-nu/eai-olympiad:0.1.0                # curling, drone, full-size racing, stunt car
  docker pull ghcr.io/mll-lab-nu/eai-olympiad-native:0.1.0         # the G1 sports, sprint, hurdles, javelin, baseball, basketball, beach volleyball, wheeled soccer
  docker pull ghcr.io/mll-lab-nu/eai-olympiad-soccer:0.1.0         # humanoid soccer, American football
  docker pull ghcr.io/mll-lab-nu/eai-olympiad-billiards-g1:0.1.0   # billiards
  docker pull ghcr.io/mll-lab-nu/eai-olympiad-ssl-sumatra:0.1.0    # wheeled soccer's practice player (TIGERs Sumatra)
  docker pull ghcr.io/mll-lab-nu/eai-olympiad-ssl-sumatra-native:0.1.0   # wheeled soccer against the champion software (level 4)
  ```

  GPU-tier seats also use `ghcr.io/mll-lab-nu/eai-train-base:0.2.0` and `eai-train-kit:0.2.0`
  ([gpu_training_kit.md](gpu_training_kit.md)). Each Task pins its image by ID (`tools/images/digests.json`); the
  Runner refuses a host whose image differs (`python3 -m framework.task.images check | verify LOCK`). The Sumatra
  images carry TIGERs Mannheim's licence (educational, research and non-commercial use only; `/opt/ssl/NOTICE`,
  `/opt/ssl/sumatra/LICENSE`, `/opt/ssl/THIRD_PARTY.md` in the image; recipe `tools/images/olympiad-ssl-sumatra/`).
- Model players (Claude Code, Codex, minish) need the pinned Harbor fork with multi-seat support, on either backend.
  The repository pins it in `tools/olympiad/v02_run.sh` (`RO_HARBOR_REPO`, `RO_HARBOR_PIN`, branch `rcb-multiseat`);
  install that commit and point `HARBOR` at it:

  ```bash
  uv tool install git+https://github.com/CHIGUI0/harbor@3fc74678123a2eb1845938b099e9d7856f2c6f6d   # or: export HARBOR=<that harbor>
  ```
  <!-- TODO(coordinator): the Harbor fork's final public location (v02_run.sh says "org pending"); keep this line and RO_HARBOR_REPO in step. -->

  Model credentials are only ever passed as files (`--env-file` / `--credential`), never read or printed by the
  tools. `.env.example` lists the variables.

## 1. Run one match

`eo run` makes an ad-hoc Fixture on a public dev seed and hands it to the Runner (Docker, `--backend compose`, the
default). It prints little while the match runs; the result lands in `runs/<fixture>/run-<n>/` (`run.json`,
`evidence.json`, `verdict.json`), and `./eo show` prints it. Ctrl-C (or SIGTERM) stops a match: the Run is sealed and
judged void, and its containers and reserved cores are released (within about a minute). A void Run is rerun with the
same seed.

**First real match: full-size racing's time trial**, the built-in reference driver alone on the track (no model):

```bash
./eo run --task racing-full-time-trial-engineer --entry oracle
./eo show runs/<fixture>/run-1                # the record, the verdict, the evidence check
```

It takes about 10 minutes (9 min 38 s measured, valid, score 0.94) and reserves 30 vCPUs of whole cores while it runs.
`<fixture>` is the directory `eo run` names at the end (the newest under `runs/`); `./eo show runs/<fixture>` takes
its last Run.

**Next: an Engineer duel with built-in players**, wheeled soccer with the reference program in both seats:

```bash
./eo run --task soccer-ssl-duel-engineer --entry A=oracle --entry B=oracle --seed 2
```

It needs a host with about 46 vCPUs (two seats of 16, the world 12, the system 2); the match is played in real time
(two halves and a break, about half an hour), and the Task allows at most 2.9 h.

Other forms:

```bash
./eo run --task badminton-g1-duel-engineer --entry A=oracle --entry B=oracle --seed 2 --first B
./eo run --task soccer-ssl-duel-engineer --entry A=opus --entry B=oracle \
         --credential A:CLAUDE_CODE_OAUTH_TOKEN=<file>[:<variable in the file>]   # a model in seat A (Harbor fork, section 0)
./eo run --task drone-duel-engineer --entry oracle --backend apptainer --scheduler slurm --site SITE.toml  # below
```

- TASK is a `taskspec.json` `task_key` (`racing-full-time-trial-engineer`) or the task directory name
  (`racing_full-time_trial-engineer-standard`). Engineer tasks are the ranked track; the `-athlete` tasks run the same
  way but no board ranks them (several run slower than real time and take hours).
- Entries are `players/players.toml` ids. `oracle` is the sport's built-in reference player (no model). The built-in
  `nop` never opens a session, so a Run with it is judged void (`platform/no_session`).
- Every Run reserves whole cores in the pool ledger (`python3 tools/pool_alloc.py show`) and releases them; float mode
  `portable` by default (`--float-mode`).
- **A Continual series** (seven matches, workspace kept, seats alternating; machine, time and cost; a no-model trial
  series; resume, stop, exit codes): `tools/continual/series.py`,
  [tools/continual/README.md](../tools/continual/README.md). One persistent match at a time by hand:
  `./eo run --persistent --series-of N` starts a line, `--carry-from RUN_ID` plays its next match.

### On apptainer, under Slurm or on one machine (no docker on the nodes)

`--backend apptainer` runs the same Task package in apptainer (or singularity) containers, one job per match: the
world, each seat's pool (its container and practice service) and each other sidecar in a job step of its own (a Slurm
`srun --exact` step with its own cgroup, or locally a systemd user scope pinned with taskset), every container with
loopback only (`--net --network none`) and unix-socket relays between them. Everything about the site lives in a
file of yours, outside the repository: copy `framework/backends/apptainer_site.example.toml` and fill it in.

```bash
./eo run --backend apptainer --scheduler slurm --site SITE.toml --task drone-duel-engineer --entry oracle
./eo run --backend apptainer --scheduler local --site SITE.toml --task drone-duel-engineer --entry oracle
./eo run --backend apptainer --scheduler slurm --site SITE.toml --task drone-duel-engineer \
         --entry A=opus --entry B=astra-sub \
         --credential A:CLAUDE_CODE_OAUTH_TOKEN=<file>[:<variable>] \
         --credential B:CODEX_ACCESS_TOKEN=<file> --credential B:CODEX_ACCOUNT_ID=<file>
```

- Needs on the submit side (this machine or `[site] ssh`): `sbatch` / `squeue` / `scancel` (Slurm), a work directory
  the nodes share, apptainer >= 1.1 or singularity >= 3.8 able to run `exec --net --network none` as a normal user,
  Python >= 3.6 on the nodes. On this machine: docker (the images are `docker save`d and converted to SIFs once, named
  by the docker image ID, with their provenance next to them).
- **Where the heavy commands run.** Every scheduler command runs on the submit side (`[site] ssh`, often a cluster's
  login node): `sbatch`, one `squeue -u $USER` per `[slurm] poll_s` (default 300 s) for every match driver on this
  machine, `scancel`. With the defaults (`build = "remote"`, `verify = "submit"`) the submit side also converts every
  image missing from the site's SIF store (`apptainer build`) and computes a `sha256sum` of every SIF a run uses
  (several GB for big seat images). Many clusters forbid builds and checksums on login nodes; there set
  `build = "job"` (the docker archive is copied to the store, then converted, hashed and given its provenance by a
  short scheduler job on a node) and `verify = "job"` (the match's job checks each SIF against its provenance on its
  node before any container starts; a mismatch fails the job, a void Run). `build = "local"` builds the SIF on this
  machine (its apptainer) and copies it.
- A model seat's harness is installed into its seat image beforehand on this machine (the adapter's own setup(),
  docker with egress); in the match the seat has no network at all and its metering proxy in the world reaches only
  its model API through an allow-listed CONNECT proxy (`[egress.allow]` per route: Anthropic api.anthropic.com:443,
  ChatGPT chatgpt.com:443, OpenRouter openrouter.ai:443). A credential FILE may be `remote:PATH`, a file on the
  site's submit side that is read only there.
- GPU-tier tasks: a seat whose compose service reserves a GPU gets one GPU in its own job step (`[gpu] gres`, e.g.
  `gpu:{n}`); the seat and its practice see that GPU only, the world and the other sidecars get none (`--gres=none`).
  `[gpu] isolation`: `nvccli` (default with the local scheduler; apptainer `--nvccli` with `NVIDIA_VISIBLE_DEVICES` =
  the seat's GPU or MIG instance, so nvidia-container-cli, which must be installed on the node, puts only that
  device into the container) or `nv` (default under Slurm; `--nv` shows every GPU and MIG instance of the node, so
  only for a scheduler whose device cgroup hides the others). Before anything of the entrant runs, a probe inside
  the seat checks nvidia-smi, the driver (`[gpu] min_driver`, 525 for CUDA 12), the GPU stack's cache directories, a
  small PyTorch CUDA operation when the image has PyTorch, and every GPU / MIG instance it can create a CUDA context
  on: more than it was given fails the Run (`platform/gpu.json` keeps the evidence).
  Big seat images (several GB of training stack) are converted once; `build = "local"` builds the SIF here.
- Persistent lines run on this backend as on the docker backends: each seat's carry-in snapshot is loaded on the node
  before the match and its carry-out is packed after it (`framework/backends/apptainer_node/carry_node.py`); a
  carry-out that could not be collected stays on the site, and the line goes on only after `eo collect RUN` has taken
  it.
- Many runs on one ssh site at once: sshd caps the sessions on one connection (MaxSessions), so a few dozen runs
  sharing the site's connection get "Session open refused by peer". With `ssh_multiplex = true`, opt in per run with
  `EO_SSH_CONTROL_TAG=<tag>` (letters, digits, `_`, `-`): that run opens its own multiplexed connection
  (`~/.ssh/eo-cm-<tag>-%C`); without it every run shares one, as before. Only for a key-authenticated site, where a
  new connection opens unattended. A site whose connection you open yourself (password + 2FA, a ControlMaster in your
  ssh config) keeps `ssh_multiplex = false` and its one shared connection; the tag is then ignored, with a warning.

## 2. Look at a match

- `./eo show runs/<fixture>/run-1`: validity, scores, faults and the evidence check of one Run.
- A spectator video: `./eo run ... --video` draws it during the match; for a Run without one,
  `python3 -m framework.run.video runs/<fixture>/run-1 --command docker --out DIR` renders it afterwards from the
  recorded states (`--command apptainer` on a cluster).
- `./eo analyze runs/<fixture>/run-1`: the post-match analysis (statistics of the sport, per side).
- An in-process match (`tools/play_local.py ... --out DIR`) keeps `DIR/episode.jsonl` and `local_result.json`;
  `python3 tools/play_local.py SPORT --replay DIR` replays it and compares.

## 3. Run a competition

Definitions in `competitions/<id>.yaml`, state in `competitions/<id>/` ([competitions/README.md](../competitions/README.md)).
One example ships: `competitions/example-time-trial.yaml`, the reference driver's racing time trial on two public seeds
(unofficial), written by `./eo comp define --board arena --task racing-full-time-trial-engineer --entrant oracle
--id example-time-trial --seeds dev:1,2 --unofficial`; `./eo comp dryrun` writes six more, with stand-in players.

```bash
./eo comp dryrun OUT --check                  # start here: six demo competitions, no model, no simulator
./eo comp check  competitions/example-time-trial.yaml   # schema, rules, strategy
./eo comp plan   competitions/<id>.yaml       # codes drawn, fixtures planned and sealed
./eo comp run    <id> [--backend compose|harbor|apptainer] [--max N]   # the Runner plays them; SIGTERM stops cleanly
./eo comp status <id>;  ./eo comp aggregate <id>;  ./eo comp close <id>
```

The football round robin (`aggregate.rule: league_table@1`, framework/competition/league.py) ranks by points (win 3,
draw 1 after regular time, loss 0), then goal difference, goals scored, head-to-head, fewest fouls, fewest card points,
the gait score (only the Engineer track's legged events: framework/task/season.py) and lots. Fouls, cards and gait
records come from the match records, collected before `aggregate`:

```bash
./eo comp league-stats <id> --runs RUNS [--gait-replay --repo CODE]   # writes competitions/<id>/league_stats.json
python3 framework/competition/gait_replay.py docker soccer_hsl RUNS/<fixture>/run-1/world [--repo CODE]   # one gait.json
```

The gait score (framework/competition/gait.py, `gaitnat12-match@1`) replays each match in the sport's image under the
match's own float settings (the Run's fingerprint.json) and checks the replay's state_sha against the match's.

## 4. Judge again

The verdict is a pure function of the sealed evidence and the Judge.

```bash
./eo judge runs/<fixture>/run-1               # exit 1 if it differs from the sealed verdict.json
./eo judge RUN_DIR --print                    # print the whole verdict
./eo judge RUN_DIR --out FILE                 # also write the verdict to FILE
./eo judge RUN_DIR --against FILE             # compare with that verdict instead
./eo judge --batch DIR... [--json F]          # many Runs (and legacy Harbor trials): old vs new verdicts
```

## 5. Run the tests

```bash
bash tools/ci/run_all.sh                      # every static check (writes every Task package first, ~0.9 GB)
bash tools/ci/runner/unit.sh                  # the unit tests without a simulator (180 files, 6 at a time, about 10 min)
python3 tools/continual/tests/test_series.py  # one test file: every test file runs as a script (no pytest needed)
tools/check hello                             # every stage of one sport's checks (docker; minutes)
```

`unit.sh` builds its own Python 3.12 venv from `tools/ci/runner/requirements.txt` (with uv). CI runs these on
self-hosted runners; a pull request from a fork gets `.github/workflows/static-checks.yml` only.

## 6. Generate tasks (contributors)

For people who change a sport: running a match needs none of this (the Runner writes a Task's package before its
match). `generate.py check` is what CI runs to prove that `tasks/` is exactly what the generator writes; it writes
every package (about 880 MB, 75 s). Git holds only each Task's
`taskspec.json`, `instruction.md`, `manifest.json`, `manifest.lock.json`, `release.json`; the Harbor package next to
them is a build product (about 0.9 GB for all tasks; `git clean -fdX tasks/` removes the packages).

```bash
python3 tools/generate.py                     # every sport: Task files + packages
python3 tools/generate.py SPORT               # one sport
python3 tools/generate.py check               # what CI runs: tasks/ is what the generator writes (writes every package)
python3 tools/generate.py ensure TASK_DIR     # build + verify one package (the Runner does it before a match)
python3 tools/generate.py --out DIR --task TASK_DIR --variant practice.access=preparation SPORT   # an arm
python3 -m framework.task.facts probe SPORT   # after changing sports/SPORT/ (docker, ~10 s per task)
(cd tasks && harbor add --scan .)             # refresh tasks/dataset.toml
bash tools/ci/run_all.sh                      # every static check (locks, protocol, purity, isolation)
```

## 7. Add a sport (World plugin + the core's Host)

- Copy `sports/hello` (the smallest complete sport). Write `sports/SPORT/sport.toml` (formats, `[[tasks]]`, `[timing]`
  `layer_delay_steps` (an act takes effect at e = r + L; no reaction delay since core 0.5.0), `[observation]` whitelist + `latency_steps`, `[spec]`, `[players]`,
  `[golden]`, `[official]`) and `plugin.py` exporting `SPORT`.
- The World plugin is contract 2 in `core/sport.py` (`eo-world/1`): `Sport.build(cfg) -> Match`; `Match.step`,
  `state_digest`, `schema`, `apply`, `phase`, `scores`, `tiebreaks`, `observe`, `cameras`; optional `result()`,
  `failsafe()`, referee events (`unit_over`, `match_over`, `side_retired`); action layers `skill` / `joint`. No planning
  on the world thread: a planning layer plans for `r + lead_steps` in the seat's plan worker; a scripted opponent that
  plans hands its commands over through `Match.platform_commands(k, wait)`. A bad action raises `Refused`.
- The Host is `core/` (`core/realtime.py`, `core/turn.py`, `core/service.py`; `core/taskspec.py` reads the TaskSpec).
  A sport imports only the core's public modules, never another sport, `framework/` or `tools/` (`tools/ci/`: sport isolation,
  core purity). Shared physics lives in `sports/_kit/` (imported as `kit`), the two tracks' skill library in
  `framework/skilleval/` (imported as `skilleval`); the generator copies both into the sport's simulator.
- Tests and checks: `sports/SPORT/tests/` (one exploit test per `[[exploits]]`), goldens
  (`python3 tools/golden.py record SPORT CASE --format duel --seed 1 --first A [--opponent-level N]`), `tools/check SPORT`
  (stages 1-6), then section 6 (generate, facts probe, dataset) and a smoke (section 1). One sport per PR: `sports/SPORT/`, its
  Task files, its facts file, `tasks/dataset.toml`.

## 8. Where the design lives

- [ARCHITECTURE.md](ARCHITECTURE.md): the parts, a task's life, tracks, formats and competitions.
- [SEEDS.md](SEEDS.md): public and hidden seeds, the reveal once a board version closes, reproducing official results.
- `core/sport.py` (the World plugin contract, docstring), [core/README.md](../core/README.md),
  [CONTRIBUTING.md](../CONTRIBUTING.md) ("Add a sport"), [competitions/README.md](../competitions/README.md),
  `framework/competition/fwspec/` (the `eo-*` schemas: taskspec, world-plugin, world-report, fixture, run, evidence,
  verdict, ...).
