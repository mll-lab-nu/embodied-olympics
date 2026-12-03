# Quickstart

Every command for running Embodied Olympics: setup, one match, a series, competitions, judging again, and how to add
a sport. The overview and the first local match (`hello`, no Docker): [README.md](../README.md), "Quick start".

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

Clone the repository with a umask that lets other users read it (`umask 022`; on a restrictive cluster default run `chmod -R a+rX .` in the clone): the containers run as a non-root user that must read the Task files, and the pre-start check refuses a match otherwise.

## 1. Generate tasks (contributors)

Running a match needs no step here: the Runner writes a Task's package before its match. Git holds only each Task's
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

## 2. Run one match

`eo run` makes an ad-hoc Fixture on a public dev seed and hands it to the Runner; the result lands in
`runs/<fixture>/run-<n>/` (`run.json`, `evidence.json`, `verdict.json`). A void Run is rerun with the same seed.

```bash
./eo run --task badminton-g1-match-engineer --entry oracle                    # ComposeBackend (default)
./eo run --task badminton-g1-duel-engineer --entry A=oracle --entry B=oracle --seed 2 --first B
./eo run --task badminton-g1-match-engineer --entry opus \
         --credential A:CLAUDE_CODE_OAUTH_TOKEN=<file>[:<variable in the file>]   # a model on Compose
./eo run --task badminton-g1-match-engineer --entry opus --backend harbor --env-file <file>   # HarborBackend
./eo run --task drone-duel-engineer --entry oracle --backend apptainer --scheduler slurm --site SITE.toml  # below
./eo show runs/<fixture>/run-1                # the record, the verdict, the evidence check
```

- TASK is a `taskspec.json` `task_key` (`badminton-g1-match-engineer`) or the task directory name
  (`badminton_g1-match-engineer-standard`). Engineer tasks are the ranked track; the `-athlete` tasks run the same way
  but no board ranks them.
- Entries are `players/players.toml` ids (`oracle`, `opus`, ...). `oracle` is the sport's built-in reference player
  (no model). The built-in `nop` never opens a session, so a Run with it is judged void (`platform/no_session`).
- Every Run reserves whole cores in the pool ledger (`python3 tools/pool_alloc.py show`) and releases them; float mode
  `portable` by default (`--float-mode`).
- The older scripts still work and wrap the Runner (HarborBackend): `tools/olympiad/run_solo.sh`, `run_duel.sh`,
  `run_race.sh`, `run_team.sh`.
- **A Continual series** (seven matches, workspace kept, seats alternating; resume, stop, exit codes):
  `tools/continual/series.py`, [tools/continual/README.md](../tools/continual/README.md). One persistent match at a
  time by hand: `./eo run --persistent --series-of N` starts a line, `--carry-from RUN_ID` plays its next match.

### On apptainer, under Slurm or on one machine (no docker on the nodes)

`--backend apptainer` runs the same Task package in apptainer (or singularity) containers, one job per match: the
world and each seat in job steps of their own, every container without a network. The site (scheduler, account,
work directory) is a file of yours outside the repository: copy `framework/backends/apptainer_site.example.toml`.

```bash
./eo run --backend apptainer --scheduler slurm --site SITE.toml --task drone-duel-engineer --entry oracle
./eo run --backend apptainer --scheduler local --site SITE.toml --task drone-duel-engineer --entry oracle
```

- **Needs.** This machine: docker (each image is converted once into a SIF in the site's store). The submit side
  (this machine or `[site] ssh`): Slurm's `sbatch` / `squeue` / `scancel` and a work directory the nodes share. The
  nodes: apptainer >= 1.1 or singularity >= 3.8 able to run `exec --net --network none` as a normal user, Python >= 3.6.
- **On a cluster, set `build = "job"` and `verify = "job"`.** Images are then converted and checked in short jobs on
  the nodes; the login node only submits jobs, copies files and answers one `squeue -u $USER` per `[slurm] poll_s`
  (default 300 s). With the defaults (`remote`, `submit`) the submit side itself runs `apptainer build` and a
  `sha256sum` of every SIF, which many clusters forbid on login nodes.
- Persistent lines (a Continual series) run on this backend as on the docker backends.
- Model seats, GPU seats, many parallel runs: [APPTAINER.md](APPTAINER.md).

## 3. Run a competition

Definitions in `competitions/<id>.yaml` (none ships with the repository; `./eo comp dryrun` writes six examples, and
`./eo comp define` makes one), state in `competitions/<id>/` ([competitions/README.md](../competitions/README.md)).

```bash
./eo comp dryrun OUT --check                  # start here: six demo competitions, no model, no simulator
./eo comp check  competitions/<id>.yaml       # schema, rules, strategy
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

## 5. Add a sport (World plugin + the core's Host)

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
  (stages 1-6), then step 1 (generate, facts probe, dataset) and a smoke (step 2). One sport per PR: `sports/SPORT/`, its
  Task files, its facts file, `tasks/dataset.toml`.

## 6. Where the design lives

- [ARCHITECTURE.md](ARCHITECTURE.md): the parts, a task's life, tracks, formats and competitions.
- [SEEDS.md](SEEDS.md): public and hidden seeds, the reveal once a board version closes, reproducing official results.
- `core/sport.py` (the World plugin contract, docstring), [core/README.md](../core/README.md),
  [CONTRIBUTING.md](../CONTRIBUTING.md) ("Add a sport"), [competitions/README.md](../competitions/README.md),
  `framework/competition/fwspec/` (the `eo-*` schemas: taskspec, world-plugin, world-report, fixture, run, evidence,
  verdict, ...).
