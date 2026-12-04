# Quickstart

Every command for running Embodied Olympics: setup, one match, a series, looking at a match, competitions, judging
again, the tests, and how to add a sport. The overview: [README.md](../README.md); the first match in this process
(`hello`, no Docker): section 1. The two formats: **Episodic** (every match from a fresh workspace; Task ids
without `persistent`) and **Continual** (the workspace kept from match to match; Task ids with `-persistent-`, run as
a series). The Tasks are committed under `tasks/`: running a match needs no generation step.

## 0. Setup

- Install: Python 3.11 or newer on Linux (macOS works for the in-process match of section 1 without the `MUJOCO_GL`
  line).

  ```bash
  git clone https://github.com/mll-lab-nu/embodied-olympics.git && cd embodied-olympics
  python3 -m venv .venv && . .venv/bin/activate
  pip install -r requirements.txt
  ```

- Python >= 3.11 for the generator and the checks (`tomllib`); `./eo` takes `python3` (an active venv's) when it is
  3.11 or newer, else finds python3.12 / 3.11 itself (`EO_PYTHON` overrides). Docker and docker compose v2 (or
  apptainer, below). The v1.0.1 tag as released needs Docker's classic image store; later code also works with the
  containerd image store (the default of a fresh Docker Engine 29 install and of Docker Desktop): how to check and
  switch is in [KNOWN_ISSUES.md](KNOWN_ISSUES.md#dockers-containerd-image-store-in-v101-as-released). A full match
  of a release sport runs every seat and the world in their own containers and needs a large x86-64 Linux host whose
  CPU has AVX2 and FMA (golden replays reproduce bit for bit only on CPUs with AVX-512): a duel needs 46 of a 48-vCPU machine's vCPUs (it reserves 44, 22 whole cores: two seats of 16 and the world 12; the
  system keeps 2); the drone heats and final and full-size racing need one 96-vCPU machine, HSL Team (six seats) one
  192-vCPU machine (`python3 tools/generate.py machine SPORT` prints every Task's size).
- GPUs: the world never uses one. In 12 sports each seat gets a GPU for training, half an NVIDIA RTX PRO 6000
  Blackwell (one 48 GB MIG slice; driver 580 or newer; driver and CUDA: [gpu_training_kit.md](gpu_training_kit.md)):
  humanoid soccer and HSL Team, 3x3 basketball, beach volleyball, American football, baseball, badminton, tennis,
  table tennis, 100 m sprint, 110 m hurdles and javelin. Wheeled soccer, curling, billiards, drone racing, full-size
  racing and the stunt car run on CPUs only.
- The simulator images. They are public from the release day on; no `docker login` is needed. All of them are tags
  of one package, `ghcr.io/mll-lab-nu/embodied-olympics`, named by sport and release: `sprint-1.0.1`,
  `hurdles-1.0.1`, `javelin-1.0.1`, `stuntcar-1.0.1`, `badminton-1.0.1`, `tabletennis-1.0.1`, `curling-1.0.1`,
  `billiards-1.0.1`, `tennis-1.0.1`, `soccer-hsl-1.0.1`, `soccer-hsl-team-1.0.1`, `soccer-ssl-1.0.1`,
  `basketball-1.0.1`, `amfootball-1.0.1`, `baseball-1.0.1`, `beachvolleyball-1.0.1`, `drone-1.0.1`,
  `racing-1.0.1`, `hello-1.0.1`; besides them `soccer-ssl-sumatra-1.0.1` (wheeled soccer's practice player, TIGERs
  Sumatra), `soccer-ssl-champion-1.0.1` (wheeled soccer against the champion software, level 4) and
  `train-base-1.0.1` (the base of every GPU training kit seat image; `train-kit-1.0.1` builds it). Pull every image
  the sports you run need with one command (recipes in `tools/images/`, `tools/build_images.sh`):

  ```bash
  ./eo images pull soccer-ssl            # a sport (README names, or the sports/ id: soccer_ssl); several at once, or all
  ./eo images pull --task soccer_ssl-duel-engineer-standard   # exactly the images of one Task
  ./eo images list                       # every sport, its tags and the image each tag is
  ```

  `./eo images pull` pulls each image by its pinned digest, checks the image ID against the pin and also tags it
  under the name the Task manifests record: the images were built under their original names
  (`ghcr.io/mll-lab-nu/eai-olympiad*`, `eai-train-*`), and the Tasks, their compose files and the GPU seat images'
  `FROM` line keep those names. By hand: `docker pull ghcr.io/mll-lab-nu/embodied-olympics:TAG` for each tag
  `./eo images list` shows for the sport is enough; the Runner recognizes a pinned image by its content (image ID or
  manifest digest) and gives it the name a seat build needs (`--dry-run` prints the commands of `./eo images pull`).
  Each Task pins its image by ID (`tools/images/digests.json`); the
  Runner refuses a host whose image differs (`python3 -m framework.task.images check | verify LOCK`). The Sumatra
  images carry TIGERs Mannheim's licence (educational, research and non-commercial use only; `/opt/ssl/NOTICE`,
  `/opt/ssl/sumatra/LICENSE`, `/opt/ssl/THIRD_PARTY.md` in the image; recipe `tools/images/olympiad-ssl-sumatra/`).
- Model players need the pinned Harbor fork with multi-seat support. Harbor is the library the harness adapters are
  built on (each adapter in `players/harnesses/` is a Harbor agent class that installs and starts the vendor's coding
  agent in its seat); the backends that run the match are Docker (compose) and apptainer, and model seats need the
  fork on either. Built-in players (`oracle`, `nop`) need no Harbor. The repository pins it in
  `tools/olympiad/v02_run.sh` (`RO_HARBOR_REPO`, `RO_HARBOR_PIN`, branch `rcb-multiseat`); install that commit and
  point `HARBOR` at it:

  ```bash
  uv tool install git+https://github.com/CHIGUI0/harbor@3fc74678123a2eb1845938b099e9d7856f2c6f6d   # or: export HARBOR=<that harbor>
  ```
  <!-- TODO(coordinator): the Harbor fork's final public location (v02_run.sh says "org pending"); keep this line and RO_HARBOR_REPO in step. -->

- **Model credentials live outside the clone**, in files only you can read. The tools take them as files
  (`--env-file FILE`, `--credential SEAT:VAR=FILE[:VARIABLE]`), never read or print them, and refuse to start when such
  a file can be read by its group or by other users, or lies inside the repository (exit with one line; the escape
  `EO_ALLOW_OPEN_SECRETS=1` is for test fixtures only). One way (`.env.example` lists the variable names):

  ```bash
  (umask 077 && mkdir -p ~/.config/eo && cp .env.example ~/.config/eo/eo.env)   # then fill it in
  chmod 700 ~/.config/eo && chmod 600 ~/.config/eo/*.env
  ```

  Which account each vendor's seats use (a subscription or an API key) is set per user in
  `~/.config/eo/credentials.toml` (mode 600; names of variables only; template
  [players/credentials.example.toml](../players/credentials.example.toml)). Never keep a token file inside the
  repository.
- **File permissions.** The containers run as a non-root user that must read the Task's build context. The backend
  makes its own generated context (`tasks/<task>/environment/`) readable before it builds, so a clone made with a
  restrictive umask needs nothing more; should a file there belong to another user, the pre-start check names it and
  `chmod -R a+rX tasks/ build/tasks/` is the most that is ever needed. Never change the permissions of the whole
  clone, and never of a directory that holds credentials.

## 1. Run one match

### In this process (no Docker)

Play one match of the small example sport `hello` (two built-in players, no model) in this process, then replay it
in a fresh process and compare (a few seconds). The first line is for a machine without a display (a GPU driver or
Mesa EGL); where EGL is missing, use `export MUJOCO_GL=osmesa` (Debian / Ubuntu: `sudo apt-get install libosmesa6
libgl1`); on a desktop, leave it out.

```bash
export MUJOCO_GL=egl
python3 tools/play_local.py hello --format duel --seed 1 --out runs/hello-duel
python3 tools/play_local.py hello --replay runs/hello-duel
```

The first command prints the result (scores, winner, `digest`) and writes `runs/hello-duel/episode.jsonl` and
`local_result.json`. The second prints `replay matches: state_sha … = local_result.json digest` when the replay is
bit-identical (exit 0), or `replay differs` (exit 1). A real sport in the same way, wheeled soccer's Engineer
reference against scripted level 1 (about 3 minutes, no output until the end):
`python3 tools/play_local.py soccer_ssl --format match --level low --opponent-level 1 --out runs/ssl-match`.

### Through the Runner (Docker)

`eo run` makes an ad-hoc Fixture on a public dev seed and hands it to the Runner (Docker, `--backend compose`, the
default). It prints little while the match runs; the result lands in `runs/<fixture>/run-<n>/` (`run.json`,
`evidence.json`, `verdict.json`), and `./eo show` prints it. Ctrl-C (or SIGTERM) stops a match: the Run is sealed and
judged void, and its containers and reserved cores are released (within about a minute). A void Run is rerun with the
same seed.

**First real match: full-size racing's time trial**, the built-in reference driver alone on the track (no model):

```bash
./eo images pull --task racing-full-time-trial-engineer   # once: the Task's images (section 0)
./eo run --task racing-full-time-trial-engineer --entry oracle
./eo show runs/<fixture>/run-1                # the record, the verdict, the evidence check
```

It takes about 10 minutes (9 min 38 s measured, valid, score 0.94) and reserves 30 vCPUs of whole cores while it runs.
`<fixture>` is the directory `eo run` names at the end (the newest under `runs/`); `./eo show runs/<fixture>` takes
its last Run.

**Next: an Engineer duel with built-in players**, wheeled soccer with the reference program in both seats:

```bash
./eo images pull --task soccer-ssl-duel-engineer          # once: world, practice player, seat base
./eo run --task soccer-ssl-duel-engineer --entry A=oracle --entry B=oracle --seed 2
```

It needs 46 vCPUs of a 48-vCPU host: it reserves 44 (22 whole cores: two seats of 16, the world 12) and the system
keeps 2. The match is played in real time (two halves and a break, about half an hour), and the Task allows at most
2.9 h. A real-time match needs the host otherwise idle: on a host loaded by other work the world falls behind real time
and the Run is judged void (`world_stall`, `world_lag`, `late_step`).

Pull the Task's images before you start a Run: a Run refused because an image is absent is not retried. The first Run
of a Task builds its seat image, which needs network access (the base image `python:3.12.14-slim` from
Docker Hub and pinned PyPI packages); later Runs reuse it.

**After a driver was killed** (SIGKILL, the OOM killer): its containers can stay up and keep their cores, and the next
`eo run` is refused `whole_cores`; the refusal names the holders. A reservation whose holder process has ended is freed
by the next start once its containers are gone. Remove the containers of the killed Run with
`docker compose -p <project> down -v` (the project the refusal names, `eo-<fixture>-r<N>`), then start again;
`python3 tools/pool_alloc.py show` lists the reservations. A long run's driver belongs in `tmux` (or its output in a
file): a pipe such as `| tee log` dies with the ssh session.

Other forms:

```bash
./eo run --task badminton-g1-duel-engineer --entry A=oracle --entry B=oracle --seed 2 --first B
./eo run --task soccer-ssl-duel-engineer --entry A=opus --entry B=oracle \
         --credential A:CLAUDE_CODE_OAUTH_TOKEN=<file>[:<variable in the file>]   # a model in seat A (Harbor fork, section 0)
./eo run --task drone-duel-engineer --entry oracle --backend apptainer --scheduler slurm --site SITE.toml  # below
```

- TASK is a `taskspec.json` `task_key` (`racing-full-time-trial-engineer`) or the task directory name
  (`racing_full-time_trial-engineer-standard`). Which Tasks the boards rank and which are unranked variants:
  [ARCHITECTURE.md](ARCHITECTURE.md), "The 18 sports".
- Entries are `players/players.toml` ids. `oracle` is the sport's built-in reference player (no model). The built-in
  `nop` opens its session and then does nothing: its side loses by no-show (the Run is valid).
- Every Run reserves whole cores in the pool ledger (`python3 tools/pool_alloc.py show`) and releases them; float mode
  `portable` by default (`--float-mode`).
- **A Continual series** (seven matches, workspace kept, seats alternating; machine, time and cost; a no-model trial
  series; resume, stop, exit codes): `./eo series check | plan | run | status | retry`
  ([tools/continual/README.md](../tools/continual/README.md); `./eo series --help`). One persistent match at a time
  by hand: `./eo run --persistent --series-of N` starts a line, `--carry-from RUN_ID` plays its next match.
  A series takes hours to days: start its driver under `tmux` (or `nohup`), so a dropped ssh session does not stop it.
- **Checkpoint Evaluation** (saved programs replayed with model access cut, against fixed opponents):
  `./eo checkpoint check | lines | plan | run | status | collect | figs` (`./eo checkpoint --help`; `./eo growth` is
  the same command; `figs` draws with matplotlib, which `requirements.txt` does not install:
  `pip install matplotlib`); `./eo replay-controller` replays one saved program. Two runnable examples:
  `./eo checkpoint check soccer_ssl` checks the sport's fixed-opponent configuration (`sports/<sport>/retest.toml`;
  no Docker), and `./eo replay-controller runs/<fixture>/run-1 --seat A --vs oracle --seeds 1` replays seat A's last
  saved program of a model Run against the reference player on public seed 1, with its model access cut. After a
  series of your own, `./eo checkpoint lines state/P1 --series --sport soccer_ssl --tree . --out L.json` turns its
  state directory into lines (one per model entrant, its valid matches in order), the input of
  `./eo checkpoint plan --lines L.json --out jobs.jsonl`. Exit codes of `run`, `status` and `collect`:

  | Code | `run` | `status`, `collect` |
  |---|---|---|
  | 0 | every job done (or stopped with `WORK/STOP`) | done; `collect` leaves failed jobs out and lists them under `excluded` |
  | 1 | some jobs failed after their tries; `collect` still collects the others | (not used) |
  | 2 | nothing started: `WORK/res` holds results of other jobs under these job ids (give the jobs file they were run from, or a new `--work`) | the same refusal |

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
- Persistent lines (a Continual series) run on this backend as on the docker backends. Start a series driver under `tmux` or `nohup` on the submit side: a driver that dies without warning can leave its Slurm job playing; the next start names the job and refuses until the job is gone (`scancel`) and `--abandon-running` is given (tools/continual/README.md).
- Model seats, GPU seats, many parallel runs: [APPTAINER.md](APPTAINER.md).

## 2. Look at a match

- `./eo show runs/<fixture>/run-1`: validity, scores, faults and the evidence check of one Run (any Run directory
  or fixture directory, wherever it lies); it exits 1 when `verdict.json` disagrees with the Run record.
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
./eo comp run    <id> [--backend compose|apptainer] [--max N]   # the Runner plays them; SIGTERM stops cleanly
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
bash tools/ci/runner/unit.sh                  # the unit tests without a simulator (`python3 tools/ci/testmap.py list unit` lists them; 6 at a time, about 10 min)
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
  [DEVELOPING.md](DEVELOPING.md) ("Add a sport"), [competitions/README.md](../competitions/README.md),
  `framework/competition/fwspec/` (the `eo-*` schemas: taskspec, world-plugin, world-report, fixture, run, evidence,
  verdict, ...).
