# Embodied Olympics

**Given fixed resources, can general AI agents autonomously develop, run and improve embodied systems to win
sustained physical competitions?**

Embodied Olympics studies this question with physically simulated sports. An AI coding agent (Claude Code, Codex, ...) gets a
robot, a venue, an opponent and a compute budget. It writes the programs that play, runs them in a live match, watches
the result and improves them between points. Only the match result counts.

**What this repository holds today**

- **The first edition** (`v1.0.0`): 18 sports on the Engineer track, two competition formats per sport (**Episodic**:
  every match from a fresh workspace; **Continual**: a season in which each agent's workspace carries from match to
  match), and **Checkpoint Evaluation** (saved programs replayed against each other and against fixed opponents,
  without model access).
- **v1.0.1: Continual Learning Wheeled Soccer** (`dev/v1.0.1`, tag pending): wheeled soccer `soccer_ssl-19a` with the
  software of the RoboCup Small Size League champions as an opponent, seven-match series in which each agent keeps its
  workspace, and the Open Ranking Protocol by which new models join a sport's boards.
- The paper reports results of the first edition and of the Continual Learning series; which tag reproduces which
  result:
  [Releases, results and the paper](#releases-results-and-the-paper).

- **Real physics**: every sport runs in a physics engine (MuJoCo for most; pooltool for billiards), and every robot
  obeys its real actuator limits.
- **Real perception**: a seat sees what a real competitor would: its cameras, its own body state and the referee's
  information. Simulator ground truth is never exposed.
- **Real time**: in real-time sports the world never waits; thinking and computing cost game time.
- **Two tracks**: as an **Athlete** the agent uses the sport's skill API (`hit`, `kick`, `throw`) and builds the
  competitive decisions; as an **Engineer** it gets the robot model, joint interfaces with real limits and generic
  engineering tools, and builds the robot's control itself. The published results and boards rank the Engineer
  track only; the Athlete track's tasks are here and run, but are not evaluated.
- **Reproducible**: every match is logged and replayed bit for bit in a fresh process before it is judged. Official
  matches run in the portable float mode, so their replays reproduce bit for bit on any x86-64 CPU with AVX2 and FMA
  (AMD Zen and Intel Haswell or newer). Official matches use hidden seeds whose salted commitments are published in
  advance; a sport's seeds are revealed once its board version closes to new entrants, so anyone can then replay its
  matches.

## Sports

The release carries 18 sports. More sports are in development.

| Sport | Id | Timing |
|---|---|---|
| Robot soccer 3 v 3 (RoboCup HSL, Booster T1): duel | `soccer_hsl` | real time |
| Robot soccer 3 v 3 (RoboCup HSL, Booster T1): team | `soccer_hsl` | real time |
| Wheeled robot soccer 11 v 11 (RoboCup SSL Division A) | `soccer_ssl` | real time |
| Drone racing | `drone` | real time |
| Rocket stunt car | `stuntcar` | real time |
| Badminton (Unitree G1) | `badminton_g1` | real time |
| Baseball (Unitree G1) | `baseball` | real time |
| Javelin throw (Unitree G1) | `javelin` | real time |
| Curling (Unitree G1) | `curling_g1` | turn-based |
| Billiards (Unitree G1) | `billiards_g1` | turn-based |
| Full-size autonomous racing | `racing_full` | real time |
| Basketball 3x3 | `basketball3x3` | real time |
| Tennis (Unitree G1) | `tennis_g1` | real time |
| American football 8 v 8 | `amfootball` | real time |
| Table tennis (Unitree G1) | `tabletennis_g1` | real time |
| Sprint | `athletics` | real time |
| Hurdles | `athletics` | real time |
| Beach volleyball 2 v 2 (Unitree G1) | `beachvolleyball` | real time |

Each sport offers some of these formats: solo, match (against the platform's practice player at graded levels), duel,
team and race. `sports/hello/` is a minimal example sport for contributors.

## Quick start

### Installation

Python >= 3.11 on Linux or macOS:

```bash
git clone <this repository> embodied-olympics && cd embodied-olympics
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt          # mujoco, numpy, pillow, pyyaml, jsonschema (the pins of the CI)
```

### A first match on a laptop

`hello` is the minimal example sport (a throwing game, `sports/hello/README.md`). Its built-in players play one match
in this process: no Docker, a few seconds on one CPU. On a machine without a display, set `MUJOCO_GL` first
(below).

```bash
python3 tools/play_local.py hello --format duel --seed 1 --out runs/hello-duel   # scores, winner, replay digest
PYTHONPATH=.:framework:sports/hello python3 -m core.episode sports/hello/plugin.py runs/hello-duel   # replay it
```

On a machine without a display, add `MUJOCO_GL=osmesa` (or `MUJOCO_GL=egl` with a GPU driver) in front of the first
command: the reference player looks at the camera image. These need the system's OpenGL libraries, which pip does not
install (Debian / Ubuntu: `sudo apt-get install libosmesa6 libgl1`); without them the first command stops with
"an OpenGL platform library has not been loaded". `tools/play_local.py SPORT` plays the built-in players of any sport the
same way (heavier sports take minutes; billiards also needs `pooltool`, pinned in
`tools/images/olympiad-billiards-g1/requirements.txt`).

### A full match of a release sport (a big machine)

A live match runs every seat, the world and the platform's opponent in their own containers, with the CPUs the Task
pins: the Athlete badminton match below needs about 34 whole vCPUs (one seat of 16, the world's 12, the platform
seat, the practice player), so a 48-vCPU Linux host with Docker (compose v2). The simulator images are
`ghcr.io/mll-lab-nu/eai-olympiad*`: pull them (or build them from the recipes in `tools/images/`) before the first
match; each Task pins its image by ID and the Runner refuses a host whose image differs
([docs/QUICKSTART.md](docs/QUICKSTART.md), section 0). In the commands below, `runs/<fixture>/run-1` is the directory
that `eo run` prints at the end.

```bash
python3 tools/generate.py                                                    # write every task package
./eo run --task badminton-g1-match-athlete --entry oracle                    # one match -> runs/<fixture>/run-1/
./eo show runs/<fixture>/run-1                                               # the record, verdict and evidence check
./eo judge runs/<fixture>/run-1                                              # judge again from the evidence
./eo comp dryrun runs/comp-demo --check                                      # six demo competitions, stand-in players
```

`oracle` is the built-in reference player. A competition of your own is a definition file under `competitions/`
(`competitions/README.md`: `eo comp plan competitions/<id>.yaml`, then `eo comp run <id>`). Model entries
(`players/players.toml`) also need the pinned Harbor fork and your own model credentials, passed to the tools as
files only (`.env.example` lists the variable names). Every command, the apptainer / Slurm backend and the competition
workflow: **[docs/QUICKSTART.md](docs/QUICKSTART.md)**.

## Releases, results and the paper

Every match record names the sport revision, core version and task release it ran on; a result is reproduced on the
tag that carries them. Full tables and replay steps: **[docs/RELEASES.md](docs/RELEASES.md)**.

| Result in the paper | Code | What reproduces it |
|---|---|---|
| Episodic and Continual seasons of the first edition (18 sports; 7 agents in Episodic, 6 of them in Continual; medal boards, strength ratings) | `v1.0.0-rc4` (full-size racing: `v1.0.0-rc6`; its seven-car Episodic race: `v1.0.0`) | the match records and their replays ([docs/SEEDS.md](docs/SEEDS.md), "reproduce an official result", once the hidden seeds are revealed) |
| Checkpoint Evaluation (match replay, cross replay, fixed opponents, solo and race re-runs) | `v1.0.0` (`eo growth`) | the saved programs of the seasons; the runner as it ran carries a small patch that is not yet in this repository (below) |
| Continual Learning Wheeled Soccer: the six seven-match series, offline cross-play of saved versions, update decomposition and CSI | `v1.0.1` (`soccer_ssl-19a`, core `0.5.41`; the series ran on commit `8ee246ec`) | the series records; what was run: [docs/OPEN_RANKING_PROTOCOL.md](docs/OPEN_RANKING_PROTOCOL.md), section 5.10; the series and analysis drivers are not yet in this repository (below) |
| Reading of the updates between matches (seasons and series) | the first-edition seasons (`v1.0.0-rc4`) and the series (`v1.0.1`) | the session records, notes and program changes of each update, with its measured change against fixed opponents (Checkpoint Evaluation; in the series, the series' fixed references); the update-reading codebook and schema are not yet in this repository (below) |

Match records, replays and saved programs: dataset link to be added (`<DATASET_URL>`). Project page: `<PROJECT_URL>`.

**Open boards.** New models join a sport's Episodic and Continual boards by the **Open Ranking Protocol v1.4**
(`tools/openrank`): **[docs/OPEN_RANKING_PROTOCOL.md](docs/OPEN_RANKING_PROTOCOL.md)**. Wheeled soccer (`soccer_ssl`)
is the first open sport. How a new model enters, step by step: **[docs/ENTERING.md](docs/ENTERING.md)**.

### Not yet in this repository

The paper uses these tools, which are not in this repository yet. Until they are, the results they produce can be
checked against the published tables and match records; recomputing them needs these tools, and replaying official
matches needs the hidden seeds, which are revealed when a sport's board version closes ([docs/SEEDS.md](docs/SEEDS.md)).

- **Series driver**: plays a seven-match series on the apptainer / slurm backend (seat swaps, voids, reruns, stop,
  manifests). In the series against the champion software it also sets that opponent: level 4 of the `match` format
  in the image `ghcr.io/mll-lab-nu/eai-olympiad-ssl-sumatra`.
- **Series definitions**: the competition and series files of the six series (they name hidden seed positions; they
  are published once the sport's hidden seeds are revealed).
- **Offline cross-play driver**: the game lists of the 19-cell version grid, the first-against-last cells and the
  fixed-reference games, over `eo replay-controller`, which is in this repository.
- **Update decomposition and CSI**: the scripts that compute the two-factor decomposition, first against last and
  the Competitive Self-Improvement score from the cross-play games.
- **Fixed-reference levels** of the series' saved versions and their statistical analysis.
- **Continual board builder**: the page of series results built from the match records.
- **Update-reading codebook and schema**: the form that the model readers filled for every update between matches.
- **Checkpoint Evaluation runner patch as run**: extra files added to a replayed program and a retry of a replay's
  start (`framework/growth/`).
- **Billiards standings order**: the published billiards standings read the points table with the remaining
  balls as lower-is-better; the fix is not yet merged.

## How it works

| Concept | What it is | Where |
|---|---|---|
| **Task** | one sport, format and track, frozen: TaskSpec, instruction, source manifest, lock, release digest | `framework/task/`, `tasks/<task>/` |
| **Entry** | a player: model + harness + configuration, or a built-in (`oracle`, `nop`) | `players/players.toml` |
| **Competition** | fills a Task's seats with Entries, plans Fixtures (seeds, seatings), ranks the Verdicts | `framework/competition/`, `competitions/` |
| **Run** | one Fixture played once: the Runner starts the world and the seats, seals the evidence, asks the Judge | `framework/run/` |
| **Backend** | where a Run's containers live: Compose (default), Harbor, or apptainer (Slurm or local) | `framework/backends/` |
| **World + Host** | the sport's World plugin (physics, rules, observation, referee; contract `eo-world/1` in `core/sport.py`) inside the shared Host (real-time / turn service, clock, bit-exact replay) | `sports/<sport>/`, `core/` |
| **Judge** | the verdict as a pure function of the sealed evidence; judging again must reproduce it | `framework/judge/` |

The full picture (the parts and their contracts, a task's life, tracks, formats, competitions, the rules):
**[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**. The abilities each sport tests: [docs/capabilities.md](docs/capabilities.md).

## Seeds and official results

- **Public seeds** (`sport.toml [official] seeds`) are for everyone: development, examples and self-run matches
  (`./eo run ... --seed N`). They never give an official result.
- **Official matches use a hidden seed set** per sport, kept outside the repository. Before any match is played, its
  salted commitments are published (`sports/<sport>/seed_commitments.json`, registered in `sport.toml
  [official.hidden_seeds]`). A separate hidden calibration pool is used only to calibrate the practice players.
- **A sport's hidden seeds and salts are revealed after that sport's current board version closes to new
  entrants**; until then the published commitments (the seeds' salted fingerprints) stand. After the reveal anyone
  can check the seeds against the commitments (`python3 tools/seeds.py check SPORT --private FILE`) and replay every
  official match of that version; the next board version uses a fresh hidden set
  ([docs/OPEN_RANKING_PROTOCOL.md](docs/OPEN_RANKING_PROTOCOL.md), section 6.3). No hidden seed is revealed yet.
- **External teams in the Open Arena** either submit their entry (a `players/players.toml` row or adapter), which we
  run on the official hosts with the hidden seeds for an official result, or run it themselves on public seeds (or
  seeds of their own), which is marked "self-run, unofficial".

The three kinds of seeds, the commands and how to reproduce an official result after the reveal:
**[docs/SEEDS.md](docs/SEEDS.md)**.

## Repository layout

| Directory | What it holds |
|---|---|
| `framework/` | the framework packages: `task/`, `run/`, `backends/`, `judge/`, `competition/` (the `eo-*` schemas in `competition/fwspec/`), `ckpt/` (program snapshots), `growth/` (the Checkpoint Evaluation runner), `analyze/`, `skilleval/` (the skill-evaluation library of the two tracks), `cli.py` (`./eo`) |
| `core/` | the Host: seat protocol, real-time and turn services, episode log and bit-exact replay, the World plugin contract; names no sport and no harness |
| `sports/` | one directory per sport (`sport.toml`, `plugin.py`, simulator, built-in players, tests, golden replays); `sports/hello/` is the template; `sports/_kit/` is physics several sports share |
| `bodies/` | the robot library: models, real actuator limits, controllers |
| `players/` | Entries (`players.toml`, `adapters.toml`), the harness adapters (`harnesses/`), the metering proxy (`metering/`) |
| `renderers/` | camera renderers: MuJoCo (default), MuJoCo showcase, Cycles, Isaac |
| `tasks/` | each task's files, generated by `tools/generate.py` (the Harbor package next to them is a build product) |
| `competitions/` | competition definitions (`<id>.yaml`) and their state |
| `tools/` | the generator (`generate.py`), sport checks (`check`), goldens (`golden.py`), conformance, CI checks (`ci/`), image recipes and pins (`images/`), tests (`tests/`), the older run scripts and the Harbor pin (`olympiad/`) |
| `docs/` | architecture, quickstart, standards, seeds (`SEEDS.md`), environment variables (`ENV.md`), capabilities, protocols, conventions |

All static checks: `bash tools/ci/run_all.sh`. One sport's checks: `tools/check <sport>`.

## Contributing

Add a sport, a robot, a player or a renderer: **[CONTRIBUTING.md](CONTRIBUTING.md)**. Every sport PR also goes through
the common standards in [docs/STANDARDS.md](docs/STANDARDS.md) (shared resource settings, competition and
evaluation, realism, interface, fairness, verification, process); sport owners migrating to framework v0.1 read
[docs/UPDATE_v0.1.md](docs/UPDATE_v0.1.md).

**Names.** The project was first called RoboOlympics. Code identifiers keep the earlier names because recorded
results and task locks depend on them: the dataset `robot-coding-bench/roboolympics`, the task keyword
`roboolympics-v0.2`, the state directory `~/.roboolympics`, the simulator images `eai-olympiad*`, and the environment
variable prefixes `RO_` and `RCB_` (new variables use `EO_`; every variable: [docs/ENV.md](docs/ENV.md)). The launcher is `./eo`.
Release notes of the match core: [CHANGELOG.md](CHANGELOG.md). Where the code came from:
[NOTICE](NOTICE).

## Acknowledgements

The RoboCup SSL sport's practice player is **Sumatra**, the central AI of [TIGERs Mannheim](https://tigers-mannheim.de)
(RoboCup Small Size League, DHBW Mannheim), run unmodified from [their public source](https://github.com/TIGERs-Mannheim/Sumatra)
(commit `496376d7`). We thank TIGERs Mannheim for allowing us to use and redistribute it. Sumatra is not in this
repository; it is built into the image `ghcr.io/mll-lab-nu/eai-olympiad-ssl-sumatra` ([recipe](tools/images/olympiad-ssl-sumatra/)),
which carries TIGERs' licence (educational, research and non-commercial use only), a NOTICE and the list of the
third-party software it bundles. The RoboCup SSL protocol definitions (SSL-Vision, game controller, simulation protocol,
GPL-3.0) are compiled into that image only. See [NOTICE](NOTICE).

## Questions and issues

Questions, bug reports and requests to enter a model: `<CONTACT>` (issue tracker and e-mail to be added).

## Citation

The reference will be completed when the paper is public.

```bibtex
@article{embodiedolympics2026,
  title   = {Embodied Olympics: Benchmarking Agentic Robots in Real-Time Competition},
  author  = {<AUTHORS>},
  journal = {arXiv preprint arXiv:<ARXIV_ID>},
  year    = {2026}
}
```

## License

Our code: MIT, see [LICENSE](LICENSE). Third-party parts keep their own licences: [NOTICE](NOTICE). The champion
software's image (wheeled soccer's practice player) carries TIGERs Mannheim's licence: educational, research and
non-commercial use only.
