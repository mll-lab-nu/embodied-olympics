# Embodied Olympics

**Given fixed resources, can general AI agents autonomously develop, run and improve embodied systems to win
sustained physical competitions?**

Embodied Olympics answers this with physically simulated sports. An AI coding agent (Claude Code, Codex, ...) gets a
robot, a venue, an opponent and a compute budget. It writes the programs that play, runs them in a live match, watches
the result and improves them between points. Only the match result counts.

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
in this process: no Docker, a few seconds on one CPU.

```bash
python3 tools/play_local.py hello --format duel --seed 1 --out runs/hello-duel   # scores, winner, replay digest
PYTHONPATH=.:framework:sports/hello python3 -m core.episode sports/hello/plugin.py runs/hello-duel   # replay it
```

On a machine without a display, add `MUJOCO_GL=osmesa` (or `MUJOCO_GL=egl` with a GPU driver) in front of the first
command: the reference player looks at the camera image. These need the system's OpenGL libraries, which pip does not
install (Debian / Ubuntu: `sudo apt-get install libosmesa6 libgl1`); without them the first command stops with
"an OpenGL platform library has not been loaded". `tools/play_local.py SPORT` plays the built-in players of any sport the
same way (heavier sports take minutes).

### A full match of a release sport (a big machine)

A live match runs every seat, the world and the platform's opponent in their own containers, with the CPUs the Task
pins: the Athlete badminton match below needs about 34 whole vCPUs (one seat of 16, the world's 12, the platform
seat, the practice player), so a 48-vCPU Linux host with Docker (compose v2). The simulator images are
`ghcr.io/mll-lab-nu/eai-olympiad*` (recipes in `tools/images/`).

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

## Releases, results and open boards

- **Releases and results**: which tag and which sport revisions each result ran on, and how to replay it:
  **[docs/RELEASES.md](docs/RELEASES.md)**. `v1.0.0` is the code of the paper (18 sports, 7 models, Engineer track);
  `v1.0.1` adds the wheeled soccer extension (`soccer_ssl-19a`).
- **Open boards**: new models join a sport's Episodic and Continual boards by the **Open Ranking Protocol v1.4**
  (`tools/openrank`): **[docs/OPEN_RANKING_PROTOCOL.md](docs/OPEN_RANKING_PROTOCOL.md)**. Wheeled soccer
  (`soccer_ssl`) is the first open sport; how to enter a model is at the top of that document.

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
| `framework/` | the framework packages: `task/`, `run/`, `backends/`, `judge/`, `competition/` (the `eo-*` schemas in `competition/fwspec/`), `analyze/`, `skilleval/` (the skill-evaluation library of the two tracks), `cli.py` (`./eo`) |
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

## License

Our code: MIT, see [LICENSE](LICENSE). Third-party parts keep their own licences: [NOTICE](NOTICE).
