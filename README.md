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
  engineering tools, and builds the robot's control itself.
- **Reproducible**: every match is logged and replayed bit for bit in a fresh process before it is judged; official
  matches use hidden seeds.

## Sports

Official sports have a frozen configuration with registered hidden seeds; the others are in screening.
`python3 tools/frozen.py` prints the current list.

| Sport | Id | Timing | Status |
|---|---|---|---|
| Table tennis (Franka arm) | `tabletennis` | real time | official |
| Robot badminton (Franka arm) | `badminton` | real time | official |
| Robot badminton (Unitree G1) | `badminton_g1` | real time | official |
| Air hockey (KUKA iiwa) | `airhockey` | real time | official |
| Foosball | `foosball` | real time | official |
| Robot soccer 2 v 2 | `soccer` | real time | official |
| Robot soccer 3 v 3 (RoboCup HSL) | `soccer_hsl` | real time | official |
| Wheeled robot soccer 11 v 11 (RoboCup SSL Division A) | `soccer_ssl` | real time | official |
| Flag football 5 v 5 (IFAF rules, Booster T1) | `flagfootball` | real time | official |
| Robot basketball 3x3 | `basketball3x3` | real time | official |
| Beach volleyball 2 v 2 | `beachvolleyball` | real time | official |
| Discus throw | `discus` | real time | official |
| Javelin throw | `javelin` | real time | official |
| Drone racing | `drone` | real time | official |
| Robot racing | `racing` | real time | official |
| Full-size autonomous racing | `racing_full` | real time | official |
| Rocket stunt car | `stuntcar` | real time | official |
| Billiards | `billiards` | turn-based | official |
| Billiards (Unitree G1) | `billiards_g1` | turn-based | official |
| Curling | `curling` | turn-based | official |
| Curling (Unitree G1) | `curling_g1` | turn-based | official |
| Darts (501) | `darts` | turn-based | official |
| Robot tennis | `tennis` | real time | screening |
| Robot baseball | `baseball` | real time | screening |
| RoboCup Sim3D 7 v 7 | `sim3d` | real time | screening |
| Target archery in the wind | `archery` | turn-based | screening |
| Robot basketball shootout | `basketball` | turn-based | screening |
| Ten-pin bowling | `bowling` | turn-based | screening |
| Disc golf | `discgolf` | turn-based | screening |
| Robot epee fencing | `fencing` | turn-based | screening |
| Mini-golf putting | `golf` | turn-based | screening |

Each sport offers some of these formats: solo, match (against the platform's scripted opponent at graded levels),
duel, team and race. `sports/hello/` is a minimal example sport for contributors.

## Quick start

Requirements: Linux, Python >= 3.11, Docker with compose v2. The simulator images are
`ghcr.io/mll-lab-nu/eai-olympiad*` (recipes in `tools/images/`).

```bash
python3 tools/generate.py                                                    # write every task package
./eo run --task tabletennis-match-athlete --entry oracle                     # one match -> runs/<fixture>/run-1/
./eo run --task tabletennis-duel-engineer --entry A=oracle --entry B=oracle  # a duel
./eo show runs/<fixture>/run-1                                               # the record, verdict and evidence check
./eo judge runs/<fixture>/run-1                                              # judge again from the evidence
./eo comp plan competitions/<id>.yaml && ./eo comp run <id>                  # a competition
```

`oracle` is the built-in reference player. Model entries (`players/players.toml`) also need the pinned Harbor fork and
your own model credentials, passed to the tools as files only (`.env.example` lists the variable names). Every command,
the apptainer / Slurm backend and the competition workflow: **[docs/QUICKSTART.md](docs/QUICKSTART.md)**.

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
| `tools/` | the generator (`generate.py`), sport checks (`check`), goldens (`golden.py`), conformance, CI checks (`ci/`), image recipes and pins (`images/`), run scripts, broadcast and showcase (`olympiad/`) |
| `docs/` | architecture, quickstart, standards, capabilities, protocols, conventions |

All static checks: `bash tools/ci/run_all.sh`. One sport's checks: `tools/check <sport>`.

## Contributing

Add a sport, a robot, a player or a renderer: **[CONTRIBUTING.md](CONTRIBUTING.md)**. Every sport PR also goes through
the common standards in [docs/STANDARDS.en.md](docs/STANDARDS.en.md) (shared resource settings, competition and
evaluation, realism, interface, fairness, verification, process); sport owners migrating to framework v0.1 read
[docs/UPDATE_v0.1.en.md](docs/UPDATE_v0.1.en.md).

**Names.** The project was first called RoboOlympics. Code identifiers keep the earlier names because recorded
results and task locks depend on them: the dataset `robot-coding-bench/roboolympics`, the task keyword
`roboolympics-v0.2`, the state directory `~/.roboolympics`, the simulator images `eai-olympiad*`, and the environment
variable prefixes `RO_` and `RCB_` (new variables use `EO_`). The launcher is `./eo`. Where the code came from:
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
