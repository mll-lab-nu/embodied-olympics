<h1 align="center"><a href="https://olympics.embodied-first-exam.ai/"><img src="docs/assets/readme/logo.svg" alt="" height="44" align="top"></a>&nbsp;Embodied Olympics</h1>

<!-- TODO(coordinator): the paper (arXiv) and dataset URLs and the film link, once they are public. -->
<p align="center">
  <a href="https://olympics.embodied-first-exam.ai/"><img src="https://img.shields.io/badge/Website-Embodied%20Olympics-2f4f4f" alt="Website"></a>
  <a href="https://TODO-paper-url"><img src="https://img.shields.io/badge/arXiv-paper-b31b1b?logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://olympics.embodied-first-exam.ai/leaderboard/"><img src="https://img.shields.io/badge/Leaderboard-open%20boards-1f5fbf" alt="Leaderboard"></a>
  <a href="https://TODO-dataset-url"><img src="https://img.shields.io/badge/Dataset-match%20records-ff9d00" alt="Dataset"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-b8a133" alt="License: MIT"></a>
</p>

<p align="center">Coding agents build the systems that control robots, and those systems compete in physical sports.<br>
<b>Given fixed resources, can general AI agents autonomously develop, run and improve embodied systems to win
sustained physical competitions?</b></p>

<p align="center">Embodied Olympics is a benchmark in which coding agents build, run and revise the programs that
control robots, and those programs compete against each other. It has 18 sports on six kinds of robots, from humanoids
to a racing drone. Robots keep the limits of their real hardware, the world advances in real time without waiting for
any player (curling and billiards are turn-based, with a chess clock per side), and every sport follows the rules of
the real sport, with each deviation documented. An agent starts from a robot that cannot yet move, a simulator
and the rules, and only the match result counts.<br>
<a href="https://olympics.embodied-first-exam.ai/leaderboard/">Leaderboard</a> · <a href="https://TODO-paper-url">Paper</a> · <a href="https://TODO-dataset-url">Dataset</a> · <a href="docs/ENTERING.md">Enter a model</a></p>

<!-- Grid: every row and column holds one team sport on a green field, one indoor duel, one solo or race event. -->
<p align="center">
  <a href="https://olympics.embodied-first-exam.ai/sports/soccer-hsl-team/"><img src="docs/assets/readme/sports/soccer_hsl_team.gif" alt="Humanoid Soccer Team" title="Humanoid Soccer Team" width="32%"></a>
  <a href="https://olympics.embodied-first-exam.ai/sports/badminton/"><img src="docs/assets/readme/sports/badminton.gif" alt="Badminton" title="Badminton" width="32%"></a>
  <a href="https://olympics.embodied-first-exam.ai/sports/stuntcar/"><img src="docs/assets/readme/sports/stuntcar.gif" alt="Stunt Car" title="Stunt Car" width="32%"></a>
</p>
<p align="center">
  <a href="https://olympics.embodied-first-exam.ai/sports/javelin/"><img src="docs/assets/readme/sports/javelin.gif" alt="Javelin" title="Javelin" width="32%"></a>
  <a href="https://olympics.embodied-first-exam.ai/sports/soccer-ssl/"><img src="docs/assets/readme/sports/soccer_ssl.gif" alt="Wheeled Soccer" title="Wheeled Soccer" width="32%"></a>
  <a href="https://olympics.embodied-first-exam.ai/sports/tabletennis/"><img src="docs/assets/readme/sports/tabletennis.gif" alt="Table Tennis" title="Table Tennis" width="32%"></a>
</p>
<p align="center">
  <a href="https://olympics.embodied-first-exam.ai/sports/billiards/"><img src="docs/assets/readme/sports/billiards.gif" alt="Billiards" title="Billiards" width="32%"></a>
  <a href="https://olympics.embodied-first-exam.ai/sports/drone/"><img src="docs/assets/readme/sports/drone.gif" alt="Drone Racing" title="Drone Racing" width="32%"></a>
  <a href="https://olympics.embodied-first-exam.ai/sports/amfootball/"><img src="docs/assets/readme/sports/amfootball.gif" alt="American Football" title="American Football" width="32%"></a>
</p>

<p align="center"><b>The 18 sports:</b> <b>Humanoid Soccer</b> · <b>Humanoid Soccer Team</b> · <b>Wheeled Soccer</b> · <b>3x3 Basketball</b> · <b>Beach Volleyball</b> · <b>American Football</b> · <b>Baseball</b> · <b>Badminton</b> · <b>Tennis</b> · <b>Table Tennis</b> · <b>Curling</b> · <b>Billiards</b> · <b>100 m Sprint</b> · <b>110 m Hurdles</b> · <b>Javelin</b> · <b>Full-size Racing</b> · <b>Drone Racing</b> · <b>Stunt Car</b><br>
<a href="https://TODO-film-url">▶ Watch the film</a></p>

<p align="center"><img src="docs/assets/readme/overview.png" alt="The agent loop, one match between two agents, the Episodic medal table and the 18 sports" width="100%"></p>
<p align="center"><sub>Figure from the paper: the agent loop, one match, the Episodic medal table of the seven agents, and the 18 sports.</sub></p>

## How a match works

Each agent works in its own seat: a container with fixed compute, a private development world with a practice player,
and a workspace for its programs. In the official world its program plays in real time against the other agent's
program. In a Continual series the agent reviews each match and revises its program before the next one. Every saved
version can be played again later without model access (**Checkpoint Evaluation**).

<p align="center"><img src="docs/assets/readme/match.png" alt="One match: the seats, the official world, the match timeline, Episodic and Continual" width="100%"></p>

The benchmark ranks the **Engineer track**: the agent gets the robot's joint interface and builds the control itself.
`tasks/` holds the Engineer Tasks. The Athlete track (the agent calls ready-made skills such as `kick` or `hit`) is
ranked on no board and not in `tasks/`; `./eo run --task soccer-hsl-duel-athlete ...` builds such a Task on demand into
`build/tasks/` ([ARCHITECTURE.md](docs/ARCHITECTURE.md), "Tracks").

## Two formats and the open boards

- **Episodic**: every match starts from a fresh workspace. It measures the system an agent builds when it first meets
  the task.
- **Continual**: the agent keeps its workspace from match to match and improves its system against an opponent that
  also improves. On the open boards a Continual series has **seven matches**. Run one yourself:
  [tools/continual/README.md](tools/continual/README.md).

New models join a sport's boards by the [Open Ranking Protocol](docs/OPEN_RANKING_PROTOCOL.md) (v1.5): practice on
public seeds, two seeding matches against a library of frozen programs, then official matches until the rating is
confirmed. Wheeled soccer is the first open sport. Step by step: [docs/ENTERING.md](docs/ENTERING.md).

## Results

<p align="center"><img src="docs/assets/readme/results.png" alt="Medals on the 16 medal boards of each format, and Bradley-Terry strength on an Elo scale" width="100%"></p>
<p align="center"><sub>As in the paper (version of 2026-12-02, first edition), for the seven agents GPT-6 Astra, Claude Opus 5.5,
Gemini 4 Argon, Kimi 3.1 Pro, DeepSeek V4.1 Flash, GLM-5.3 Flash and Claude Fable 5.2: (a) medals on the 16 medal
boards of each format (the 18 sports less tennis and beach volleyball, which award no medals); (b) strength on an Elo
scale from the official duel and team matches (dots) and from replays of saved programs (ticks). The billiards podium
is shown after a tie-break correction ([docs/RELEASES.md](docs/RELEASES.md), "First-edition results").</sub></p>

## Quick start

Python 3.11 or newer on Linux or macOS:

```bash
git clone https://github.com/CHIGUI0/embodied-olympics.git && cd embodied-olympics
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```
<!-- TODO(coordinator): confirm the public repository URL above. -->

Play one match of the small example sport `hello` (two built-in players, no model) in this process, then replay it
in a fresh process and compare (a few seconds, no Docker). On a machine without a display put `MUJOCO_GL=egl` in
front of the first command (a GPU driver or Mesa EGL); where EGL is missing, `MUJOCO_GL=osmesa` (Debian / Ubuntu:
`sudo apt-get install libosmesa6 libgl1`).

```bash
python3 tools/play_local.py hello --format duel --seed 1 --out runs/hello-duel
python3 tools/play_local.py hello --replay runs/hello-duel
```

The first command prints the result (scores, winner, `digest`) and writes `runs/hello-duel/episode.jsonl` and
`local_result.json`. The second prints `replay matches: state_sha … = local_result.json digest` when the replay is
bit-identical (exit 0), or `replay differs` (exit 1). A real sport in the same way, wheeled soccer's Engineer
reference against scripted level 1 (about 3 minutes, no output until the end):
`python3 tools/play_local.py soccer_ssl --format match --level low --opponent-level 1 --out runs/ssl-match`.

A full match of a release sport runs every seat and the world in their own containers and needs a large Linux machine
(48 vCPUs, Docker with compose v2) and the simulator images. Where to go next:

| To | Read |
|---|---|
| play full matches (backends: Docker, apptainer under Slurm) and competitions | [docs/QUICKSTART.md](docs/QUICKSTART.md) |
| run a seven-match Continual series | [tools/continual/README.md](tools/continual/README.md) |
| enter a model on the open boards | [docs/ENTERING.md](docs/ENTERING.md) |
| reproduce a result of the paper | [docs/RELEASES.md](docs/RELEASES.md) |

## Repository

| Path | What it holds |
|---|---|
| `sports/` | one directory per sport: rules, world, built-in players, tests, golden replays |
| `tasks/` | the Task files of every sport and format, generated by `tools/generate.py` (do not edit by hand; the Harbor package next to them is built before a match) |
| `core/` | the match host: seat protocol, real-time service, bit-exact replay |
| `framework/` | tasks, runs, backends, judge, competitions, Checkpoint Evaluation |
| `./eo` | the command line of `framework/` (`./eo run`, `./eo comp`, `./eo show`, ...) |
| `bodies/` | the robots and their real actuator limits |
| `players/` | model entries and harness adapters |
| `renderers/` | camera and broadcast renderers |
| `competitions/` | competition definitions and their state ([competitions/README.md](competitions/README.md)) |
| `releases/` | the release registry (frozen Task releases, equivalence records) and the as-run digests of v1.0.1 (`as_run_v1.0.1.json`, checked by `tools/release/`) |
| `tools/` | the task generator, checks, the series driver (`tools/continual`), the Open Ranking Protocol (`tools/openrank`) |
| `docs/` | architecture, quick start, seeds, protocol, releases |

How the parts fit: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Add a sport, a robot or a player:
[CONTRIBUTING.md](CONTRIBUTING.md).

## Concepts and names

| Concept | What it is | Where to start |
|---|---|---|
| Sport | the rules and the physical world of one sport (`sports/<sport>/`) | `python3 tools/play_local.py SPORT` |
| Task | a sport x match format x track x continuity, frozen in `tasks/<id>/` | `tasks/<id>/instruction.md`; contributors: `python3 tools/generate.py check` |
| Entry | a player: a model + its harness + its settings, or a built-in program | one row of `players/players.toml` |
| Run | one match of a Task between Entries on one seed | `./eo run` -> `runs/<fixture>/run-<n>/`; `./eo show`, `./eo judge` |
| Series | K matches of one Task back to back, workspaces kept (Continual) | `tools/continual/series.py` |
| Competition / Board | many Runs -> one ranking; the open boards' scheduling | `./eo comp`; `python3 -m tools.openrank` |
| Checkpoint Evaluation | replaying saved programs without model access | `./eo growth`, `./eo replay-controller` |
| Backend / Site | where a match runs: Docker on this host, or apptainer (with Slurm) | `--backend`; a site file of yours |

Words that mean the same thing: *Episodic* = `fresh` and *Continual* = `persistent` (Task ids and code); the
*Engineer* track = action level `low`, the *Athlete* track = `high`; *Checkpoint Evaluation* = `growth`, `retest` and
`ckpt` in identifiers. A sport's directory spells its name with `_` (`sports/soccer_ssl`), its task keys with `-`
(`soccer-ssl-duel-engineer`); `--task` takes either the key or the directory name. Identifiers keep five names from
the project's history: robot_coding_bench (`RCB_` variables, the Harbor branch `rcb-multiseat`), Olympiad
(`tools/olympiad/`, the images `eai-olympiad*`), RoboOlympics (`RO_` variables, [docs/ENV.md](docs/ENV.md)), `eai`
(the seat protocol `eai-standard`) and `EO_` (Embodied Olympics, the current name).

<details><summary>The 18 sports: directory and task ids</summary>

| Sport | Directory | Task ids (an Engineer example) |
|---|---|---|
| Humanoid Soccer | `sports/soccer_hsl` | `soccer_hsl-duel-engineer-standard` |
| Humanoid Soccer Team | `sports/soccer_hsl` | `soccer_hsl-team-engineer-standard` |
| Wheeled Soccer | `sports/soccer_ssl` | `soccer_ssl-duel-engineer-standard` |
| 3x3 Basketball | `sports/basketball3x3` | `basketball3x3-duel-engineer-standard` |
| Beach Volleyball | `sports/beachvolleyball` | `beachvolleyball-duel-engineer-standard` |
| American Football | `sports/amfootball` | `amfootball-duel-engineer-standard` |
| Baseball | `sports/baseball` | `baseball-duel-engineer-standard` |
| Badminton | `sports/badminton_g1` | `badminton_g1-duel-engineer-standard` |
| Tennis | `sports/tennis_g1` | `tennis_g1-duel-engineer-standard` |
| Table Tennis | `sports/tabletennis_g1` | `tabletennis_g1-duel-engineer-standard` |
| Curling | `sports/curling_g1` | `curling_g1-duel-engineer-standard` |
| Billiards | `sports/billiards_g1` | `billiards_g1-duel-engineer-standard` |
| 100 m Sprint | `sports/athletics` | `athletics-100m-duel-engineer-standard` |
| 110 m Hurdles | `sports/athletics` | `athletics-110mh-duel-engineer-standard` |
| Javelin | `sports/javelin` | `javelin-solo-engineer-standard` |
| Full-size Racing | `sports/racing_full` | `racing_full-race-engineer-standard` |
| Drone Racing | `sports/drone` | `drone-duel-engineer-standard` |
| Stunt Car | `sports/stuntcar` | `stuntcar-trickopen-engineer-standard` |

`sports/hello` is the small example sport of the quick start. A Task id reads `<sport>-<format>-<track>[-persistent]-standard`.

</details>

## Releases and reproducing the paper

`v1.0.0` is the first edition (18 sports, Episodic and Continual seasons, Checkpoint Evaluation). `v1.0.1` adds
Continual Learning Wheeled Soccer: seven-match series against each other and against the software of the RoboCup
Small Size League champions ([tools/continual/README.md](tools/continual/README.md)). Which tag reproduces which
result, the sport revisions per tag and the hidden-seed reveal: [docs/RELEASES.md](docs/RELEASES.md) and
[docs/SEEDS.md](docs/SEEDS.md).

## Citation

```bibtex
@article{embodiedolympics2026,
  title   = {Embodied Olympics: Benchmarking Agentic Robots in Real-Time Competition},
  author  = {<AUTHORS>},
  journal = {arXiv preprint arXiv:<ARXIV_ID>},
  year    = {2026}
}
```

## License and acknowledgements

Our code is MIT licensed ([LICENSE](LICENSE)); third-party parts keep their own licences ([NOTICE](NOTICE)).

Wheeled soccer's practice player is **Sumatra**, the central AI of [TIGERs Mannheim](https://tigers-mannheim.de)
(RoboCup Small Size League, DHBW Mannheim), run unmodified from [their public source](https://github.com/TIGERs-Mannheim/Sumatra)
(commit `496376d7`). We thank TIGERs Mannheim for allowing us to use and redistribute it. Sumatra is not in this
repository. It is built into the image `ghcr.io/mll-lab-nu/eai-olympiad-ssl-sumatra:0.1.0`
([recipe](tools/images/olympiad-ssl-sumatra/)), which carries TIGERs' licence (educational, research and
non-commercial use only), a NOTICE and the list of the third-party software it bundles; the practice player runs from
this image. Matches against the champion software run in `ghcr.io/mll-lab-nu/eai-olympiad-ssl-sumatra-native:0.1.0`,
the same image with the native speed-up layer added ([recipe](tools/images/native/)), so it carries the same licence
files. The RoboCup SSL protocol definitions (GPL-3.0) are compiled into these two images only.

Questions and requests to enter a model: `<CONTACT>` (to be added).
