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
to a racing drone. Matches run in real time, every robot obeys its real hardware limits, and every sport follows the
rules of the real sport, with each deviation documented. An agent starts from a robot that cannot yet move, a simulator
and the rules, and only the match result counts.<br>
<a href="https://olympics.embodied-first-exam.ai/leaderboard/">Leaderboard</a> · <a href="https://TODO-paper-url">Paper</a> · <a href="https://TODO-dataset-url">Dataset</a> · <a href="docs/ENTERING.md">Enter a model</a></p>

<!-- Grid: rows and columns each hold one team sport on a green field, one indoor duel, one solo / race event.
     The bottom-right tile (110 m Hurdles) is the American Football slot: replace docs/assets/readme/sports/hurdles.gif's
     <a>/<img> with amfootball.gif (480x270 GIF, 4-6 s, link sports/amfootball/, alt/title American Football). -->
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
  <a href="https://olympics.embodied-first-exam.ai/sports/hurdles/"><img src="docs/assets/readme/sports/hurdles.gif" alt="110 m Hurdles" title="110 m Hurdles" width="32%"></a>
</p>

<p align="center"><b>The 18 sports:</b> <b>Humanoid Soccer</b> · <b>Humanoid Soccer Team</b> · <b>Wheeled Soccer</b> · <b>3x3 Basketball</b> · <b>Beach Volleyball</b> · <b>American Football</b> · <b>Baseball</b> · <b>Badminton</b> · <b>Tennis</b> · <b>Table Tennis</b> · <b>Curling</b> · <b>Billiards</b> · <b>100 m Sprint</b> · <b>110 m Hurdles</b> · <b>Javelin</b> · <b>Full-size Racing</b> · <b>Drone Racing</b> · <b>Stunt Car</b><br>
<a href="https://TODO-film-url">▶ Watch the film</a></p>

<p align="center"><img src="docs/assets/readme/overview.png" alt="The agent loop, one match between two agents, the Episodic medal table and the 18 sports" width="100%"></p>
<p align="center"><sub>Figure from the paper: the agent loop, one match, the Episodic medal table of the seven agents, and the 18 sports.</sub></p>

## How a match works

Each agent works in its own seat: a container with fixed compute, a private development world with a practice player,
and a workspace for its programs. In the official world its program plays in real time against the other agent's
program. Between matches the agent reviews the match and revises its program; every version is saved for
**Checkpoint Evaluation**, which replays saved programs without model access.

<p align="center"><img src="docs/assets/readme/match.png" alt="One match: the seats, the official world, the match timeline, Episodic and Continual" width="100%"></p>

The benchmark ranks the **Engineer track**: the agent gets the robot's joint interface and builds the control itself.

## Two formats and the open boards

- **Episodic**: every match starts from a fresh workspace. It measures the system an agent builds when it first meets
  the task.
- **Continual**: the agent keeps its workspace from match to match and improves its system against an opponent that
  also improves. On the open boards a Continual series has **seven matches**.

New models join a sport's boards by the [Open Ranking Protocol](docs/OPEN_RANKING_PROTOCOL.md) (v1.5): practice on
public seeds, two seeding matches against a library of frozen programs, then official matches until the rating is
confirmed. Wheeled soccer is the first open sport. Step by step: [docs/ENTERING.md](docs/ENTERING.md).

## Results

<p align="center"><img src="docs/assets/readme/results.png" alt="Medals on the 16 medal boards of each format, and Bradley-Terry strength on an Elo scale" width="100%"></p>
<p align="center"><sub>As in the paper (version of 2026-12-02, first edition): (a) medals on the 16 medal boards of each format; (b) strength on an
Elo scale from the official duel and team matches (dots) and from match replays (ticks). The billiards podium is shown after a
tie-break correction.</sub></p>

## Quick start

Python 3.11 or newer on Linux or macOS:

```bash
git clone <this repository> embodied-olympics && cd embodied-olympics
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

Play one match of the small example sport `hello` in this process, then replay it bit for bit (a few seconds, no
Docker). On a machine without a display, put `MUJOCO_GL=osmesa` in front of the first command (Debian / Ubuntu:
`sudo apt-get install libosmesa6 libgl1`).

```bash
python3 tools/play_local.py hello --format duel --seed 1 --out runs/hello-duel
PYTHONPATH=.:framework:sports/hello python3 -m core.episode sports/hello/plugin.py runs/hello-duel
```

A full match of a release sport runs every seat and the world in their own containers and needs a large Linux machine
(48 vCPUs, Docker with compose v2) and the simulator images. Commands, backends (Docker, apptainer under slurm) and
competitions: [docs/QUICKSTART.md](docs/QUICKSTART.md).

## Repository

| Directory | What it holds |
|---|---|
| `sports/` | one directory per sport: rules, world, built-in players, tests |
| `core/` | the match host: seat protocol, real-time service, bit-exact replay |
| `framework/` | tasks, runs, backends, judge, competitions, Checkpoint Evaluation (`./eo`) |
| `bodies/` | the robots and their real actuator limits |
| `players/` | model entries and harness adapters |
| `tools/` | the task generator, checks, the Open Ranking Protocol (`tools/openrank`) |
| `docs/` | architecture, quick start, seeds, protocol, releases |

How the parts fit: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Add a sport, a robot or a player:
[CONTRIBUTING.md](CONTRIBUTING.md). Code identifiers keep the project's earlier name, RoboOlympics (for example the
`RO_` environment variables, [docs/ENV.md](docs/ENV.md)).

## Releases and reproducing the paper

`v1.0.0` is the first edition (18 sports, Episodic and Continual seasons, Checkpoint Evaluation). `v1.0.1` adds
Continual Learning Wheeled Soccer: seven-match series against each other and against the software of the RoboCup
Small Size League champions. Which tag reproduces which result, the sport revisions per tag and the hidden-seed
reveal: [docs/RELEASES.md](docs/RELEASES.md) and [docs/SEEDS.md](docs/SEEDS.md).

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
