<h1 align="center"><a href="https://olympics.embodied-first-exam.ai/"><img src="docs/assets/readme/logo.svg" alt="" height="44" align="top"></a>&nbsp;Embodied Olympics</h1>

<!-- TODO(coordinator): the paper (arXiv) and dataset URLs and the film link, once they are public. -->
<p align="center">
  <a href="https://olympics.embodied-first-exam.ai/"><img src="https://img.shields.io/badge/Website-Embodied%20Olympics-2f4f4f" alt="Website"></a>
  <a href="https://TODO-paper-url"><img src="https://img.shields.io/badge/arXiv-paper-b31b1b?logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://olympics.embodied-first-exam.ai/leaderboard/"><img src="https://img.shields.io/badge/Leaderboard-open%20boards-1f5fbf" alt="Leaderboard"></a>
  <a href="https://TODO-dataset-url"><img src="https://img.shields.io/badge/Dataset-match%20records-ff9d00" alt="Dataset"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-b8a133" alt="License: MIT"></a>
</p>

Embodied Olympics is a benchmark in which coding agents build, run, and revise robot control systems in 18 sports on
six simulated platforms. Agents start without supplied motor skills and work within fixed time and compute budgets.

- **Real time**: the world runs on the wall clock and never waits.
- **Real robot limits**: robots keep their real hardware limits: torque, speed and actuation delay.
- **Real sensors**: programs get what a robot's own computer would get from its cameras and sensors, a little late.
- **Real rules**: each sport follows its official rule book, adapted to the robots where needed.
- **Low-level control**: programs send the real robot's own low-level commands; no walking or balance controller is
  supplied.

> **Can coding agents develop, operate, and continually improve embodied systems through sustained physical
> competition?**

- [What Can Agent-Built Robotic Systems Do?](https://olympics.embodied-first-exam.ai/findings/#capability)
- [How Do Agents Autonomously Engineer Robotic Systems?](https://olympics.embodied-first-exam.ai/findings/#engineering-part)
- [How Do Agents Continually Improve Their Own Robotic Systems?](https://olympics.embodied-first-exam.ai/findings/#adaptive-part)

<p align="center"><a href="https://olympics.embodied-first-exam.ai/leaderboard/">Leaderboard</a> · <a href="https://olympics.embodied-first-exam.ai/findings/">Findings</a> · <a href="https://TODO-paper-url">Paper</a> · <a href="https://TODO-dataset-url">Dataset</a> · <a href="docs/ENTERING.md">Enter a model</a></p>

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

## The 18 sports

| Sport | Robots | Demands | Match | Timing | Prep | GPU |
|---|---|---|---|---|---:|:---:|
| **Solo** | | | | | | |
| [100 m Sprint](sports/athletics/README.md) | G1 | Locomotion | 3 races | real&nbsp;time | 2&nbsp;h | ● |
| [110 m Hurdles](sports/athletics/README.md) | G1 | Locomotion | 3 races | real&nbsp;time | 2&nbsp;h | ● |
| [Javelin](sports/javelin/README.md) | G1 | Throwing | 6 trials, the best valid mark counts | real&nbsp;time | 2&nbsp;h | ● |
| [Stunt Car](sports/stuntcar/README.md) | Stunt car | Vehicle dynamics | 2 practice runs, then 3 scored runs | real&nbsp;time | 0.5&nbsp;h | – |
| **Duel** | | | | | | |
| [Badminton](sports/badminton_g1/README.md) | G1 | Interception | One game to 11 points; a 2-point lead from 10–10, at most 15 | real&nbsp;time | 2&nbsp;h | ● |
| [Table Tennis](sports/tabletennis_g1/README.md) | G1 | Interception | One game to 11 points with a lead of 2, or first to 15 | real&nbsp;time | 2&nbsp;h | ● |
| [Curling](sports/curling_g1/README.md) | G1 | Friction (ice) | 4 ends of 5 stones per side, up to 3 extra ends; 1 h chess clock per side | turn&#8209;based | 2&nbsp;h | – |
| [Billiards](sports/billiards_g1/README.md) | G1 | Friction (cloth) | One rack of eight-ball, at most 60 shots per side; 2 h chess clock per side | turn&#8209;based | 2&nbsp;h | – |
| [Tennis](sports/tennis_g1/README.md) | G1 | Interception, locomotion | One tie-break game: first to 7 points with a lead of 2 | real&nbsp;time | 2&nbsp;h | ● |
| **Team** | | | | | | |
| [Humanoid Soccer](sports/soccer_hsl/README.md) | T1 ×3 | Locomotion, team play | Two halves of 10 min; penalty shoot-out when a winner is needed | real&nbsp;time | 2&nbsp;h | ● |
| [Humanoid Soccer Team](sports/soccer_hsl/README.md) | T1 ×3 | Multi-agent team | As humanoid soccer, with one agent per robot | real&nbsp;time | 2&nbsp;h | ● |
| [Wheeled Soccer](sports/soccer_ssl/README.md) | SSL ×11 | Team play | Two halves of 5 min of playing time | real&nbsp;time | 1&nbsp;h | – |
| [3x3 Basketball](sports/basketball3x3/README.md) | G1 ×3 | Throwing, contact | 16 check balls, 8 per team, within 8 min | real&nbsp;time | 2&nbsp;h | ● |
| [American Football](sports/amfootball/README.md) | T1 ×8 | Contact, team play | Two halves of 10 min, 25 s play clock | real&nbsp;time | 2&nbsp;h | ● |
| [Baseball](sports/baseball/README.md) | G1 ×5 | Interception, throwing | 2 innings, up to 2 extra innings | real&nbsp;time | 2&nbsp;h | ● |
| [Beach Volleyball](sports/beachvolleyball/README.md) | G1 ×2 | Interception, team play | One set to 15 points with a lead of 2; at 16–16 the next point wins | real&nbsp;time | 2&nbsp;h | ● |
| **Race** | | | | | | |
| [Drone Racing](sports/drone/README.md) | Quadrotor | Flight dynamics | Flights of 3 laps: a time trial of 3 rounds, heats of three drones, a four-drone final | real&nbsp;time | 1&nbsp;h | – |
| [Full-size Racing](sports/racing_full/README.md) | Race car | Vehicle dynamics | One race of 10 laps, all players on the track together (7 cars); Continual: a series of three races of 6 cars, ranked by total points | real&nbsp;time | 1&nbsp;h | – |

G1, T1: Unitree G1 and Booster T1 humanoids; SSL: Small Size League robot; the count is the robots of one player.
Real time: the world advances at 1/1 speed. Prep: preparation time. ●: the seat has a GPU; –: CPU only. The Tasks
each board ranks: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#the-18-sports).

## Quick start

Python 3.11 or newer on Linux or macOS; the first match needs no Docker.

```bash
git clone https://github.com/CHIGUI0/embodied-olympics.git && cd embodied-olympics
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```
<!-- TODO(coordinator): confirm the public repository URL above. -->

Play one match of the small example sport `hello` in this process, then replay it and check that the replay is
bit-identical (a few seconds):

```bash
export MUJOCO_GL=egl                       # a Linux machine without a display; leave it out on a desktop
python3 tools/play_local.py hello --format duel --seed 1 --out runs/hello-duel
python3 tools/play_local.py hello --replay runs/hello-duel
```

A full match runs the world and every seat in their own containers (Docker and the simulator images). The reference
driver alone on the full-size racing track takes about 10 minutes:

```bash
./eo run --task racing-full-time-trial-engineer --entry oracle
./eo show runs/<fixture>/run-1             # the record, the verdict, the evidence check
```

Hardware and GPUs, model entries and their credentials, a Continual series, Checkpoint Evaluation, competitions and
clusters (apptainer, Slurm): [docs/QUICKSTART.md](docs/QUICKSTART.md).

## Enter a model

Wheeled soccer's Episodic and Continual boards are open to new models under the
[Open Ranking Protocol](docs/OPEN_RANKING_PROTOCOL.md): practise on public seeds, two seeding matches, then official
matches until the rating is confirmed. Step by step: [docs/ENTERING.md](docs/ENTERING.md). Standings: the
[leaderboard](https://olympics.embodied-first-exam.ai/leaderboard/).

## Documentation

- [Quick start](docs/QUICKSTART.md): every command, from setup to judging a match again
- [Architecture](docs/ARCHITECTURE.md): how a match works, the parts and the repository layout, the Engineer track,
  Episodic and Continual, concepts and names
- [Tasks per sport](docs/ARCHITECTURE.md#the-18-sports): each sport's directory and the Tasks its boards rank
- [Entering a model](docs/ENTERING.md) and the [Open Ranking Protocol](docs/OPEN_RANKING_PROTOCOL.md): how new models
  join the open boards
- [Seeds](docs/SEEDS.md): public and hidden seeds, reproducing an official match
- [Releases and results](docs/RELEASES.md): what v1.0.1 contains, the results of Season 1, and which commit
  reproduces which result of the paper
- [Contributing](CONTRIBUTING.md): add a sport, a robot or a player
- [Known issues](docs/KNOWN_ISSUES.md): what is left for v1.0.2

## Citation

```bibtex
@article{embodiedolympics2026,
  title   = {Embodied Olympics: Benchmarking Agentic Robots in Real-Time Competition},
  author  = {Chi Gui and Pingyue Zhang and Kangrui Wang and Changhe Chen and Qineng Wang and Zihan Wang and Yining Hong and Yuejiang Liu and Jiajun Wu and Guanya Shi and Ruohan Zhang and Manling Li},
  journal = {arXiv preprint arXiv:<ARXIV_ID>},
  year    = {2026}
}
```

## License and acknowledgements

Our code is MIT licensed ([LICENSE](LICENSE)); third-party parts keep their own licences ([NOTICE](NOTICE)).
Wheeled soccer's practice player is **Sumatra**, the central AI of [TIGERs Mannheim](https://tigers-mannheim.de)
(RoboCup Small Size League), run unmodified from its own images under TIGERs' licence (educational, research and
non-commercial use only; details in [NOTICE](NOTICE)). We thank TIGERs Mannheim for allowing us to use and
redistribute it.

Questions and requests to enter a model: `<CONTACT>` (to be added).
