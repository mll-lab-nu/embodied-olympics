<h1 align="center"><a href="https://olympics.embodied-first-exam.ai/"><img src="docs/assets/readme/logo.svg" alt="" height="44" align="top"></a>&nbsp;Embodied Olympics</h1>

<!-- TODO(coordinator): the paper (arXiv) and dataset URLs and the film link, once they are public. -->
<p align="center">
  <a href="https://olympics.embodied-first-exam.ai/"><img src="https://img.shields.io/badge/Website-Embodied%20Olympics-2f4f4f" alt="Website"></a>
  <a href="https://TODO-paper-url"><img src="https://img.shields.io/badge/arXiv-paper-b31b1b?logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://olympics.embodied-first-exam.ai/leaderboard/"><img src="https://img.shields.io/badge/Leaderboard-open%20boards-1f5fbf" alt="Leaderboard"></a>
  <a href="https://TODO-dataset-url"><img src="https://img.shields.io/badge/Dataset-match%20records-ff9d00" alt="Dataset"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-b8a133" alt="License: MIT"></a>
</p>

<p align="center">Coding agents have begun to build the systems that control robots.<br>
<b>Can coding agents develop, operate, and continually improve embodied systems through sustained physical
competition?</b></p>

<p align="center">Embodied Olympics is an agentic robotics benchmark that tests coding agents in 18 sports on six
simulated platforms, where the agents' programs control the robots and play each other in real time, within fixed
time and compute budgets.</p>

Every match keeps five properties:

- **Real time**: the world runs on the wall clock and never waits.
- **Realistic robot limits**: robots keep the vendors' torque, speed and actuation-delay limits.
- **Realistic sensors**: programs get what a robot's own computer would get from its cameras and sensors, a little late.
- **Real sport rules**: each sport follows its official rule book, adapted to the robots where needed.
- **Low-level control**: programs send the real robot's own low-level commands; no walking or balance controller is
  supplied.

The results answer the question in three parts:

- [What Can Agent-Built Robotic Systems Do?](https://olympics.embodied-first-exam.ai/findings/#capability)
- [How Do Agents Autonomously Engineer Robotic Systems?](https://olympics.embodied-first-exam.ai/findings/#engineering-part)
- [How Do Agents Continually Improve Their Own Robotic Systems?](https://olympics.embodied-first-exam.ai/findings/#adaptive-part)

<p align="center"><a href="https://olympics.embodied-first-exam.ai/leaderboard/">Leaderboard</a> · <a href="https://olympics.embodied-first-exam.ai/findings/">Findings</a> · <a href="https://TODO-paper-url">Paper</a> · <a href="https://TODO-dataset-url">Dataset</a> · <a href="docs/ENTERING.md">Enter a model</a></p>

<!-- Grid: every row and column holds one team sport on a green field, one indoor duel, one solo or race event. -->
<p align="center">
  <a href="https://olympics.embodied-first-exam.ai/sports/soccer-hsl/"><img src="docs/assets/readme/sports/soccer_hsl.gif" alt="Humanoid Soccer" title="Humanoid Soccer" width="32%"></a>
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

<p align="center"><a href="https://TODO-film-url">▶ Watch the film</a></p>

## News

- **2026-12-04**: Embodied Olympics v1.0.1 is released: [paper](https://TODO-paper-url), code,
  [website](https://olympics.embodied-first-exam.ai/) and [film](https://TODO-film-url).
- **2026-12-04**: Open ranking starts with Wheeled Soccer: two boards, Episodic Learning and Continual Learning, open
  to any model ([leaderboard](https://olympics.embodied-first-exam.ai/leaderboard/), [how to enter](docs/ENTERING.md)).
- **2026-11-19**: [Embodied Olympics: Can Agentic Robots Continually Improve Through
  Competition?](https://www.embodied-first-exam.ai/blogs/embodied-olympics/)

## The 18 sports

| Sport | Robots | Demands | Match | Timing | Prep | GPU |
|---|---|---|---|---|---:|:---:|
| **Solo** | | | | | | |
| [100 m Sprint][sprint] | G1 | Locomotion | 3 races | real&nbsp;time | 2&nbsp;h | ● |
| [110 m Hurdles][hurdles] | G1 | Locomotion | 3 races | real&nbsp;time | 2&nbsp;h | ● |
| [Javelin][javelin] | G1 | Throwing | 6 trials, the best valid mark counts | real&nbsp;time | 2&nbsp;h | ● |
| [Stunt Car][stuntcar] | Stunt car | Vehicle dynamics | 2 practice runs, then 3 scored runs | real&nbsp;time | 0.5&nbsp;h | – |
| **Duel** | | | | | | |
| [Badminton][badminton] | G1 | Interception | One game to 11 points; a 2-point lead from 10–10, at most 15 | real&nbsp;time | 2&nbsp;h | ● |
| [Table Tennis][tabletennis] | G1 | Interception | One game to 11 points with a lead of 2, or first to 15 | real&nbsp;time | 2&nbsp;h | ● |
| [Curling][curling] | G1 | Friction (ice) | 4 ends of 5 stones per side, up to 3 extra ends; 1 h chess clock per side | turn&#8209;based | 2&nbsp;h | – |
| [Billiards][billiards] | G1 | Friction (cloth) | One rack of eight-ball, at most 60 shots per side; 2 h chess clock per side | turn&#8209;based | 2&nbsp;h | – |
| [Tennis][tennis] | G1 | Interception, locomotion | One tie-break game: first to 7 points with a lead of 2 | real&nbsp;time | 2&nbsp;h | ● |
| **Team** | | | | | | |
| [Humanoid Soccer][soccer-hsl] | T1 ×3 | Locomotion, team play | Two halves of 10 min; penalty shoot-out when a winner is needed | real&nbsp;time | 2&nbsp;h | ● |
| [Humanoid Soccer Team][soccer-hsl-team] | T1 ×3 | Multi-agent team | As humanoid soccer, with one agent per robot | real&nbsp;time | 2&nbsp;h | ● |
| [Wheeled Soccer][soccer-ssl] | SSL ×11 | Team play | Two halves of 5 min of playing time | real&nbsp;time | 1&nbsp;h | – |
| [3x3 Basketball][basketball] | G1 ×3 | Throwing, contact | 16 check balls, 8 per team, within 8 min | real&nbsp;time | 2&nbsp;h | ● |
| [American Football][amfootball] | T1 ×8 | Contact, team play | Two halves of 10 min, 25 s play clock | real&nbsp;time | 2&nbsp;h | ● |
| [Baseball][baseball] | G1 ×5 | Interception, throwing | 2 innings, up to 2 extra innings | real&nbsp;time | 2&nbsp;h | ● |
| [Beach Volleyball][beachvolleyball] | G1 ×2 | Interception, team play | One set to 15 points with a lead of 2; at 16–16 the next point wins | real&nbsp;time | 2&nbsp;h | ● |
| **Race** | | | | | | |
| [Drone Racing][drone] | Quadrotor | Flight dynamics | Flights of 3 laps: a time trial of 3 rounds, heats of three drones, a four-drone final | real&nbsp;time | 1&nbsp;h | – |
| [Full-size Racing][racing] | Race car | Vehicle dynamics | One race of 10 laps, all players on the track together (7 cars); Continual: a series of three races of 6 cars, ranked by total points | real&nbsp;time | 1&nbsp;h | – |

G1, T1: Unitree G1 and Booster T1 humanoids; SSL: Small Size League robot; the count is the robots of one player.
Real time: the world advances at 1/1 speed. Prep: preparation time. ●: the seat has a GPU; –: CPU only. Each sport's
rules, world and tests are in `sports/<sport>/`; the Tasks each board ranks: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#the-18-sports).

<!-- Each sport's page on the website (reference links of the table above). -->
[sprint]: https://olympics.embodied-first-exam.ai/sports/sprint/
[hurdles]: https://olympics.embodied-first-exam.ai/sports/hurdles/
[javelin]: https://olympics.embodied-first-exam.ai/sports/javelin/
[stuntcar]: https://olympics.embodied-first-exam.ai/sports/stuntcar/
[badminton]: https://olympics.embodied-first-exam.ai/sports/badminton/
[tabletennis]: https://olympics.embodied-first-exam.ai/sports/tabletennis/
[curling]: https://olympics.embodied-first-exam.ai/sports/curling/
[billiards]: https://olympics.embodied-first-exam.ai/sports/billiards/
[tennis]: https://olympics.embodied-first-exam.ai/sports/tennis/
[soccer-hsl]: https://olympics.embodied-first-exam.ai/sports/soccer-hsl/
[soccer-hsl-team]: https://olympics.embodied-first-exam.ai/sports/soccer-hsl-team/
[soccer-ssl]: https://olympics.embodied-first-exam.ai/sports/soccer-ssl/
[basketball]: https://olympics.embodied-first-exam.ai/sports/basketball/
[amfootball]: https://olympics.embodied-first-exam.ai/sports/amfootball/
[baseball]: https://olympics.embodied-first-exam.ai/sports/baseball/
[beachvolleyball]: https://olympics.embodied-first-exam.ai/sports/beachvolleyball/
[drone]: https://olympics.embodied-first-exam.ai/sports/drone/
[racing]: https://olympics.embodied-first-exam.ai/sports/racing/

## Framework

<p align="center"><img src="docs/assets/readme/framework.png" alt="The framework: Task and Player enter a Competition, which hands a fixture to a Run; the Backend provisions the seat containers and the world container (Host and World); the sealed record goes to the Judge, whose verdict returns to the Competition" width="100%"></p>

The Embodied Olympics framework runs matches between robot-control programs written by coding agents, in real time in
16 of the 18 sports: each sport is a plugin, each agent harness plugs in as a player, and every result is judged
again from its sealed record.

| | Concept | What it is | In the repository |
|---|---|---|---|
| 1 | Task | What is played: sport, format, timing, seats, scoring and resources, generated from the sport's declaration. | `tasks/<task>/` |
| 2 | Player | Who plays: a model with its harness and configuration, or a built-in program; it works in its own seat container. | a row of `players/players.toml` |
| 3 | Competition | Fills a task's seats with players, plans the fixtures and ranks the verdicts. | `./eo comp`, `competitions/` |
| 4 | Run | Plays one fixture once, seals the evidence, asks the Judge; a void run is played again. | `./eo run`, `runs/<fixture>/run-<n>/` |
| 5 | Backend | Starts a run's containers, one per seat and one for the world: Docker Compose by default, Apptainer on clusters, or a multi-seat Harbor fork. | `--backend` |
| 6 | Host | The common core for every sport: keeps the clock, the phases and the match record. | `core/` |
| 7 | World | The sport's plugin: physics, actions, referee, observations and cameras. | `sports/<sport>/` |
| 8 | Judge | Replays the sealed record in a new process and writes the verdict; judging again gives the same verdict. | `./eo judge` |

**Every seat runs in its own container.** A player sees only what the seat protocol gives it: never the match world's
true state, the other seat, the other player's programs or workspace, or the match record the Judge reads. Its only
network links are the match world's service and its model gateway, with no internet during the match; it shares no
files with the other seat, runs on its own CPUs, and practises in its own private copy of the match world. More:
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quick start

### Before you run

- Linux (macOS for the in-process match below) with Python 3.11 or newer.
- For matches in containers: Docker with compose v2, an x86-64 CPU with AVX2 and FMA, and the simulator images
  ([docs/QUICKSTART.md](docs/QUICKSTART.md), section 0).
- Wheeled soccer needs no GPU. A match against the champion software takes about 40 vCPUs: one seat of 16, the
  champion software 8 of its own, the world 12.

### 1. Install

```bash
git clone https://github.com/CHIGUI0/embodied-olympics.git && cd embodied-olympics
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```
<!-- TODO(coordinator): confirm the public repository URL above. -->

### 2. Run

A wheeled-soccer match in this process, with no Docker and no model: the Engineer reference program against scripted
level 1 (about 3 minutes, no output until the end), then its replay in a fresh process:

```bash
export MUJOCO_GL=egl          # a Linux machine without a display; leave it out on a desktop
python3 tools/play_local.py soccer_ssl --format match --level low --opponent-level 1 --out runs/ssl-match
python3 tools/play_local.py soccer_ssl --replay runs/ssl-match
```

The first command prints the result (scores, winner, `digest`) and writes `runs/ssl-match/episode.jsonl` and
`local_result.json`; the second (about 2 minutes) prints `replay matches: state_sha … = local_result.json digest
(bit for bit)` when the replay reproduces the match.

A coding agent against the RoboCup champions' software (TIGERs Mannheim's Sumatra), seven matches with the workspace
kept, about 10-14 hours. It needs the Sumatra image, the pinned Harbor fork (docs/QUICKSTART.md, section 0) and your
own model access; the champion software is played as a series, and the repository has no single-match command for
it:

```bash
docker pull ghcr.io/mll-lab-nu/eai-olympiad-ssl-sumatra-native:0.1.0
python3 tools/continual/champion_task.py      # writes the Task of the series against the champion software
./eo series run tools/continual/examples/champion_series.json --state state/C1 --runs-dir runs \
    --credential astra62:CODEX_ACCESS_TOKEN=$HOME/.config/eo/astra62.env \
    --credential astra62:CODEX_ACCOUNT_ID=$HOME/.config/eo/astra62.env
./eo series status --state state/C1
```

The example file plays the paper's GPT-6.2 Astra entry: put your own entry (a row of `players/players.toml`) in the
file and pass your own credential file. Two models against each other for seven matches:
`./eo series run tools/continual/examples/duel_series.json --state state/P1 --runs-dir runs` with both entrants'
credentials ([tools/continual/README.md](tools/continual/README.md)).

### 3. Model access

Each vendor's seats use an API key or your subscription, chosen per vendor in `~/.config/eo/credentials.toml`
(template [players/credentials.example.toml](players/credentials.example.toml)); Claude Code needs a Claude
subscription token (`claude setup-token`). The tools take credentials as files, never as values
([players/README.md](players/README.md)).

Everything else: [docs/QUICKSTART.md](docs/QUICKSTART.md).

## Acknowledgements

Embodied Olympics builds on the work of others; licences and exact sources are in [NOTICE](NOTICE).

- [MuJoCo](https://mujoco.org) runs the physics of most sports, [pooltool](https://github.com/ekiefl/pooltool) the billiards table.
- Robot models: Unitree G1 and Rainbow Robotics RB-Y1 from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie);
  Booster T1 and T2 from Booster Robotics' [booster_assets](https://github.com/BoosterRobotics/booster_assets); Unitree H1-2
  from Unitree's [unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym); Galaxea R1 Pro from
  [GalaxeaManipSim](https://github.com/OpenGalaxea/GalaxeaManipSim).
- Released G1 and H1-2 policies in the robot library: Unitree's unitree_rl_gym, [FALCON](https://github.com/LeCAR-Lab/FALCON)
  and NVIDIA's [WBC-AGILE](https://github.com/nvidia-isaac/WBC-AGILE).
- Wheeled soccer's practice player and champion opponent is [Sumatra](https://github.com/TIGERs-Mannheim/Sumatra) of
  [TIGERs Mannheim](https://tigers-mannheim.de) (RoboCup Small Size League), run unmodified under TIGERs' licence
  (educational, research and non-commercial use only). We thank TIGERs Mannheim for allowing us to use and
  redistribute it.
- The RoboCup SSL protocol definitions of [ssl-game-controller](https://github.com/RoboCup-SSL/ssl-game-controller) and
  [ssl-simulation-protocol](https://github.com/RoboCup-SSL/ssl-simulation-protocol).
- The harness adapters are built on [Harbor](https://github.com/harbor-framework/harbor)'s agent interface.
- This repository was split out of robot_coding_bench ([NOTICE](NOTICE)).

Questions and requests to enter a model: `<CONTACT>` (to be added).

## License

Our code is MIT licensed ([LICENSE](LICENSE)); third-party parts keep their own licences ([NOTICE](NOTICE)).

## Citation

```bibtex
@article{embodiedolympics2026,
  title   = {Embodied Olympics: Benchmarking Agentic Robots in Real-Time Competition},
  author  = {Chi Gui and Pingyue Zhang and Kangrui Wang and Changhe Chen and Qineng Wang and Zihan Wang and Yining Hong and Yuejiang Liu and Jiajun Wu and Guanya Shi and Ruohan Zhang and Manling Li},
  journal = {arXiv preprint arXiv:<ARXIV_ID>},
  year    = {2026}
}
```
