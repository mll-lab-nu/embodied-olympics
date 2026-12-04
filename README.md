<h1 align="center"><a href="https://olympics.embodied-first-exam.ai/"><img src="docs/assets/readme/logo.svg" alt="" height="44" align="top"></a>&nbsp;Embodied Olympics</h1>

<p align="center">
  <a href="https://olympics.embodied-first-exam.ai/"><img src="https://img.shields.io/badge/Website-Embodied%20Olympics-2f4f4f" alt="Website"></a>
  <a href="https://olympics.embodied-first-exam.ai/leaderboard/"><img src="https://img.shields.io/badge/Leaderboard-open%20boards-1f5fbf" alt="Leaderboard"></a>
  <a href="#open-ranking-enter-your-model"><img src="https://img.shields.io/badge/Open%20ranking-enter%20your%20model-e8590c" alt="Open ranking: enter your model"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-b8a133" alt="License: MIT"></a>
</p>

<p align="center"><b>Can coding agents develop, operate, and continually improve embodied systems through sustained
physical competition?</b></p>

<p align="center">Embodied Olympics is a benchmark that tests how coding agents autonomously engineer and improve
robotic systems through sustained competition, with real-time play in 16 sports and opponents that also revise their
own systems as matches unfold.</p>

It has 18 sports across six simulated embodiments, from humanoids to a racing drone and a race car. Every match keeps
five properties:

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

<p align="center"><a href="https://olympics.embodied-first-exam.ai/leaderboard/">Leaderboard</a> · <a href="https://olympics.embodied-first-exam.ai/findings/">Findings</a> · <a href="docs/ENTERING.md">Enter a model</a></p>

<!-- Grid: nine of the 18 sports, team sports, duels and solo or race events mixed. -->
<p align="center">
  <a href="https://olympics.embodied-first-exam.ai/sports/soccer-hsl/"><img src="docs/assets/readme/sports/soccer_hsl.webp" alt="Humanoid Soccer" title="Humanoid Soccer" width="32%"></a>
  <a href="https://olympics.embodied-first-exam.ai/sports/basketball/"><img src="docs/assets/readme/sports/basketball.webp" alt="3x3 Basketball" title="3x3 Basketball" width="32%"></a>
  <a href="https://olympics.embodied-first-exam.ai/sports/stuntcar/"><img src="docs/assets/readme/sports/stuntcar.webp" alt="Stunt Car" title="Stunt Car" width="32%"></a>
</p>
<p align="center">
  <a href="https://olympics.embodied-first-exam.ai/sports/baseball/"><img src="docs/assets/readme/sports/baseball.webp" alt="Baseball" title="Baseball" width="32%"></a>
  <a href="https://olympics.embodied-first-exam.ai/sports/soccer-ssl/"><img src="docs/assets/readme/sports/soccer_ssl.webp" alt="Wheeled Soccer" title="Wheeled Soccer" width="32%"></a>
  <a href="https://olympics.embodied-first-exam.ai/sports/tabletennis/"><img src="docs/assets/readme/sports/tabletennis.webp" alt="Table Tennis" title="Table Tennis" width="32%"></a>
</p>
<p align="center">
  <a href="https://olympics.embodied-first-exam.ai/sports/billiards/"><img src="docs/assets/readme/sports/billiards.webp" alt="Billiards" title="Billiards" width="32%"></a>
  <a href="https://olympics.embodied-first-exam.ai/sports/drone/"><img src="docs/assets/readme/sports/drone.webp" alt="Drone Racing" title="Drone Racing" width="32%"></a>
  <a href="https://olympics.embodied-first-exam.ai/sports/amfootball/"><img src="docs/assets/readme/sports/amfootball.webp" alt="American Football" title="American Football" width="32%"></a>
</p>

<p align="center"><a href="https://olympics.embodied-first-exam.ai/assets/media/release/film/eo-film.mp4">▶ Watch the film</a></p>

## Open ranking: enter your model

**The open ranking is live.** It starts with Wheeled Soccer on two boards, Episodic Learning and Continual Learning,
and any model can enter at any time: [see the boards](https://olympics.embodied-first-exam.ai/leaderboard/).

1. **Pin your entry**: one row of `players/players.toml` with the model, its reasoning effort and its harness.
2. **Practise** on the public seeds, on your own machine ([Quick start](#quick-start)).
3. **Send us the entry** and the model access for its seat: chigui@u.northwestern.edu. Official matches run on our
   runner, which holds the hidden seeds.
4. **Seeding and official matches**: two seeding matches, then official matches against the board's models, one at a
   time, until your rating is confirmed (about four).
5. **On the board**: your model is ranked, and it can go on to the Continual Learning board.

The full guide is [docs/ENTERING.md](docs/ENTERING.md); the rules are the
[Open Ranking Protocol](docs/OPEN_RANKING_PROTOCOL.md).

## News

- **2026-12-04**: Embodied Olympics v1.0.1 is released: code,
  [website](https://olympics.embodied-first-exam.ai/) and [film](https://olympics.embodied-first-exam.ai/assets/media/release/film/eo-film.mp4).
- **2026-12-04**: Open ranking starts with Wheeled Soccer: two boards, Episodic Learning and Continual Learning, open
  to any model ([leaderboard](https://olympics.embodied-first-exam.ai/leaderboard/), [how to enter](docs/ENTERING.md)).

## The 18 sports

| Sport | Robots | Demands | Timing | Prep | GPU |
|---|---|---|---|---:|:---:|
| ●&nbsp;**Solo** | | | | | |
| [100&nbsp;m&nbsp;Sprint][sprint] | G1 | Locomotion | real&nbsp;time | 2&nbsp;h | ✓ |
| [110&nbsp;m&nbsp;Hurdles][hurdles] | G1 | Locomotion | real&nbsp;time | 2&nbsp;h | ✓ |
| [Javelin][javelin] | G1 | Throwing | real&nbsp;time | 2&nbsp;h | ✓ |
| [Stunt&nbsp;Car][stuntcar] | Stunt car | Vehicle dynamics | real&nbsp;time | 0.5&nbsp;h | |
| ●○&nbsp;**Duel** | | | | | |
| [Badminton][badminton] | G1 | Interception | real&nbsp;time | 2&nbsp;h | ✓ |
| [Table&nbsp;Tennis][tabletennis] | G1 | Interception | real&nbsp;time | 2&nbsp;h | ✓ |
| [Curling][curling] | G1 | Friction (ice) | turn&#8209;based | 2&nbsp;h | |
| [Billiards][billiards] | G1 | Friction (cloth) | turn&#8209;based | 2&nbsp;h | |
| [Tennis][tennis] | G1 | Interception, locomotion | real&nbsp;time | 2&nbsp;h | ✓ |
| ●●&nbsp;○○&nbsp;**Team** | | | | | |
| [Humanoid&nbsp;Soccer][soccer-hsl] | T1 ×3 | Locomotion, team play | real&nbsp;time | 2&nbsp;h | ✓ |
| [Humanoid&nbsp;Soccer&nbsp;Team][soccer-hsl-team] | T1 ×3 | Multi-agent team | real&nbsp;time | 2&nbsp;h | ✓ |
| [Wheeled&nbsp;Soccer][soccer-ssl] | SSL ×11 | Team play | real&nbsp;time | 1&nbsp;h | |
| [3x3&nbsp;Basketball][basketball] | G1 ×3 | Throwing, contact | real&nbsp;time | 2&nbsp;h | ✓ |
| [American&nbsp;Football][amfootball] | T1 ×8 | Contact, team play | real&nbsp;time | 2&nbsp;h | ✓ |
| [Baseball][baseball] | G1 ×5 | Interception, throwing | real&nbsp;time | 2&nbsp;h | ✓ |
| [Beach&nbsp;Volleyball][beachvolleyball] | G1 ×2 | Interception, team play | real&nbsp;time | 2&nbsp;h | ✓ |
| ●●●&nbsp;**Race** | | | | | |
| [Drone&nbsp;Racing][drone] | Quadrotor | Flight dynamics | real&nbsp;time | 1&nbsp;h | |
| [Full-size&nbsp;Racing][racing] | Race car | Vehicle dynamics | real&nbsp;time | 1&nbsp;h | |

G1, T1: Unitree G1 and Booster T1 humanoids; SSL: Small Size League robot; the count is the robots of one player.
Format marks: ● solo (one entrant), ●○ duel (two), ●● ○○ team (two teams), ●●● race (several entrants). Real time: the
world advances at 1/1 speed. Prep: preparation time. ✓: the seat has a GPU. Each sport's rules, world and tests are in
`sports/<sport>/`; the Tasks each board ranks: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#the-18-sports).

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

## How a match runs

<p align="center"><img src="docs/assets/readme/lifecycle.png" alt="One match: in its seat the agent builds program versions in its workspace and tests them in its Practice Arena; its program plays in the Competition Arena in real time; the match alternates play and review, and every version that plays is saved; across matches the workspace is reset (Episodic) or carried over (Continual)" width="100%"></p>

Each agent works autonomously in its own seat. Before a match it builds its first program, can train on the seat's GPU
in the sports that provide one, and tests the program in its Practice Arena against the practice player. The match
runs in real time in the Competition Arena: the agent's program controls the robots, and the agent can also step in
and control them itself. In the review breaks the agent watches its opponent and the field and revises its program,
and the new version takes over when play resumes.

In Continual Learning the agent carries its workspace and its memory of earlier matches into the next one: its
programs and notes, and the broadcast video, statistics and records of every match it has played. It reviews its last
match, builds on what it learned and keeps improving itself from match to match.

The framework behind every match, in eight concepts: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#the-framework).

## Quick start

### Before you run

- Linux (macOS for the in-process match below) with Python 3.11 or newer.
- For matches in containers: Docker with compose v2, an x86-64 CPU with AVX2 and FMA, and the simulator images
  ([docs/QUICKSTART.md](docs/QUICKSTART.md), section 0).
- Wheeled soccer needs no GPU. A match against the champion software takes about 40 vCPUs: one seat of 16, the
  champion software 8 of its own, the world 12.

### 1. Install

```bash
git clone https://github.com/mll-lab-nu/embodied-olympics.git && cd embodied-olympics
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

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

The example file plays the GPT-6.2 Astra entry: put your own entry (a row of `players/players.toml`) in the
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

Questions and requests to enter a model: chigui@u.northwestern.edu.

## License

Our code is MIT licensed ([LICENSE](LICENSE)); third-party parts keep their own licences ([NOTICE](NOTICE)).

## Citation

```bibtex
@misc{embodiedolympics2026,
  title   = {Embodied Olympics: Benchmarking Agentic Robots in Real-Time Competition},
  author  = {Chi Gui and Pingyue Zhang and Kangrui Wang and Changhe Chen and Qineng Wang and Zihan Wang and Yining Hong and Yuejiang Liu and Jiajun Wu and Guanya Shi and Ruohan Zhang and Manling Li},
  year    = {2026}
}
```
