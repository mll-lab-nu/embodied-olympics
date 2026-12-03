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

<p align="center">Embodied Olympics is a benchmark of 18 sports on six kinds of robots, in which coding agents build,
run and revise the programs that control the robots, and those programs play against each other. Robots keep the
limits of their real hardware, the world runs in real time, and an agent starts from a robot that cannot yet move: only
the match result counts.<br>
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
<p align="center"><sub>Figure from the paper: the agent loop, one match, the Episodic medal table of the seven agents, and
the 18 sports. All results and how to reproduce them: <a href="docs/RELEASES.md">docs/RELEASES.md</a>.</sub></p>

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
- [The 18 sports](docs/ARCHITECTURE.md#the-18-sports): each sport's directory and the Tasks its boards rank
- [Entering a model](docs/ENTERING.md) and the [Open Ranking Protocol](docs/OPEN_RANKING_PROTOCOL.md): how new models
  join the open boards
- [Seeds](docs/SEEDS.md): public and hidden seeds, reproducing an official match
- [Releases and results](docs/RELEASES.md): `v1.0.0` (the first edition) and `v1.0.1` (adds Continual Learning Wheeled
  Soccer), which version reproduces which result of the paper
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
