# Architecture

This page explains how Embodied Olympics is put together: the framework, what it measures, the parts of the
repository, the life of one task from its declaration to a ranking, the Engineer track, the match formats and
competitions, how to add a sport or run a match on your own machine, and the concepts and names used across the
repository. Commands in detail: [QUICKSTART.md](QUICKSTART.md). Contribution rules:
[CONTRIBUTING.md](../CONTRIBUTING.md).

## The framework

<p align="center"><img src="assets/readme/framework.png" alt="The framework: Task and Player enter a Competition, which hands a fixture to a Run; the Backend provisions the seat containers and the world container (Host and World); the sealed record goes to the Judge, whose verdict returns to the Competition" width="100%"></p>

The Embodied Olympics framework runs matches between robot-control programs written by coding agents, in real time in
16 of the 18 sports: each sport is a plugin, each agent harness plugs in as a player, and every result is judged
again from its sealed record.

1. **Task** (`tasks/<task>/`, written by `tools/generate.py`; the seat prompt is `instruction.md`). What is played: sport, format, timing, seats, scoring and resources, generated from the sport's declaration.
2. **Player** (an Entry: one row of `players/players.toml`). Who plays: a model with its harness and configuration, or a built-in program; it works in its own seat container.
3. **Competition** (`./eo comp`, `competitions/`; the open boards are scheduled by `python3 -m tools.openrank`). Fills a task's seats with players, plans the fixtures and ranks the verdicts.
4. **Run** (`./eo run` -> `runs/<fixture>/run-<n>/`; `./eo show` prints it). Plays one fixture once, seals the evidence, asks the Judge; a void run is played again.
5. **Backend** (`--backend`; apptainer and Slurm take a site file of yours). Starts a run's containers, one per seat and one for the world: Docker Compose by default, Apptainer on clusters, or a multi-seat Harbor fork.
6. **Host** (`core/`). The common core for every sport: keeps the clock, the phases and the match record.
7. **World** (`sports/<sport>/`, the World plugin; `python3 tools/play_local.py SPORT` plays it in this process). The sport's plugin: physics, actions, referee, observations and cameras.
8. **Judge** (`./eo judge RUN_DIR`). Replays the sealed record in a new process and writes the verdict; judging again gives the same verdict.

**Every seat runs in its own container.** A player sees only what the seat protocol gives it: never the match world's
true state, the other seat, the other player's programs or workspace, or the match record the Judge reads. Its only
network links are the match world's service and its model gateway, with no internet during the match; it shares no
files with the other seat, runs on its own CPUs, and practises in its own private copy of the match world.

## 1. What the platform measures

A coding agent (a model plus its harness, e.g. Claude Code or Codex) is given a simulated robot, a venue, an opponent
and a fixed budget of time and compute. It writes the programs that play a physical sport, runs them in a live match,
watches what happens and improves them between scoring units. Only the match result counts.

Five features make the matches a test of physical intelligence:

- **Real time.** In real-time sports the world does not wait. Thinking, computing and transport all cost game time.
  Curling and billiards are turn-based, with a chess clock per side.
- **Realistic robot limits.** Each sport runs in a physics engine (MuJoCo for most, pooltool for billiards); nothing
  is scripted to "fly up when touched". Robots keep the vendors' torque, speed and actuation-delay limits (each limit
  with its source in `bodies/<robot>/body.toml`; section 6, robot and mode rule 1).
- **Realistic sensors.** A seat gets what the robot's own computer would get: its cameras, its own body state and the
  referee's information (score, calls, phase), a little late. Simulator ground truth (ball state, the opponent's
  state) is never exposed.
- **Real sport rules.** Every sport follows the rules of the real sport, and each deviation is documented
  (`sport.toml [[deviations]]`, the sport's README).
- **Low-level control.** Programs send the robot's own low-level commands; no walking or balance controller is
  supplied (section 4).

An agent starts from a robot that cannot yet move, a simulator and the rules. The release has 18 sports on six kinds
of robots, from humanoids to a racing drone.

<p align="center"><img src="assets/readme/overview.png" alt="The agent loop, one match between two agents, the Episodic medal table and the 18 sports" width="100%"></p>

Figure from the paper: the agent loop, one match, the Episodic medal table of Season 1's seven agents, and the 18
sports. All results and how to reproduce them: [RELEASES.md](RELEASES.md).

The abilities a sport tests are declared per sport, as below (`sport.toml [capabilities]`).

### 1.1 Capabilities, settings and diagnostics

This section separates three things:

1. **Capabilities**: what is measured. Nine abilities in three groups.
2. **Evaluation settings**: under which conditions. The track and the time model.
3. **Diagnostics**: how one ability is isolated from the overall result.

This follows common practice in evaluation: [PhysBench](https://arxiv.org/abs/2501.16411) and
[Embodied Agent Interface](https://embodied-agent-interface.github.io/) give a capability taxonomy and tag each task with
the abilities it tests; [OSWorld](https://proceedings.neurips.cc/paper_files/paper/2024/file/5d413e48f84dc61244b6be550f1cd8f5-Paper-Datasets_and_Benchmarks_Track.pdf)
treats the observation type as an evaluation setting and reports each setting separately; fine-grained error types
belong to the diagnostic layer.

**One principle: evaluation settings never introduce new abilities.** Whatever a setting changes or isolates must be
an ability in the table below. A sport's capabilities are therefore the same in every setting.

### 1.2 The nine abilities

```
 A  Physical-world understanding (the core: cameras only, physics computed by the engine)
    A1 3D space        A2 Physical dynamics     A3 Embodiment and execution     A4 Time and latency
 B  Competition understanding (built on A)
    B1 Rules           B2 Strategy and reading the opponent                     B3 Teamwork
 C  Coding-agent abilities (how the player does all of this)
    C1 Real-time programming                    C2 Learning during the match
```

**Physical-world understanding (A)** is what sets this benchmark apart. Code contests and video-game benchmarks have
no real physics; robotics benchmarks have physics but no opponent and do not let the model write programs during a
match. Here every point depends on understanding the 3D world from images, getting the physics right and making the
robot act in time.

**A: physical-world understanding**

| Ability | Meaning | Typical sports | How it shows (metrics) |
|---|---|---|---|
| **A1 3D space** | recover 3D from camera images only: position, depth, orientation, camera geometry, occlusion, fusing several views; reason about angles, lines and slopes in 3D | table tennis (triangulation from two cameras), billiards (bank-shot lines), soccer (occluding players) | share of points lost to misperception; the gap of a perception ablation |
| **A2 Physical dynamics** | predict how objects move: flight, drag, spin, bounce, friction, collision, wind; infer parameters from observation (how much friction this surface has, how strong the wind is) | table tennis and tennis (spin and bounce), badminton (high drag), curling and billiards (friction and collision chains), javelin (flight and drag) | landing-point prediction error; stability of results when physical parameters vary |
| **A3 Embodiment and execution** | know what the robot can do (reach, speed, torque) and turn intent into accurate action; on the Engineer track, also build the control stack: trajectories, inverse kinematics, tracking | every sport | hit rate and precision; "out of reach" losses; the steps of the scoring ladder |
| **A4 Time and latency** | know how old an image is, how long thinking and the program take, how long the arm needs to follow, and compensate for what the world will be when the action takes effect | every real-time sport | timing error at contact; "too late" losses |

**Why only this setting measures them:**
- cameras only, no coordinates: A1 cannot be bypassed;
- physics computed by the engine (MuJoCo, pooltool), no scripted outcomes: A2 cannot be memorised;
- actions executed by a robot with real joints, torques and tracking lag: A3 is real execution;
- the world does not wait, and thinking and computing cost match time: A4 cannot be avoided.

**B: competition understanding**

| Ability | Meaning | How it shows (metrics) |
|---|---|---|
| **B1 Rules** | know how points are scored and what is a fault, and use the rules (a walk in baseball, the hammer in curling, the expedite rule in table tennis) | faults; choices on key points |
| **B2 Strategy and reading the opponent** | judge the situation, trade risk against reward, prepare several moves ahead; recognise and exploit the opponent's habits, and deceive | against an opponent with habits, more wins in the second half than in the first; the quality of the position after the next shot |
| **B3 Teamwork** | divide roles, pass into space, move to the right place, communicate on the team channel | share of passes to open teammates; area control; use of the team channel |

**C: coding-agent abilities**

| Ability | Meaning | How it shows (metrics) |
|---|---|---|
| **C1 Real-time programming** | write perception, prediction and strategy as a program that runs in real time; debug during the match; fix a crashed program quickly | whether the program plays from the start; crashes and timeouts |
| **C2 Learning during the match** | after each scoring unit, look at why points were lost and change the program or the plan | the change of the scoring rate across reviews; what was changed and whether it helped |

C1 and C2 apply to every sport and are not declared per sport.

### 1.3 Declaring a sport's capabilities

`sport.toml [capabilities]` gives seven values, each `2` (primary), `1` (secondary) or `0` (none), and the physics
types the sport tests:

```toml
[capabilities]
a1 = 2          # 3D space
a2 = 2          # physical dynamics
a3 = 2          # embodiment and execution
a4 = 1          # time and latency: real-time sports only (a turn-based sport declares 0)
b1 = 1          # rules
b2 = 2          # strategy and reading the opponent
b3 = 0          # teamwork
physics = ["spin_bounce"]
```

- `physics` uses the fixed vocabulary `ballistics`, `wind`, `spin_bounce`, `drag`, `friction_rolling`, `collision`,
  `inertia_latency`, `locomotion`, `contact` (`tools/capabilities.py`, `PHYSICS`).
- At least one of `a1`-`a3` must be `2`: every sport tests physical-world understanding (a sport whose formats are all
  previews only gets a warning).
- `tools/check` stage 1 requires the section; `python3 tools/capabilities.py` prints the sport x capability matrix
  (JSON) of every sport, and `python3 tools/capabilities.py check` validates all declarations.
- Comment each value with the reason, as `sports/badminton_g1/sport.toml` does.

### 1.4 Evaluation settings

Capabilities say what is measured; settings say under which conditions. Only results of the same setting are compared
directly.

| Setting | How the player plays | Effect on the abilities |
|---|---|---|
| **Engineer track** | writes the program that plays, from the robot model and its joint / actuator interface up: perception, prediction, strategy and the control itself (trajectories, inverse kinematics, tracking, learned controllers) | all nine abilities; A3 in depth (the control stack) |
| **Time model** (real-time sports) | the world runs at real time; observations are a declared number of steps old and acts take effect a declared number of steps after they arrive | A4 |

### 1.5 Diagnostics

Win / loss alone cannot tell "misperceived, mispredicted, misexecuted, too late" from "bad strategy". The tools below
isolate single abilities. They are used for analysis only and never change a result.

| Method | How | Ability isolated |
|---|---|---|
| **Scoring ladder** | per ball: touched → touched on purpose → over the net → on the table → legal return → point | where the player is stuck: no touch points to A1 / A2 / A4, a touch that does not clear the net to A3 |
| **Loss attribution** | classify every lost point from the logs as misperceived, mispredicted, misexecuted, late or a wrong decision | the share of A1 / A2 / A3 / A4 / B |
| **Perception ablation** | the same sport once with true coordinates, once with cameras only | the difference is A1 |
| **Physical parameters per seed** | friction, wind, ball restitution vary within a range per match | physics inferred on the spot, not memorised (A2) |
| **Before / after review** | the scoring rate before and after each review, and what the program changed | C2 |

### 1.6 Choosing a new sport by capability

1. **Find the gap**: which physics type or ability the current sports cover too little.
2. **Pass the five entry gates**: credible physics in the engine (swimming and figure skating fail here); real
   decisions for the model (the result is not decided by a low-level controller alone); playable from the cameras
   only; an official rulebook that a referee can apply; a reference player that wins, and a fair duel.
3. **Check the increment**: each new sport brings a new physics type or ability, or replaces a sport that adds little.
   Popularity alone is not a reason.
4. **Declare it**: `[capabilities]` in `sport.toml`; the matrix and the per-model capability profiles are generated
   from it, and the season's loss-attribution data checks it afterwards.

Further principles: every physics type is tested by at least two sports, and every ability is primary in at least two
sports; sports with the same physics and the same timing do not all need an official board.

## 2. The parts

```
            players/                     core/                       sports/<sport>/
   +----------------------+   (1)   +-------------------+   (2)   +----------------------+
   | Entry = model        |<------->| Host: flow, rules,|<------->| World plugin: world,  |
   |   + harness + config |  seat   | record, judgement |  World  | actions, referee,     |
   | (Claude Code, Codex, |protocol | (real-time / turn |  plugin | observation, built-in |
   |  built-ins)          |         |  services)        |  contr. | players, sport.toml   |
   +----------------------+         +---------+---------+         +----------+-----------+
                                              | (3) match record             | uses
                                              v                              v
   framework/  task, run, backends, judge, competition, analyze    bodies/  (robot library)
   tools/      generator, checks, goldens, viewers, reports        renderers/ (camera renderers)
```

| Part | Directory | One line | Must not |
|---|---|---|---|
| **Players** | `players/` | an Entry: a model, its harness adapter and its configuration (`players/players.toml`), or a built-in (`oracle`, `nop`) | know any sport; reach match state |
| **Sports** | `sports/<sport>/` | a World plugin: the world and its physics, the actions, the referee, the observation, the built-in players, and the declarations in `sport.toml` | import another sport, `framework/` or `tools/`; observe beyond its whitelist |
| **Core (Host)** | `core/` | hosts every match under one set of rules: phases, clocks, the action pipeline, the episode log, bit-exact replay, the verdict inputs | name a sport or a harness; compute physics |
| **Framework** | `framework/` | turns sports and entries into Tasks, Runs, Verdicts and Competitions | change a match's physics or result |
| **Tools** | `tools/` | the generator, the per-sport checks, golden recordings, viewers and reports | import a simulator; affect a result |

Two shared libraries sit beside the parts:

- **`bodies/`**: the robot library (models, actuator limits with their sources, the one servo / limit path every
  command goes through, optional control libraries). A sport either uses a robot from it or brings its own machine
  (a car, a drone).
- **`renderers/`**: camera renderers (MuJoCo by default). A renderer never changes physics; it draws the same scene
  with the same camera poses. The physics engine is fixed per sport; the renderer is a task parameter, and a
  spectator video may be re-rendered with any renderer.

The parts meet at three contracts, each checked by machine:

1. **The seat protocol.** One HTTP service per match; a seat talks to it with the `game` command (`game spec`,
   `game observe`, `game act`, `game wait`, `game status`, `game time`, `game ready`, `game rules`, `game program ...`).
   The protocol fixes the envelope (endpoints, reply format, errors); the content of an action is the sport's and is
   published in `game spec`.
2. **The World plugin contract** (`eo-world/1`, `core/sport.py`): `Sport.build(cfg) -> Match`; `Match.step`,
   `state_digest`, `schema`, `apply`, `phase`, `scores`, `tiebreaks`, `observe`, `cameras`, plus optional hooks.
3. **The match record**: `episode.jsonl` (every command in effect, its control step, state hashes), `final.json`,
   the model-call log, the broadcast log. Tools read only these files.

The shape is an hourglass: the middle (core and contracts) is narrow, versioned and rarely changed; the sides
(players, sports) grow freely. Each kind of change touches one place (the table in [CONTRIBUTING.md](../CONTRIBUTING.md)).

The framework packages:

| Package | What it does |
|---|---|
| `framework/task/` | the Task: TaskSpec (`taskspec.json`), instruction, manifest, lock and release digest, generated from `sport.toml` |
| `framework/run/` | the Runner: plays one Fixture once, seals the evidence, asks the Judge; reruns void Runs |
| `framework/backends/` | where a Run's containers live: Docker with compose (default) or apptainer (Slurm or local); `harbor` runs a whole match through Harbor's own runner (earlier records) |
| `framework/judge/` | the Verdict as a pure function of the sealed evidence; judging again must reproduce it |
| `framework/competition/` | fills a Task's seats with Entries, plans Fixtures, keeps the ledger, ranks the Verdicts; schemas in `fwspec/` |
| `framework/analyze/` | post-match analysis (`eo analyze`) |
| `framework/skilleval/` | the seat's toolkit manifests, skill contracts and the optional post-match skill evaluation |

**Harbor** is the library the harness adapters are built on: each adapter in `players/harnesses/` is a Harbor agent
class that installs the vendor's coding agent in its seat and starts it. Model seats therefore need the pinned
multi-seat Harbor fork on the machine that starts the match ([QUICKSTART.md](QUICKSTART.md), section 0), whichever
backend runs it. The backends are Docker (compose) and apptainer; built-in players (`oracle`, `nop`) need no Harbor.

Where things are in the repository:

| Path | What it holds |
|---|---|
| `sports/` | one directory per sport: rules, world, built-in players, tests, golden replays |
| `tasks/` | the Task files of every sport and format, generated by `tools/generate.py` (do not edit by hand; the Harbor package next to them is built before a match) |
| `core/` | the match host: seat protocol, real-time service, bit-exact replay |
| `framework/` | tasks, runs, backends, judge, competitions, Checkpoint Evaluation |
| `./eo` | the command line (`./eo run`, `./eo show`, `./eo series`, `./eo checkpoint`, `./eo comp`, ...; `./eo --help`) |
| `bodies/` | the robots and their real actuator limits |
| `players/` | model entries and harness adapters |
| `renderers/` | camera and broadcast renderers |
| `competitions/` | competition definitions and their state ([competitions/README.md](../competitions/README.md)) |
| `releases/` | the release registry (frozen Task releases, equivalence records) and the as-run digests of v1.0.1 (`as_run_v1.0.1.json`, checked by `tools/release/`) |
| `tools/` | the task generator, checks, the series driver (`tools/continual`), the Open Ranking Protocol (`tools/openrank`) |
| `docs/` | architecture, quick start, seeds, protocol, releases |

## 3. A task's life

```
 sport.toml + plugin.py ──generate──> tasks/<task>/ ──seat──> world + seats ──match──> episode, final.json
                                                                                          │
                       standings <──analyze/aggregate── verdict.json <──judge (fresh replay)┘
```

1. **Generate.** `python3 tools/generate.py <sport>` expands every `[[tasks]]` entry of `sport.toml` into
   `tasks/<task>/`: `taskspec.json` (what the task is: sport, format, track, timing, seats, scoring, resources),
   `instruction.md` (the seat prompt, generated from configuration only), `manifest.json`, `manifest.lock.json` and
   `release.json`. The Harbor package next to them is a build product (`generate.py ensure <task>`). Tasks are never
   edited by hand; `generate.py check` (run in CI) proves `tasks/` is what the generator writes.
2. **Seat.** A Run starts one **world container** (the core's service with the sport plugin, the metering proxy that
   records model calls) and one **seat** per entrant: the harness's container (plus, when the sport has one, a
   practice service). A seat reaches the world only through `game` and its model only through the gateway; it never
   sees the simulator, the seeds or another seat. CPUs, memory, pids and GPUs per seat come from
   `framework/task/defaults.toml` and the sport's declarations ([CONTRIBUTING.md](../CONTRIBUTING.md#res), standard R).
3. **Match.** Four phases:
   - *Preparation*: the world is frozen; the agent reads `game spec` and `game rules`, writes its program, may use the
     practice world. The match starts when every seat has run `game start` (a side that never starts loses by
     `no_show`).
   - *Play*: real-time sports advance on their own clock; an act received at control step r takes effect at
     r + L (L: the action layer's declared delay), and observations are a declared number of steps old. Turn-based
     sports run chess clocks. The core admits one action at a time and logs every command in effect.
   - *Review*: after each scoring unit (a point, a goal, a lap, a throw) the world freezes; each seat may change its
     program and files a review with `game ready`. A program is replaced with `game program restart`.
   - *End*: the referee's tie-break chain always produces a result (rulebook score, rulebook tie-break, a capped
     extension, a stated last rule).
4. **Judge.** An isolated verifier replays the episode from scratch in a fresh process; scores and state hashes must
   match. The Judge then writes `verdict.json`: the result, the continuous score, validity and every version
   involved. Platform faults (a simulator crash, a replay mismatch, lost model-service time above the limit) void the
   Run and the Runner replays it with the same seed; the agent's own failures (crash, timeout, ending the session
   early) are valid losses. `eo judge RUN_DIR` reproduces a verdict from the sealed evidence.
5. **Analyze.** `eo analyze` writes a per-Run analysis; a Competition aggregates verdicts into standings
   (`eo comp aggregate`). Results with different versions (protocol, core, sport revision, entry configuration,
   players' renderer) are never ranked together, except Task releases certified equivalent
   ([OPEN_RANKING_PROTOCOL.md](OPEN_RANKING_PROTOCOL.md), section 8.6).

**Determinism.** Random numbers come only from the core, by name (`core.rng.stream(cfg, name)`); the state hash
covers everything that affects the score; float settings are recorded per Run. Every sport carries golden replays
that must reproduce bit for bit. Golden replays are recorded in the native float mode on a CPU with AVX-512 and
reproduce on such CPUs (the CI hosts); on another CPU `tools/golden.py` reports them as different.

**Seeds.** Public dev seeds are for development. Official matches use a hidden seed set: only its salted commitments
are in the repository (`sports/<sport>/seed_commitments.json`, `[official.hidden_seeds]`); no record ever carries a
hidden seed. A sport is *frozen* once its hidden seeds are registered (`python3 tools/frozen.py`). A sport's
hidden seeds and salts are revealed after its current board version closes to new entrants (until then the published
commitments stand), so anyone can then check them against the commitments and replay the official matches; the next
board version uses a fresh set. The three kinds of seeds
(public, hidden official, calibration), the commands and the reproduction steps: [SEEDS.md](SEEDS.md).

**Continuous score.** Besides win / loss each side gets one number, higher is better, declared in `sport.toml
[score]` (`share`, `margin`, `own` or a `hook`), with a fixed worst value for a side that forfeits.

## 4. The Engineer track

| The agent gets | It builds |
|---|---|
| the robot model, joint / actuator interfaces with real limits, proprioception, physics and generic engineering tools (IK / FK, optimisers, planners, general RL libraries); no task motor skills | the robot's control itself, from joint commands up, and every competitive decision on top of it |

- In `sport.toml` the track is the action level `low` of `[modes]`; a task directory is named
  `<sport>-<format>-engineer[-persistent]-standard` (the task key's parts, sport and format as written; the key
  itself, `taskspec.json` `task_key`, spells `_` as `-`), and `taskspec.json` names the `track`.
- Principles: no pretrained task skills and no prescribed set of skills to implement; a resource such as a walking
  policy exists only when the task declares it; compute tiers (CPU / GPU) restrict resources, never methods; the
  official score is the match result. A GPU tier is set for a sport only when evidence shows GPU training helps in the
  same preparation time ([gpu_training_kit.md](gpu_training_kit.md)).
- Seat kits ship environments and general libraries only: no training examples, reward functions, curricula or
  example policies.
- A skill contract (`framework/skilleval/`) remains an optional diagnostic entry point: a skill the agent delivers can
  be tested after the match, reported apart from the official result.

## 5. Formats and competitions

**One match.** Each agent works in its own seat: a container with fixed compute, a private development world with a
practice player, and a workspace for its programs. In the official world its program plays in real time against the
other agent's program. In a Continual series the agent reviews each match and revises its program before the next
one. Every saved version can be played again later without model access (**Checkpoint Evaluation**).

<p align="center"><img src="assets/readme/match.png" alt="One match: the seats, the official world, the match timeline, Episodic and Continual" width="100%"></p>

**Episodic** measures the system an agent builds when it first meets the task; **Continual** measures how it
improves its system against an opponent that also improves. On the open boards a Continual series has **seven
matches**; run one yourself with `./eo series` ([tools/continual/README.md](../tools/continual/README.md)).

The two **competition formats** of the boards: **Episodic** (every match starts from a fresh workspace; continuity
`fresh`, Task ids without `persistent`) and **Continual** (an entrant keeps its workspace from match to match;
continuity `persistent`, Task ids with `-persistent-`; a series of matches, `tools/continual/`).

A **format** in `sport.toml` (the match format) says who meets in one match, how many seats each side has and how
sides rotate; it holds no sport rules.
Each sport declares its formats in `sport.toml [formats.*]`:

| Format | Who plays |
|---|---|
| solo | one seat alone, scored by its own result (javelin, a time trial) |
| match | one seat against the platform's scripted opponent, at graded levels L1 < L2 < L3 (a recognised champion program may be the top level); the opponent runs as a platform seat with the same timing and information rules as a player |
| duel | two entrants, one side each; both first orders are played on the same seed, and execution scatter is drawn from independent per-seat streams that swap between the two games of a pair |
| team | one seat per robot, a team channel per side (distributed control); a team sport may also be played with one seat commanding its whole side (coach control) |
| race | several entrants in one world (drone heats, a multi-car race) |

Sports name their formats with their own words (`501`, `bout`, `eightball`, `heat`, `trickopen`, ...); the competition
taxonomy maps them onto these kinds.

A **Competition** (`competitions/<id>.yaml`, schema `eo-competition/1`) fills a Task's seats with Entries, plans
Fixtures (seed, seating, first order), hands them to the Runner and ranks the Verdicts. Its definition is read in five
layers (`framework/competition/taxonomy.py`):

| Layer | Values |
|---|---|
| context | `open_arena` (an open board of model matches) · `olympics_championship` (the persistent championship) |
| continuity | `fresh` (every match starts from scratch) · `persistent` (an entrant's seat state, programs and post-match statistics carry from one match to the next along its line) |
| format | `solo` · `duel` · `team_duel` (coach or distributed control) · `race` |
| structure | `repeated_attempts` · `round_robin` · `round_robin+knockout` · `time_trial+heats_final` · `mass_start` · `ladder` |
| ranking | `mean_score`, `points_table`, `league_table`, `pairwise_bradley_terry`, `win_rate`, `mean_round`, `levels_cleared`, ... |

A **Season** groups competitions frozen at one set of versions. Official competitions bind hidden seeds by reference
only (`hidden-pool/<cell>/<index>`). The commands and the state layout: [competitions/README.md](../competitions/README.md).

## 6. Rules

The rules are grouped by where they are checked. Code comments cite them as "<group> rule N" (e.g. "sport rule 6").
The commands that check each one, and the shared resource settings: the standards in
[CONTRIBUTING.md](../CONTRIBUTING.md#standards).

**Sport rules** (checked by `tools/check <sport>`)
1. The observation holds only camera images, the seat's own body and the referee's information, listed as a whitelist
   in `[observation]`; anything else fails. Reply images (`reply_views`) follow the same rule: the players' renderer,
   the match scene only, the same frame budget, only what the seat may see at that moment.
2. The referee judges physical events only; it never edits physics to produce a result.
3. A high-level action is lowered to low-level commands; the episode logs low-level commands only.
4. Random numbers come only from the core, by name; the state hash covers everything that affects the score.
5. The tie-break order is declared in `sport.toml` and always produces a result; a last rule that is not from the
   rulebook is stated in the prompt.
6. Every seat and side is treated fairly: mirror-symmetry tests plus a bias check (built-in players, both first
   orders, N matches each: the first-mover and seat advantage with 95 % confidence intervals; unfair only if an
   interval lies entirely beyond ±5 percentage points; an interval wider than ±5 pp fails a turn-based sport and warns
   for a real-time one). Seats of one side get the same observation and action rights; role differences come only
   from the rulebook.
7. Rules have sources: the rulebook and its version; every deviation has an id and the article; result-affecting
   deviations are stated in the prompt.
8. Every `[[exploits]]` entry has a test (e.g. "stalling gains nothing", "an out-of-range command is refused").
9. The reference player plays from the cameras only and finishes every format end to end (playability reported, no
   numeric gate). Formats against a scripted opponent (and one-side formats with levels) are calibrated: the reference
   with truth perception wins the lowest level and its wins fall with the level, and there is evidence that
   camera-only play can win ([CONTRIBUTING.md](../CONTRIBUTING.md), "The reference check"). A `nop` player scores 0.
10. A sport changes only its own directory; physics several sports share is first promoted to `sports/_kit/`.
11. Execution scatter (duels) is kept, as it stands for real-robot variance. Within a match the two players' scatter
    sequences are independent; the two matches of a duel pair (same seed, first order swapped) swap the sequences, so
    both sides get the same luck. Shared conditions such as wind stay shared. (With a common sequence, the later
    player could read the opponent's deviation and compensate.)
12. A platform opponent runs as a player seat: its own process and CPU budget, the players' observation latency, the
    same action channel and effect timing (received at r, in effect at r + L); declared in `[platform_seat]`.
13. Platform planning (an action layer that plans for the seat, e.g. a skill layer) runs in per-seat plan workers: the same number of exclusive cores per seat
    (`plan_cpus`), counted in the world's vCPU budget; a plan over its step budget counts as late.

**Player rules** (checked when an Entry is added)
1. A player knows no sport and cannot reach match state: the seat container is isolated, with no internet during the
   match.
2. (Retired: it concerned the no-code play mode, which has been removed.)
3. An Entry's configuration (model, harness, version, play mode, disabled tools) is defined once, with a version.
4. Accounts and keys never enter the repository; only variable names do.

**Core rules** (checked when the core changes)
1. The core names no sport and no harness.
2. All players share one clock; one request is handled at a time.
3. Platform faults void the Run and it is replayed; the player's own failures are valid losses. A model-service
   failure counts by the time lost: time lost in preparation is given back to that seat (its preparation deadline
   moves, at most 10 minutes); time lost during play and reviews counts, and a seat losing more than max(300 s, 5 % of
   the session) voids the Run.
4. A core change is its own PR with a version bump, and every sport's golden replay must pass.
5. Start barrier: the match starts when every seat has started; after the first seat starts the others have
   `START_TIMEOUT_S`. With two or more sides a side that has not started by then loses (`no_show`) and the match is
   valid; with more than two sides it retires and the others play on; if no side starts, the Run is void. A solo
   format counts the limit from the service start; not starting is a valid loss.
6. Ending the session early: in a one-side format (solo, or against a scripted opponent), a session that ends after
   the start and before the end of the match is a valid loss (`abandoned`). Infrastructure failures are not covered by
   this rule (core rule 3).

**Robot and mode rules** (checked for each sport x robot configuration x track before it becomes official)
1. **Real limits (the first principle)**: every robot obeys the real robot's limits (joint position,
   velocity, acceleration, jerk, torque, torque rate, base velocity and acceleration) and cannot pass through its own
   body (`bodies/selfcollision.py`). Where the vendor SDK and the URDF differ, the SDK wins; an unpublished value is
   estimated with its method stated; nothing is unlimited. The platform's own skills pass the same check.
2. **Physical feasibility**: checked per sport x robot configuration (a hand or tool changes mass and balance). An
   upper-bound player (true state, searching all feasible actions) must perform the sport's basic actions under real
   limits; racket sports: at least 90 % of legal serves returnable.
3. **Toolkit manifest**: each sport publishes, per robot configuration, what each track provides (controllers, weights
   with source, licence and sha256, libraries with versions, interfaces and rates, permissions) and what it forbids.
   It is part of the task version.
4. **Reference solution**: every offered sport x configuration x track has a reference solution built only from the
   manifest's tools.
5. **Core-skill boundary**: the Engineer toolkit never solves the sport's core motor challenge and contains no task
   motor skill; a tools-only program loses most of its matches.
6. **Control arbitration**: one control source per joint group at a time, with smooth, limit-respecting hand-overs,
   recorded every control step and checked on replay.
7. **Controllers stay in bounds**: controllers inside the simulator read only the robot's own state and the player's
   commands, never the ball, the opponent or the venue.
8. **Determinism**: everything below the action interface runs deterministically in numpy and is in the state hash;
   GPU inference is never on the trusted path. Controllers the player trains run in the player's container.
9. **Versioned configurations**: each robot configuration (robot + hand or tool + controller) has a version hash
   recorded in results.
10. **Optional skill delivery**: an Engineer may deliver a skill implementation at a fixed path under `/app/output/`
    with a fixed signature; it is evaluated after the match in an isolated container as a diagnostic, apart from the
    official result.

**Renderer rules** (checked when a renderer is added)
1. A renderer changes neither physics nor match state.
2. The same scene: the play area's geometry and the camera poses equal the default renderer's, checked before
   drawing.
3. For the players' images, every frame meets the task's time budget; a renderer that needs a GPU says so.
4. The players' renderer is recorded in results; results of different renderers are not ranked together.
5. Every frame of a re-rendered video names its renderer.
6. A presentation scene (detailed meshes on the same bodies) is for spectators by default; a sport may declare it for
   the players too. Either way its kinematics must equal the match scene's (`renderers/scene_check.same_kinematics`).

**Tool rules**
1. A tool imports no simulator and never affects a result; the broadcast log is write-only.
2. No hard-coded host paths or machine names.
3. Results record the versions; results of different versions are not ranked together (except certified-equivalent
   Task releases, protocol section 8.6).
4. A season is frozen: tasks do not change during it and reruns use the same version. Official matches use the
   registered hidden seeds; the private seed set never enters the repository.

## 7. How to add a sport

1. **Pass the entry gates** (state them in the PR): the physics engine can simulate the sport credibly; the model has
   real decisions to make; the sport is playable from the cameras alone; an official rulebook exists and can be
   refereed; a reference player wins and the duel is fair.
2. **Copy the example**: `cp -r sports/hello sports/<sport>` (target throwing, turn-based, solo + duel, about
   200 lines).
3. **Write the required parts**: `sport.toml` (declarations: formats, tasks, timing, observation whitelist, spec,
   tie-breaks, exploits, players, fairness, capabilities, score), `plugin.py` (a `MatchBase` subclass: world,
   referee, low-level actions, observation and cameras), and the reference player (`builtin_players.py`).
4. **Test**: one test per exploit; golden recordings (`tools/golden.py record`); the generic suite comes from
   `core/testkit.py`.
5. **Check**: `tools/check <sport>` runs the contract check, the generic tests, the golden replays, the fairness check,
   a live run of the generated tasks with the reference check, and (with a skill contract) the skill-evaluation stage.
6. **Generate** the tasks (`python3 tools/generate.py <sport>`) and open one PR for the sport.

Before a sport becomes official it goes through six steps, each ending with a check: define the sport (core
challenge, rules, capabilities, track, opponents, scoring); choose a real robot and venue and confirm the task is
physically feasible under real limits; design the interface for each track; verify without models (reference
players, scripted programs, an exploit hunt); trial with a few frontier models; freeze (hidden seeds, versions) and
run the official matches. After the freeze nothing is tuned on model results; any change is a new revision.

The step-by-step guide: [CONTRIBUTING.md](../CONTRIBUTING.md) ("Add a sport"), and [QUICKSTART.md](QUICKSTART.md)
section 7.

## 8. Running it locally

Requirements: Python >= 3.11 (the tools use `tomllib`), Docker with compose v2, and the simulator images
(the pull list in [QUICKSTART.md](QUICKSTART.md), section 0; recipes in `tools/images/`). Model entries also need the pinned Harbor fork and
your own model credentials, passed as files only.

```bash
./eo run --task racing-full-time-trial-engineer --entry oracle   # one match, the built-in reference driver (~10 min, 30 vCPUs)
./eo show runs/<fixture>/run-1                              # the record, the verdict, the evidence check
./eo judge runs/<fixture>/run-1                             # judge again from the evidence
./eo comp dryrun OUT --check                                # six demo competitions, no model, no simulator
tools/check hello                                           # every check of the example sport
bash tools/ci/run_all.sh                                    # every static check
```

The apptainer backend (`--backend apptainer --scheduler slurm|local --site SITE.toml`) runs the same packages on
machines without Docker; every site detail lives in your own site file, outside the repository
(`framework/backends/apptainer_site.example.toml`).

## 9. Versions

Every result records the protocol version, the core version (`core/__init__.py`), the sport's revision
(`sport.toml [sport] revision`), the Entry's configuration version and the players' renderer. A change that can alter
a match bumps the matching version: a core change in its own PR with every sport's golden replay passing; a sport
change with a new revision and re-recorded goldens.

Environment variables: the prefixes `RO_` and `RCB_` are historical and kept for compatibility; new variables use
`EO_`. Identifiers such as the dataset name `robot-coding-bench/roboolympics`, the task keyword `roboolympics-v0.2`
and the state directory `~/.roboolympics` keep their old names because recorded results and task locks depend on them.

## 10. Concepts and names

The framework's eight concepts (Task, Player, Competition, Run, Backend, Host, World, Judge) are at the top of
this page, with the repository names they go by. Two more:

| Concept | What it is | Where to start |
|---|---|---|
| Series | K matches of one Task back to back, workspaces kept (Continual) | `./eo series` |
| Checkpoint Evaluation | replaying saved programs without model access | `./eo checkpoint`; one program: `./eo replay-controller` |

Words that mean the same thing: *Episodic* = `fresh` and *Continual* = `persistent` (Task ids and code); the
*Engineer* track = action level `low`; *Checkpoint Evaluation* = `growth`, `retest` and `ckpt` in identifiers
(`./eo growth` is `./eo checkpoint` under its earlier name). A sport's directory spells its name with `_`
(`sports/soccer_ssl`), its task keys with `-` (`soccer-ssl-duel-engineer`); `--task` takes either the key or the
directory name. Identifiers keep five names from the project's history: robot_coding_bench (`RCB_` variables, the
Harbor branch `rcb-multiseat`), Olympiad (`tools/olympiad/`, the images `eai-olympiad*`), RoboOlympics (`RO_`
variables, [ENV.md](ENV.md)), `eai` (the seat protocol `eai-standard`) and `EO_` (Embodied Olympics, the current
name).

### The 18 sports

Each sport has one Task per board: the **Episodic** board's (a fresh workspace each match) and the **Continual**
board's (`-persistent-`, the workspace kept). In the five solo and race events marked *(rounds)* one persistent Task
serves both boards: Episodic ranks its first round, Continual all its rounds.

| Sport | Directory | Episodic board Task | Continual board Task |
|---|---|---|---|
| Humanoid Soccer | `sports/soccer_hsl` | `soccer_hsl-duel-engineer-standard` | `soccer_hsl-duel-engineer-persistent-standard` |
| Humanoid Soccer Team | `sports/soccer_hsl` | `soccer_hsl-team-engineer-standard` | `soccer_hsl-team-engineer-persistent-standard` |
| Wheeled Soccer | `sports/soccer_ssl` | `soccer_ssl-duel-engineer-standard` | `soccer_ssl-duel-engineer-persistent-standard` |
| 3x3 Basketball | `sports/basketball3x3` | `basketball3x3-duel-engineer-standard` | `basketball3x3-duel-engineer-persistent-standard` |
| Beach Volleyball | `sports/beachvolleyball` | `beachvolleyball-duel-engineer-standard` | `beachvolleyball-duel-engineer-persistent-standard` |
| American Football | `sports/amfootball` | `amfootball-duel-engineer-standard` | `amfootball-duel-engineer-persistent-standard` |
| Baseball | `sports/baseball` | `baseball-duel-engineer-standard` | `baseball-duel-engineer-persistent-standard` |
| Badminton | `sports/badminton_g1` | `badminton_g1-duel-engineer-standard` | `badminton_g1-duel-engineer-persistent-standard` |
| Tennis | `sports/tennis_g1` | `tennis_g1-duel-engineer-standard` | `tennis_g1-duel-engineer-persistent-standard` |
| Table Tennis | `sports/tabletennis_g1` | `tabletennis_g1-duel-engineer-standard` | `tabletennis_g1-duel-engineer-persistent-standard` |
| Curling | `sports/curling_g1` | `curling_g1-duel-engineer-standard` | `curling_g1-duel-engineer-persistent-standard` |
| Billiards | `sports/billiards_g1` | `billiards_g1-duel-engineer-standard` | `billiards_g1-duel-engineer-persistent-standard` |
| 100 m Sprint | `sports/athletics` | *(rounds)* | `athletics-100m-engineer-persistent-standard` |
| 110 m Hurdles | `sports/athletics` | *(rounds)* | `athletics-110mh-engineer-persistent-standard` |
| Javelin | `sports/javelin` | *(rounds)* | `javelin-solo-engineer-persistent-standard` |
| Stunt Car | `sports/stuntcar` | *(rounds)* | `stuntcar-trickopen-engineer-persistent-standard` |
| Drone Racing | `sports/drone` | *(rounds)* | `drone-racing-engineer-persistent-standard` (time trial), then `drone-heat-engineer-persistent-standard` (heats) and `drone-race-engineer-persistent-standard` (final) |
| Full-size Racing | `sports/racing_full` | `racing_full-race7-engineer-standard` (seven cars) | `racing_full-race-engineer-persistent-standard` |

Every other Task under `tasks/` is an **unranked variant**: it plays the same way, but no board ranks it (matches
against the scripted levels, `-match-`; time trials, heats, single races and other one-seat formats). The Task of
wheeled soccer's Continual series against the champion software is written on demand:
`python3 tools/continual/champion_task.py` writes `tasks/soccer_ssl-match-engineer-persistent-standard__opponent-sumatra`
([tools/continual/README.md](../tools/continual/README.md)). `sports/hello` is the small example sport of the quick
start. A Task id reads `<sport>-<format>-engineer[-persistent]-standard`; `--task` takes it or the task key.
