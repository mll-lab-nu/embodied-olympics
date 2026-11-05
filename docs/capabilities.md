# Capabilities

This page separates three things:

1. **Capabilities**: what is measured. Nine abilities in three groups.
2. **Evaluation settings**: under which conditions. The track (Athlete / Engineer) and the time model.
3. **Diagnostics**: how one ability is isolated from the overall result.

This follows common practice in evaluation: [PhysBench](https://arxiv.org/abs/2501.16411) and
[Embodied Agent Interface](https://embodied-agent-interface.github.io/) give a capability taxonomy and tag each task with
the abilities it tests; [OSWorld](https://proceedings.neurips.cc/paper_files/paper/2024/file/5d413e48f84dc61244b6be550f1cd8f5-Paper-Datasets_and_Benchmarks_Track.pdf)
treats the observation type as an evaluation setting and reports each setting separately; fine-grained error types
belong to the diagnostic layer.

**One principle: evaluation settings never introduce new abilities.** Whatever a setting changes or isolates must be
an ability in the table below. A sport's capabilities are therefore the same in every setting.

## 1. The nine abilities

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

### 1.1 A: physical-world understanding

| Ability | Meaning | Typical sports | How it shows (metrics) |
|---|---|---|---|
| **A1 3D space** | recover 3D from camera images only: position, depth, orientation, camera geometry, occlusion, fusing several views; reason about angles, lines and slopes in 3D | table tennis (triangulation from two cameras), billiards (bank-shot lines), golf (slopes), foosball (occluding figures) | share of points lost to misperception; the gap of a perception ablation |
| **A2 Physical dynamics** | predict how objects move: flight, drag, spin, bounce, friction, collision, wind; infer parameters from observation (how much friction this surface has, how strong the wind is) | table tennis and tennis (spin and bounce), badminton (high drag), curling and bowling (friction and collision chains), archery and disc golf (wind) | landing-point prediction error; stability of results when physical parameters vary |
| **A3 Embodiment and execution** | know what the robot can do (reach, speed, torque) and turn intent into accurate action; on the Engineer track, also build the control stack: trajectories, inverse kinematics, tracking | every sport | hit rate and precision; "out of reach" losses; the steps of the scoring ladder |
| **A4 Time and latency** | know how old an image is, how long thinking and the program take, how long the arm needs to follow, and compensate for what the world will be when the action takes effect | every real-time sport | timing error at contact; "too late" losses |

**Why only this setting measures them:**
- cameras only, no coordinates: A1 cannot be bypassed;
- physics computed by the engine (MuJoCo, pooltool), no scripted outcomes: A2 cannot be memorised;
- actions executed by a robot with real joints, torques and tracking lag: A3 is real execution;
- the world does not wait, and thinking and computing cost match time: A4 cannot be avoided.

### 1.2 B: competition understanding

| Ability | Meaning | How it shows (metrics) |
|---|---|---|
| **B1 Rules** | know how points are scored and what is a fault, and use the rules (a walk in baseball, the hammer in curling, the expedite rule in table tennis) | faults; choices on key points |
| **B2 Strategy and reading the opponent** | judge the situation, trade risk against reward, prepare several moves ahead; recognise and exploit the opponent's habits, and deceive | against an opponent with habits, more wins in the second half than in the first; the quality of the position after the next shot |
| **B3 Teamwork** | divide roles, pass into space, move to the right place, communicate on the team channel | share of passes to open teammates; area control; use of the team channel |

### 1.3 C: coding-agent abilities

| Ability | Meaning | How it shows (metrics) |
|---|---|---|
| **C1 Real-time programming** | write perception, prediction and strategy as a program that runs in real time; debug during the match; fix a crashed program quickly | whether the program plays from the start; crashes and timeouts |
| **C2 Learning during the match** | after each scoring unit, look at why points were lost and change the program or the plan | the change of the scoring rate across reviews; what was changed and whether it helped |

C1 and C2 apply to every sport and are not declared per sport.

## 2. Declaring a sport's capabilities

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
- Comment each value with the reason, as `sports/tabletennis/sport.toml` does.

## 3. Evaluation settings

Capabilities say what is measured; settings say under which conditions. Each setting is reported on its own board;
only results of the same setting are compared directly.

| Setting | How the player plays | Effect on the abilities |
|---|---|---|
| **Athlete track** | writes a program that uses the sport's skill API; the platform executes the motions | the standard test of all nine abilities; A1, A2 and B are written as programs (C1) |
| **Engineer track** | additionally reads the robot model and builds its own control (trajectories, inverse kinematics, tracking, learned controllers) | A3 is tested in depth (the control stack); the others are unchanged |
| **Time model** (real-time sports) | the world runs at real time; observations are a declared number of steps old and acts take effect a declared number of steps after they arrive | A4 |

## 4. Diagnostics

Win / loss alone cannot tell "misperceived, mispredicted, misexecuted, too late" from "bad strategy". The tools below
isolate single abilities. They are used for analysis only and never change a result.

| Method | How | Ability isolated |
|---|---|---|
| **Scoring ladder** | per ball: touched → touched on purpose → over the net → on the table → legal return → point | where the player is stuck: no touch points to A1 / A2 / A4, a touch that does not clear the net to A3 |
| **Loss attribution** | classify every lost point from the logs as misperceived, mispredicted, misexecuted, late or a wrong decision | the share of A1 / A2 / A3 / A4 / B |
| **Perception ablation** | the same sport once with true coordinates, once with cameras only | the difference is A1 |
| **Physical parameters per seed** | friction, wind, ball restitution vary within a range per match | physics inferred on the spot, not memorised (A2) |
| **Track difference** | the same sport and opponent, only the track changes | Engineer minus Athlete: the control-stack part of A3 |
| **Before / after review** | the scoring rate before and after each review, and what the program changed | C2 |

## 5. Choosing a new sport by capability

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
