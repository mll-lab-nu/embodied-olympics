# athletics

The straight sprints for humanoid robots: **100 m** and **110 m hurdles** under the World Athletics Competition and
Technical Rules (TR 16-22), with the deviations D1-D10 of `sport.toml`. The athlete is the robot library's **Unitree
G1** (`bodies/unitree_g1`: MuJoCo Menagerie's G1, 29 joints, the real joint and motor limits), driven through the
library's joint-group arbiter (`bodies/control/arbiter.py`). The released tasks are the Engineer track's: 100 m and
110 m hurdles alone, each as a fresh and a persistent task. The duels are unranked variants; the Athlete track's
practice tasks are written on demand into `build/tasks/` (section Tasks), unranked. Current revision: `athletics-12`.

## Tasks

The committed Tasks of this sport, all on the Engineer track, and the board each one is ranked on (README,
"The 18 sports"). An unranked variant plays the same way, but no board ranks it.

| Task (directory under `tasks/`) | Task key | Board |
|---|---|---|
| `athletics-100m-duel-engineer-standard` | `athletics-100m-duel-engineer` | unranked variant, public dev seeds only (no registered hidden seeds: docs/KNOWN_ISSUES.md) |
| `athletics-100m-engineer-persistent-standard` | `athletics-100m-engineer-persistent` | 100 m Sprint: both boards (Episodic: its first round; Continual: all rounds) |
| `athletics-100m-engineer-standard` | `athletics-100m-engineer` | unranked variant |
| `athletics-110mh-duel-engineer-standard` | `athletics-110mh-duel-engineer` | unranked variant, public dev seeds only (no registered hidden seeds: docs/KNOWN_ISSUES.md) |
| `athletics-110mh-engineer-persistent-standard` | `athletics-110mh-engineer-persistent` | 110 m Hurdles: both boards (Episodic: its first round; Continual: all rounds) |
| `athletics-110mh-engineer-standard` | `athletics-110mh-engineer` | unranked variant |

One match with the built-in reference player in every seat (Docker; machine and images: docs/QUICKSTART.md):

```bash
./eo run --task athletics-100m-engineer --entry oracle
```

A Continual series on a persistent Task: `./eo series` (tools/continual/README.md). This sport also defines
Athlete-track Tasks (the skill layer, unranked): `athletics-100m-practice-athlete-standard`, `athletics-100m-duel-practice-athlete-standard`. They are not committed;
`python3 tools/generate.py ensure athletics-100m-practice-athlete-standard` writes one into `build/tasks/` on demand.

## Rules and formats

- **Track** (D6): a flat straight of 8 lanes of 1.22 m with white 5 cm lines, distance boards every 10 m on both sides.
  Lane n is centred at y = (4.5 - n) x 1.22 m.
- **Start** (D1, D2): standing start, toes 2 cm behind the line, held on the stand gains until the first command.
  "On your marks" at 0 s, "set" at 2.0 s, the gun 1.2-2.2 s later (seeded). A start movement (the pelvis 0.05 m from
  its place at "set", or a toe on the start line) earlier than 0.100 s after the gun is a false start.
- **Race**: the time runs from the gun until the front of the torso reaches the finish line (D5, 0.001 s). The pelvis
  must stay within 0.61 m of the lane's centre line (D7). A robot down (pelvis below 0.40 m) for 10 s does not finish
  (D9). Time limits: 120 s (100 m) and 150 s (110 m hurdles) after the gun.
- **Hurdles** (D3, D8): ten hurdles 0.08 m high at 13.72 m and then every 9.14 m (14.02 m from the last to the finish).
  A hurdle tips over at 17.4 N at the bar's centre. Knocking hurdles down is allowed (TR 22.7). Disqualified: a leg
  beside a hurdle below its top (TR 22.6.1), any hand, wrist or forearm contact (TR 22.6.2), touching another lane's
  hurdle (TR 22.6.3).
- **Alone** (`100m`, `110mh`; D4): three attempts on the same seed. The result is the mean time of the three; an attempt
  without a valid finish (DNF, DQ, false start, withdrawn, not run) counts the time limit. The score `performance` is
  the distance / that mean time (m/s). A meeting without any valid finish scores the mean distance covered / the time
  limit, which is below every meeting with a finish. Equal means: the better best attempt, then the second-best, then a
  seeded lot. Success: at least one valid finish.
- **Duel** (`100m-duel`, `110mh-duel`): lanes 4 and 5 (swapped in race 2, drawn in race 3), three races, the first to
  win two. A race goes to the faster finisher, else to the farther robot; a disqualified robot is last.
- **Timing**: real time (slowdown 1), 10 ms control steps. After each race the world freezes for a review of up to
  300 s, in which a player may change, test and restart its program. Engineer tasks have 2 h of preparation.

| Task | Format | Track, level | Status |
|---|---|---|---|
| `athletics-100m-engineer-standard` | `100m` | Engineer, low | released |
| `athletics-110mh-engineer-standard` | `110mh` | Engineer, low | released |
| `athletics-100m-engineer-persistent-standard` | `100m` | Engineer, low, persistent (program and notes carried between meetings) | released |
| `athletics-110mh-engineer-persistent-standard` | `110mh` | Engineer, low, persistent | released |
| `athletics-100m-duel-engineer-standard` | `100m-duel` | Engineer, low | preview |
| `athletics-110mh-duel-engineer-standard` | `110mh-duel` | Engineer, low | preview |
| `athletics-100m-practice-athlete-standard` | `100m-practice` | Athlete, high | written on demand into `build/tasks/` (section Tasks), unranked |
| `athletics-100m-duel-practice-athlete-standard` | `100m-duel-practice` | Athlete, high | written on demand into `build/tasks/` (section Tasks), unranked |

The event is the format name (no task parameter reaches the match). Format names use hyphens: `tools/live.py` finds
the sport as `family.rsplit("_", 1)[0]`.

### The hurdle height

The official men's height (1.067 m) scaled by the G1's leg length (hip joint above the sole 0.689 m against a male
hurdler's 0.977 m lower limb, Iskra & Walaszczyk 2003) is 0.75 m; scaled by stature (1.32 / 1.843 m) 0.76 m. That is
above the G1's own hip joint. A search over standing two-leg tuck jumps (MuJoCo, Unitree's torque-speed curves and
torque limits) lifts the robot's lowest point at most 0.62 m with an upright landing, and no racing gait follows. The
reference hurdle skill at 2.5 m/s, seeds 1-8 x 3 attempts per height:

| Height | Finished | Notes |
|---|---|---|
| 0.08 m | 24/24 | 6.8 of 10 hurdles knocked down on average |
| 0.10 m | 23/24 | 9.4 down: it runs through the bars |
| 0.12 m | 2/24 | 21 left the lane |
| 0.14-0.30 m | 0/24 | falls at 15-25 m |

So the height is 0.08 m. The distances stay official (13.72 / 9.14 / 14.02 m); the toppling force (17.4 N) is the
official 3.6-4.0 kg scaled by mass.

## Interface

The skill API is one skill, **`run(vx, vy, wz)`** (`skill_api.py`: 0 <= vx <= 5 m/s, |vy| <= 0.12 m/s,
|wz| <= 0.5 rad/s).

| | High: Agent as Athlete (100 m only) | Low: Agent as Robotics Engineer |
|---|---|---|
| command | `run {vx, vy, wz}`, executed by the platform's G1 running policy (`run_policy.py`; C1801SYQ/g1_running, Apache-2.0, `policy/NOTICE.md`) at 50 Hz; also the player's own `plan` for any joint group | `plan {groups, q, qd?, tau?, kp?, kd?}`: 1-300 rows of joint targets for the leg / waist / arm groups, 10 ms each, at most one plan per 20 ms |
| the platform gives | the gait (any speed up to about 4 m/s; faster commands fall) | the robot model and the plan interface; standing on the stand gains until the first plan |
| the player does | react to the gun, choose the speed, keep the lane from the camera; optionally its own joint plans (a start posture, a hurdle step) | all of that plus the gait (no walking or running policy) |

- **High-level takeover**: a high-level `plan` takes its groups from the running policy (the same checks as the low
  level's). A group goes back to the policy when the plan's rows run out or at the next `run`. `robot.control` shows
  who drives each group (`run`, `player`, `stand`).
- **Plans**: rows within the joint ranges (else HTTP 400) and within the speed limits row to row and from the current
  target (else rejected at the effect step); gains above the simulator's stability bound are clipped. A command takes
  effect at the next control step. A planned group gets no gravity compensation.
- **Observation**: joint positions, velocities, torques and targets, the pelvis and torso IMUs, the race phase, clock,
  starter's commands, own referee calls and finished races' results. No position, velocity or ground truth. The head
  camera: 480 x 270, 58 degree vertical field of view, tilted 0.35 rad down, near plane 0.1 m, a frame at every
  control step, delivered 2 steps (20 ms) late (`[observation]`).
- **Engineer toolkit** (`[seat.low]`, `seat/toolkit.toml`): the robot model `/opt/robot/g1_robot_only.xml`, practice
  requests `/opt/robot/practice.jsonl`, and the GPU training kit (`docs/gpu_training_kit.md`) with the robot twin
  (`seat/g1_twin.xml`, `seat/g1_chain.json`) and the track world `TrackTwin` (below).
- **Deliverable** (`[modes.low.deliverable]`): `/app/output/skill/run.py`, `run(vx, vy, wz, *, state, spec)` -> a plan
  or None every 20 ms. After the match `tools/skill_eval.py athletics SKILL_DIR OUT` evaluates it in an isolated
  container: the **API test** (`lowlevel/cases/`; from a standing start the request is held 8 s; from 3 s on the mean
  forward speed within 0.15 m/s + 15 %, sideways within 0.10 m/s, turn rate within 0.15 rad/s + 30 %, no fall, no
  refused plan) and the **competition test** (the fixed high-level `Reference` at 3.0 m/s drives the skill in a 100 m
  race, seeds 1-4). The evaluator gives each call the observation of the step before its plan takes effect, so a skill
  continues from the last plan it sent.

### The track world on the GPU (TrackTwin)

`seat/lib/track_gpu.py` `TrackTwin` (in the seat as `/opt/robot/lib/track_gpu.py`) is built from
`seat/lib/track_twin_model.py` and the match's numbers in `seat/track_twin.json`, both written or checked from
`track.py`, `plugin.py` and `sport.toml` by `seat/make_twin.py`. It holds the format's G1s under the match's execution
chain and stand, the track geoms, the hinged hurdles, the starter, and the referee as data every step (`status`,
`reason`, `time`, `cleared`, `knocked`, `progress`, `events`); `place`, `snapshot` and `load` move states between
worlds. `TrackTwin()` defaults to the 100 m with one robot in lane 4; `fmt` selects the hurdles and the duels.

Parity with the match world (`seat/track_parity.py`; MuJoCo 3.3.7 float64 against MuJoCo Warp float32, nine scenarios
that raise every rule; tolerances `track_parity.TOL`; long test `TRACK_PARITY_N`):

| Trial | CPU, 72 episodes | RTX PRO 6000, 288 episodes | Tolerance |
|---|---|---|---|
| referee on the match's states: the same events (finish time within 0.5 ms) | 72 / 72 | 288 / 288 | all |
| free physics: the same disqualifications and finishes | 72 / 72 | 288 / 288 | 90 % |
| free physics: every event the same | 72 / 72 | 281 / 288 | 85 % |
| standing through the gun: pelvis / joints | 0.017 mm / 3.0e-5 rad | 0.044 mm / 5.5e-5 rad | 0.5 mm / 0.001 rad |
| hurdles knocked down or not / hinge angle | 5 / 5, 8.0e-7 rad | 5 / 5, 8.1e-7 rad | all / 0.02 rad |

On an RTX PRO 6000 (CUDA graph) the twin steps 4096 worlds of the 100 m at 53 control steps per second (2160 simulated
seconds per second), the 110 m hurdles at 12 (506), and 2048 worlds of the 110 m hurdles duel at 12 (252).

## Files

| File | What it is |
|---|---|
| `sport.toml` | rule book and deviations D1-D10, formats, modes, body, seat toolkit, timing, observation, rule constants, score, tiebreaks, exploits E1-E11, players, fairness, termination bounds, tasks, machine sizes |
| `plugin.py` | `AthleticsMatch` around `track.World`; `PlanLayer` (low: `plan`, `withdraw`), `RunLayer` (high: `run`, `withdraw`); `continuous_score` |
| `track.py` | the world: the track, the hinged hurdles, one library G1 per lane (mount, rig, arbiter, the run skill), the referee; `python3 track.py seat` writes `seat/g1_robot.xml` |
| `skill_api.py` | the `run` contract (skilleval `SkillContract`) |
| `run_policy.py`, `policy/` | the platform's running policy in numpy, its weights, licence and notice |
| `seat/` | the Engineer toolkit: `toolkit.toml` (sha256-checked manifest), `g1_robot.xml`, licence, the GPU kit's twin (`g1_twin.xml`, `g1_chain.json`) and track world (`lib/track_gpu.py`, `lib/track_twin_model.py`, `track_twin.json`, `make_twin.py`, `track_parity.py`) |
| `lowlevel/` | the deliverable's evaluation: `evaluator.py` (skilleval hooks, `make-cases`), `cases/`, `boundary/`, `reference/` (our 100 m running skill), `reference_110mh/` (the hurdle skill of the built-in `Reference`), `reference_results.json` |
| `builtin_players.py` | `Reference` (camera + IMU lane keeping; low level: drives `lowlevel/reference` or `lowlevel/reference_110mh` with the camera hurdle estimate `HurdleSight`), `Stand`, `Random` |
| `reference_player.py` | `builtin_players.py` with the reference skills packed in (`python3 builtin_players.py pack`; generated, checked by a test): the one file `tools/generate.py` copies into a task's `solution/` |
| `practice_player/` | the practice player (`runner.py`, `gaits.npz`), its own program in its own container |
| `grade.py` | reward fields from final.json |
| `tests/` | `test_athletics.py` (one test per exploit, the B9 feasibility test), `test_gpu_kit.py` (TrackTwin), `test_series_stats.py` |
| `screen/` | the reference-check and practice-player strength hooks (`reference.py`, `hooks.py`, `hooks_110mh.py`, `pp_hooks.py`) |
| `golden/` | golden replays (per case the recorded episode + `expected.json`) |
| `series_stats.py` | the persistent series' statistics |
| `retest.toml`, `retest_metrics.py` | the checkpoint-evaluation configuration and metrics |
| `seed_commitments.json` | public commitments of the hidden seed set |
| `fullload.json` | full-load measurements of two solos on one machine |

## Running the checks

```bash
PYTHON=python3.12 tools/check athletics                    # every stage (needs docker and the sport's image)
python3 -m core.testkit tests sports/athletics/plugin.py   # generic tests + the exploit tests
python3 tools/golden.py replay athletics                   # golden replays
python3 tools/play_local.py athletics --format 100m        # one in-process meeting of the built-in players
python3 tools/skill_eval.py athletics SKILL_DIR OUT        # evaluate a low-level run skill
python3 sports/athletics/lowlevel/evaluator.py make-cases  # rebuild the API test's cases (sport image, repo root)
```

In process (`core/local.py`) a built-in player acts every 5 control steps, which is too stale for the low-level
joint gait: the low-level `Reference` mostly leaves its lane within 3-40 m in process and races only over HTTP with a
plan every 20 ms (its own loop in `builtin_players.py`, used by the tasks' oracle).

## Measurements

| What | Result |
|---|---|
| running policy on this G1 (motor curves, heading held), 100 m | 34.48 s at vx 3.0, 30.22 s at 3.5, 27.14 s at 4.0; falls within about 5 s at 5.1 |
| high-level `Reference` (camera + IMU), 100 m, seeds 1-7 x six races | 42/42 finished, best of six 27.05-27.16 s |
| low-level `Reference`, 100 m, our skill at 3.0 m/s over HTTP | 34.69-34.78 s; at 4.0 m/s it leaves the lane, so it runs at 3.0 |
| low-level `Reference`, 110 m hurdles, hurdle skill at 2.5 m/s (service timing, seeds 1-40) | 40/40 finished, 46.4-47.4 s, 7-10 hurdles knocked down |
| camera hurdle estimate (`HurdleSight`) against the truth | mean error 0.042 m, 95th percentile 0.13 m |
| deliverable evaluation rows (`lowlevel/reference_results.json`) | platform 54/54 API, 4/4 competition; our reference 51/54, 4/4; boundary 0/54, 0/4 |
| one control step (one robot) | about 0.84 ms |
| fewest world vCPU at x1 (`[machine]`) | 4 for `100m` and `110mh` (late frames at most 0.05 %) |

The hurdle skill (`lowlevel/reference_110mh`, checkpoint h11) by command speed, service timing:

| vx | Seeds | Finished | Time (s) | Hurdles down |
|---|---|---|---|---|
| 2.5 | 1-40 | 40/40 | 46.37-47.39 | 7-10 |
| 2.75 | 1-40 | 38/40 | 43.28-43.68 | 1-9 |
| 3.0 | 1-20 | 14/20 | 41.98-42.46 | 5-8 |

Practice player against the reference (`[devworld.practice_player] strength`, seeds 1-20, three races each): 100 m low
level 60/60 finished, score mean 2.823 (reference 2.823); 110 m hurdles low level at 3.0 m/s 57/60, mean 2.380
(reference at 2.5 m/s 58/60, mean 2.187); 100 m high level 60/60, mean 3.680.

## Revision history

- athletics-12 (2026-11-06): a solo meeting without any valid finish scores its mean distance covered / the time limit
  (final.json `attempt_progress_m`, `countback_progress_m`); the duels are previews; the solo formats fit one MIG half.
- athletics-11 (2026-11-04): the practice world (`[devworld]`) and the practice player.
- athletics-10 (2026-11-01): real time x1 (was x20); the head camera at every step, delivered 2 steps late (was 3);
  the camera-only scenery merge (`track.camera_scene_xml`, `[observation.camera_lod]`); Engineer tasks with nothing
  given, GPU mode, 2 h preparation; implicit PD damping of the library G1 (g1-7).
- athletics-9 (2026-10-31): alone, three attempts ranked by their mean time (a failed attempt counts the time limit);
  no declared reaction delay (core 0.5); hurdle height confirmed at 0.08 m from the G1's ability; the camera hurdle
  estimate recalibrated (odometry ramp 0.9 m/s per s, a widening gate: 30/30 races finished).
- athletics-8 (2026-10-28): four races alone (were six), so the slowest legal session fits the session cap.
- athletics-7.1 (2026-10-19): the cameras' near plane 0.1 m (`track.camera_planes`; MuJoCo's default was 1.47-1.57 m
  here and cut the bottom of the head camera's picture).
- athletics-7 (2026-10-15): hurdles 0.08 m high (were 0.20 m); the low level's 110 m hurdles `Reference` (hurdle skill
  plus `HurdleSight`); the hurdle skill retrained (h11) on 2026-10-16.
- athletics-6 (2026-10-10): the library G1 g1-4 with its own self-collision (476 pairs; D10).
- athletics-5 (2026-10-10): slowdown 20; reviews of 300 s; race time limits 120 s / 150 s; the low level's evaluation
  with real-time timing.
- athletics-4 (2026-10-09): the high level's joint-plan takeover.
- athletics-2: the high level on Unitree's walking policy.
