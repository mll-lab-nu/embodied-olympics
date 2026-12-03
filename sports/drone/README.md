# drone: drone racing (FAI F9U)

A simulated 5-inch racing quadrotor flies three laps of a seeded closed circuit of numbered gates by its FPV camera
and its flight controller's telemetry, as a real autonomous racer does (no position or velocity). The rules are the
FAI Sporting Code Section 4, Volume F9 Drone Sports, 2026 edition, chapter C, class F9U Drone Racing, with the
deviations D1-D11 of `sport.toml`. Tasks exist for both tracks (Athlete: velocity commands; Engineer: acro commands)
in the formats racing, duel, heat, race and match, with persistent Engineer tasks for racing, heat and race. Current
revision: `drone-race-22+core-0.2`.

## Tasks

The committed Tasks of this sport, all on the Engineer track, and the board each one is ranked on (README,
"The 18 sports"). An unranked variant plays the same way, but no board ranks it.

| Task (directory under `tasks/`) | Task key | Board |
|---|---|---|
| `drone-duel-engineer-standard` | `drone-duel-engineer` | unranked variant |
| `drone-heat-engineer-persistent-standard` | `drone-heat-engineer-persistent` | Continual board (the heats) |
| `drone-heat-engineer-standard` | `drone-heat-engineer` | unranked variant |
| `drone-match-engineer-standard` | `drone-match-engineer` | unranked variant |
| `drone-race-engineer-persistent-standard` | `drone-race-engineer-persistent` | Continual board (the final) |
| `drone-race-engineer-standard` | `drone-race-engineer` | unranked variant |
| `drone-racing-engineer-persistent-standard` | `drone-racing-engineer-persistent` | the time trial: both boards (Episodic: its first round; Continual: all rounds) |
| `drone-racing-engineer-standard` | `drone-racing-engineer` | unranked variant |

One match with the built-in reference player in every seat (Docker; machine and images: docs/QUICKSTART.md):

```bash
./eo run --task drone-duel-engineer --entry oracle
```

A Continual series on a persistent Task: `./eo series` (tools/continual/README.md). This sport also defines
Athlete-track Tasks (the skill layer, unranked): `drone-racing-athlete-standard`, `drone-duel-athlete-standard`, `drone-race-athlete-standard`, `drone-heat-athlete-standard`, `drone-match-athlete-standard`. They are not committed;
`python3 tools/generate.py ensure drone-racing-athlete-standard` writes one into `build/tasks/` on demand.

## Rules and formats

- **Circuit**: gates with a 1.5 m opening, at least 250 m from start to finish, in a 52 x 28 x 8 m hall. Level 1: 6
  gates, two slow moving shutters; level 2: 8 gates, wind and gusts, two faster shutters; level 3: 10 gates, stronger
  wind and gusts, four shutters, two floor-to-ceiling panels. A unit (round or heat) ends at its 180 s time limit at
  the latest.
- **Vehicle** (`race.py` VEHICLE, FC; every number is public in `/spec` and in the Engineer toolkit): 0.752 kg, thrust
  to weight 4.6, identified-quad parameters; rotors with a first-order lag and an inflow loss, ground effect, drag
  torque, spin-up and gyroscopic torques; a 4S battery whose voltage sags under load; rotor and body drag on the
  airspeed; seeded wind with gusts; a Betaflight-like acro flight controller (PI rate loop at 500 Hz, airmode). MuJoCo
  on the CPU, 500 Hz physics, 10 ms control, real time (slowdown 1).
- **Racing score** (`race.course_progress`, F9U C.6.3 Option 1): the best round's course progress. A finished round
  scores 1 + (180 s - its time) / 180 s; an unfinished one (its gate crossings in order + 0.5 x (180 s - the time at
  the last of them) / 180 s) / (3 N + 1), below 1. Success: a score >= 1 (a finished round) in a complete event.
- **Mid-air collisions** (`race.Race.blame`; F9U C.7.2, C.7.3, C.9.1): a contact knocks both drones down. In duel and
  match the drone at fault (correcting a missed gate, slow in a gate's approach, a brake test, closing faster, behind)
  is placed last and warned; three warnings disqualify; a collision before gate 1 restarts the heat once. In heat and
  race only correcting, obstructing and merging are faults: a drone slow in a gate's opening or up to 3 m past it, or
  one that has hovered 3 s on the course (`loitering_s`), is obstructing; a cut-in (over the 0.75 s before the contact
  a drone moved 0.3 m or more into the line of a drone beside or behind it) is merging; contacts between the start line
  and gate 1 are start incidents (nobody at fault, restart once). Waiting before a shutter gate is no hovering for up
  to 5 of its periods.
- **Failsafe** (Engineer): with no acro command in force for 1.5 s the flight controller disarms and the flight ends.

| Format | Seats | Unit | Result |
|---|---|---|---|
| `racing` | A, alone, level 1-3 (`RCB_LEVEL`) | a qualifying round (3) | the racing score above |
| `duel` | A, B, level 2 | a heat (both drones in one world, start slots swapped between heats) | first to 2 heat wins; at most 5 heats, then the tiebreak chain (no draws); a third warning loses |
| `heat` | A-C, level 2 | a heat (three drones, start slots rotated) | a qualifying heat of the multi-drone event: 3 heats, points 1-2-3 per place (fewer is better), a points tie broken by the seat order (F9U C.6.4) |
| `race` | A-D, level 2 | a heat (four drones, start slots rotated) | the four-drone final: 4 heats, F9U C.6.5.3 points 1-2-3-4 per place, `Match.ranking()`; retirement (`Match.retire`) |
| `match` | A against the platform's pilot (side `opponent`), L1-L3 | a heat (one world) | first to 2 heat wins; success = winning the match |

The multi-drone event (time trial -> two snake-seeded heats of three -> the four-drone final; heat thirds 5th / 6th) is
`framework/competition` `heats_final@1`.

Tasks (`tasks/`): `drone-<format>-engineer-standard` for every format, and `drone-racing-engineer-persistent-standard`,
`drone-heat-engineer-persistent-standard`, `drone-race-engineer-persistent-standard` (section Tasks). The Athlete
Tasks `drone-<format>-athlete-standard` are written on demand into `build/tasks/` (section Tasks), unranked.

## Interface

| Level | The player sends | The platform does |
|---|---|---|
| high (Agent as Athlete) | `fly {vx, vy, vz, yaw_rate, duration}`: world-frame velocity (\|vx\|, \|vy\| <= 25, \|vz\| <= 5 m/s; the vehicle tops out near 26 m/s) and yaw rate (<= 6.9 rad/s) | its velocity controller (`flyskill.py`, `plugin.FlyLayer`; horizontal acceleration up to 30 m/s^2, the thrust lost to inflow modelled): an acro command every 20 ms |
| low (Agent as Robotics Engineer) | `acro {throttle, rates, duration}` at any time from the player's own program (open robot control) | the flight controller and its failsafe; the toolkit `seat/toolkit.toml` (the acro interface, `/opt/drone/lib/quad_model.py`: the vehicle's own model) |

- **Telemetry** (`race.IMU`, `race.AHRS`, /spec `sensors_onboard`): a 6-axis IMU (one 10 ms sample per control step
  with datasheet noise, vibration and per-round biases; the last 32 samples in each observation), the flight
  controller's Mahony attitude estimate, battery and rotor speeds. No position and no velocity.
- **Timing in flight**: the referee's count of the gates passed in order (`gates_passed`; a gate missed, passed out of
  order or backwards is not counted) and the next gate's number (`next_gate`), and the passes of gate 1 (`lap`,
  `lap_times`). The other gates' times (`gate_times`) come after the flight. /spec `start.position_m_by_slot` gives the
  start pads.
- **Collision names** in a flight's result (`hit`, listed in `[spec] flight_end`): the gate's own number, 1-based like
  `gates_passed`, and the part: `gate_3_left`, `gate_3_right`, `gate_3_top`, `gate_3_bottom` (left / right as seen
  flying through the gate), `gate_3_stand_left` / `_right`, `gate_3_tag`, `shutter_3`, `panel_1`.
- **FPV camera**: 320 x 240, 110 degrees wide, tilted up 30 degrees, drawn from the camera's world pose 30 ms before the
  observation (`Match.cameras`). `game spec` gives the camera's mount on the drone and its intrinsics, never its world
  pose. In racing the course scene holds no drone. In duel, heat, race and match the players' scene
  (`race.players_scene_xml`) holds every drone as a mocap body with LED strips in its seat's colour (green A, yellow B
  and the platform's pilot, teal C, lime D: outside the hue bands of the gates, shutters and panels), drawn where it
  was 30 ms ago.
- **Replay video** (spectators only): the course plus every seat's drone with the quad's look and a translucent beacon
  in the seat's colour.

## Opponents and practice players

**The match's pilot** (`opponent_pilot.PeerPilot`, D11): L1 is the camera reference, slow, on the level-1 circuit; L2
the reference with the true course, on the level-3 circuit; L3 the RL pilot (`rl_pilot.py` + `rl/rl_pilot_v1.npz`,
declared asymmetry DP2: own true state, true course with each heat's shutter timing, the other drone's true state),
on the level-3 circuit. Each has the player's camera, telemetry, commands and delay, runs in its own process, and its
commands are recorded (`Match.platform_commands`). The camera reference localizes itself (`builtin_players.Nav`: an
error-state Kalman filter over the IMU, the vehicle's drag model and gate fixes from the camera; velocity from the
tracked ceiling lights, `CeilingVO`; `PassCounter` as the fallback gate count); it passes a slower drone beside it away
from gates and panels, and in heats and finals its copies leave 3 s apart (`MULTI_GAP_S`).

The ladder (`screen/ladder_hooks.py` with `tools/screen/play.py`, in process, low level, fresh seeds 61101-61140, each
pair both ways round; record `screen/ladder_1106.json`; share with the Wilson 95 % interval, margin = mean heat wins
minus losses per match with a bootstrap 95 % interval):

| Games (first side = the higher level) | n | W-L-D | Share [95 %] | Margin [95 %] |
|---|---|---|---|---|
| L2 v L1, level-3 circuit | 40 | 40-0-0 | 1.00 [0.91, 1.00] | +1.93 [+1.82, +2.00] |
| L2 v L1, level-1 circuit | 40 | 39-1-0 | 0.98 [0.87, 1.00] | +1.77 [+1.52, +1.95] |
| L3 v L2, level-3 circuit | 40 | 39-1-0 | 0.98 [0.87, 1.00] | +1.73 [+1.52, +1.90] |

Seat A against each level on its own circuit (20 matches per level, seeds 61101-61120):

| Seat A | L1 | L2 | L3 |
|---|---|---|---|
| camera + IMU reference (`builtin_players.OpenReference`) | 20/20 | 1/20 [0.01, 0.24], margin -1.40 | 2/20 [0.03, 0.30], margin -1.65 |
| practice pilot, mode strong | 20/20 | 9/20 [0.26, 0.66] | 2/20 [0.03, 0.30] |
| practice racer | 20/20 | 20/20 | 20/20 |

**The practice player** (`[devworld.practice_player]`, never an official level): the practice racer
(`practice_player/racer.py` + `racer_v1.npz`), a racing policy trained with PPO from scratch on GPU in a vectorised
copy of this world (`screen/pp_train/`), acro every 3 control steps, on its declared truth (its own drone's true
state, the true course and the nearest flying drone's true state); weights frozen. It flies every other drone in duel,
match, heat and race practice worlds. The variant `practice_pilot` (`partner.py`) is the camera reference's pilot on
its declared true state with fly commands: mode strong (default, `pilot.py`, up to 25 m/s), fair (on the player's
telemetry) or moderate (`moderate.py`, at most 6 m/s).

## Files

| File | What it is |
|---|---|
| `sport.toml` | rule book and deviations, formats, modes, timing, termination bounds, observation, rules, score, tiebreaks, exploits, reference hook, players, fairness, tasks, capabilities |
| `race.py` | the simulator: `Race` (one drone's world, vehicle, flight controller and judge; `snapshot` / `restore`), `Heat` (one world per seat on one clock), `Event` (rounds / heats, the duel's tiebreak chain), the circuit generator |
| `flyskill.py` | `FlyController`: the platform's `fly` (velocity loop, attitude from the thrust vector, throttle at the measured voltage) |
| `skill_api.py` | `FLY`: request ranges, measurement, tolerances (0.4 m/s + 25 % of the change, 8 degrees), feasibility |
| `plugin.py` | `Drone` (MatchBase over one `race.Event`); `AcroLayer` (low), `FlyLayer` (high); `scene()`, `spectator_scene()` / `spectator_state()`, `spec()` |
| `opponent_pilot.py` | the match's pilot: `PeerPilot`, and `ScriptedPilot` (unused) |
| `rl_pilot.py`, `rl/` | the match's L3 (private): `RLBrain`, numpy MLP inference, weights `rl/rl_pilot_v1.npz`; training code `screen/rl_train/` |
| `practice_player/` | `racer.py` + `racer_v1.npz` (the practice racer), `partner.py`, `pilot.py`, `moderate.py` (the `practice_pilot` variant); never in a task's sim, seat or practice tree |
| `looks.py` | display only: the venue, gate and quad look (visual geoms; the physics model is built from the undressed XML) |
| `builtin_players.py` | `Reference` (the camera-only pilot: maps the circuit from the FPV images on lap 1, tracks shutters and panels, flies a racing line from its state rolled forward over its own compute time), `OpenReference` (its decisions lowered to acro commands; with `truth` the truth-perception variant), `Random` |
| `lowlevel/` | `evaluator.py` (API test on requests from restored race states, competition test; the hidden requests are not distributed with this release), `reference/fly.py`, `boundary/fly.py`, `cases/`, `reference_results.json` |
| `seat/` | the Engineer toolkit: `toolkit.toml`, `lib/quad_model.py` |
| `screen/` | `rl_train/` (L3's training: vectorised world, PPO, equivalence and parity checks), `pp_train/` (the practice racer's training), `hooks.py`, `hooks_match.py`, `hooks_low.py`, `practice_player_hooks.py`, `pptrain_hooks.py`, `ladder_hooks.py` + `ladder_1106.json`, `tracking.py` (the fly controller's tracking, the basis of the fly limit), `reference.py` (the stage-5 reference hook) |
| `drill.py`, `drill_trial.json` | training-ground drills: capability diagnostics with the final program, never scored |
| `grade.py` | reward fields from final.json |
| `tests/` | `test_drone.py` (exploits E1-E24, B9, failsafe, safe action, bounds, practice player, peer pilot), `test_drill.py`, `test_series_stats.py`, `test_specleak.py` |
| `golden/` | golden replays recorded with built-in players (`tools/golden.py record`) |
| `series_stats.py` | the persistent series' statistics |
| `retest.toml`, `retest_metrics.py` | the checkpoint-evaluation configuration and metrics |
| `seed_commitments.json` | public commitments of the hidden seed set |
| `fullload.json` | full-load measurements |

## Running the checks

```bash
PYTHON=python3.12 tools/check drone                    # every stage (needs docker and the sport's image)
python3 -m core.testkit tests sports/drone/plugin.py   # generic tests + the exploit tests
python3 tools/golden.py replay drone                   # golden replays
python3 tools/play_local.py drone --format racing      # one in-process event of the built-in players
python3 tools/generate.py drone                        # generate the tasks
python3 sports/drone/lowlevel/evaluator.py record DIR  # the API cases (sport image, repo root): record, then
python3 sports/drone/lowlevel/evaluator.py make-cases DIR
```

## Revision history

- drone-race-22 (2026-11-05): collision names carry the gate's own 1-based number and the part (before, frames,
  stands and plates used a 0-based index); the standing gains `course_progress` next to `finished`. Play unchanged.
- drone-race-21b (2026-11-03): text only: the seat's mid-air text and the heat / race spec drop method advice.
- drone-race-21a (2026-11-03): every Engineer task prepares 1 h (was 30 min); the Athlete tasks keep 30 min.
- drone-race-21 (2026-11-03): the default practice player is the practice racer (RL policy, frozen weights); the
  scripted pilot of revision 19 is the variant `practice_pilot`. Practice only.
- drone-race-20 (2026-11-02): formats heat and race release-ready: obstruction by hovering, blocking a held-up drone,
  start-zone contacts without fault, cut-ins at fault, waiting before a shutter gate, heat ties by seeding; the
  reference passes slower drones and leaves 3 s apart.
- drone-race-19 (2026-11-02): the practice player is the camera reference's pilot on its declared true state.
- drone-race-18 (2026-11-02): in flight the observation carries `gates_passed` and `next_gate`.
- drone-race-17 (2026-11-02): /spec `cameras` gives the FPV camera's mount, never its world pose (core 0.5.15).
- drone-race-16 (2026-11-02): the racing score is the best round's course progress (was the number of finished
  rounds).
- drone-race-15 (2026-11-01): the camera + IMU reference improved (ceiling-light velocity, gate-edge tracking, loop
  closure, `PassCounter`); also the match's L1 and L2.
- drone-race-14 (2026-11-01): the telemetry of a real flight controller (no position or velocity: IMU, attitude
  estimate); in-flight timing at gate 1 only; format heat.
- drone-race-13 (2026-10-31): the reference retuned for real time (also the match's L1 and L2).
- drone-race-12 (2026-10-31): real time x1; the every-step camera; the players' FPV scene `race.camera_lite`.
- drone-race-11 (2026-10-24): the peer pilot's FPV image is the one a player's observe delivers (core 0.4.7).
- drone-race-9 (2026-10-21): the match's opponent is the peer pilot (levels by pace); the low level's failsafe;
  declared safe actions, termination bounds and camera latency; practice worlds for the duel and the match with the
  practice player.
- drone-race-8 (2026-10-18): open robot control at the low level.
- drone-race-7 (2026-10-15): the duel, the four-drone race and the match fly one shared airspace (mid-air collisions
  with a referee's fault call).
- drone-race-6 (2026-10-14): the fly limit from the vehicle; the venue look.
- drone-race-5 (2026-10-14): a realistic vehicle and F9U-sized circuits.
