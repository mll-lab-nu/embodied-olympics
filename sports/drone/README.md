# drone: drone racing (FAI F9U)

Drone racing on the v0.2 framework (docs/framework_zh.md §4.2, §8). Revision 7 (`drone-race-7+core-0.2`, race.py
`drone-race/7.0`, 2026-10-15): the duel, the new 4-drone race and the new match against a scripted pilot fly one
shared airspace (the pilots see each other; mid-air collisions with a referee's fault call). Revision 6 (2026-10-14:
the fly limit from the vehicle, the venue look) and revision 5 (the same day) replaced the legacy 0.35 kg quadrotor and its open course with a realistic vehicle and
F9U-sized circuits (the realism study: review-notes `screening/dronereal_zh.md`); the screening report is
`docs/screening/drone.md`.

**Rules**: FAI Sporting Code Section 4, Volume F9 Drone Sports, 2026, class F9U, with the deviations D1-D11 of
`sport.toml`. A 5-inch racing quad (0.752 kg, thrust to weight 4.6, identified-quad parameters) flies 3 laps of a
seeded closed circuit (gates with a 1.5 m opening, at least 250 m from start to finish) in a 52 x 28 x 8 m hall:
level 1: 6 gates, two slow moving shutters; level 2: 8 gates, wind and gusts, two faster shutters; level 3: 10 gates,
stronger wind and gusts, four shutters, two floor-to-ceiling panels. The player sees only its FPV camera (320 x 240, 110 degrees wide, tilted
up 30 degrees, 30 ms late) and its own telemetry.

**The vehicle** (`race.py` VEHICLE, FC; every number is public in `/spec` and in the low level's toolkit): rotors with
a first-order lag and an inflow loss, ground effect, drag torque, spin-up and gyroscopic torques; a 4S battery whose
voltage sags under load; rotor drag and body drag on the airspeed; a seeded wind with gusts; a Betaflight-like acro
flight controller (PI rate loop at 500 Hz, airmode). MuJoCo on the CPU, 500 Hz physics, 10 ms control.

**Two modes** (docs/framework_zh.md §6.3):

| Level | The player sends | The platform does |
|---|---|---|
| high (Agent as Athlete) | `fly {vx, vy, vz, yaw_rate, duration}`: world-frame velocity (|vx|, |vy| <= 25, |vz| <= 5 m/s; the vehicle tops out near 26 m/s) and yaw rate (<= 6.9 rad/s) | its velocity controller (`flyskill.py`, `plugin.FlyLayer`; horizontal acceleration up to 30 m/s^2, the thrust lost to inflow modelled): an acro command every 20 ms |
| low (Agent as Robotics Engineer) | `fly` calls, lowered by the player's own `/app/output/skill/fly.py` (the skill in the loop); raw `acro {throttle, rates, duration}` only while not flying | the flight controller; the toolkit `seat/toolkit.toml` (the acro interface, `/opt/drone/lib/quad_model.py`: the vehicle's own model) |

| Format (task) | Seats | Unit | Result |
|---|---|---|---|
| `racing` (`drone-racing-wallclock-program-standard`, `...-lowlevel-standard`) | A, alone, level 1-3 (`RCB_LEVEL`) | a qualifying round (3) | rounds finished (success: >= 1 in a complete event); ranked by `best_time_s`, then 2nd, 3rd, `best_gates` |
| `duel` (`drone-duel-wallclock-program-standard`, `...-lowlevel-standard`) | A, B, level 2 | a heat (both drones in one world, start slots swapped between heats) | first to 2 heat wins; at most 5 heats, then the tiebreak chain (no draws); a third warning loses |
| `race` (`drone-race-wallclock-program-standard`, `...-lowlevel-standard`) | A-D, level 2 | a heat (four drones in one world, start slots rotated) | 4 heats, F9U C.6.5.3 points 1-2-3-4 per place (fewer first), `Match.ranking()`; retirement (`Match.retire`) |
| `match` (`drone-match-wallclock-program-standard`, `...-lowlevel-standard`) | A against the scripted pilot (`npc.py`, side `opponent`), level 1-3 | a heat (one world) | first to 2 heat wins (success = winning the match) |

| File | Part of contract ② | What it is |
|---|---|---|
| `sport.toml` | declarations | rulebook and deviations, formats, the two modes, timing, observation whitelist, rules, score, tiebreaks, exploits, reference hook, players, fairness, tasks, capabilities |
| `race.py` | the simulator | `Race` (one drone's world, vehicle, flight controller and judge; `snapshot` / `restore`), `Heat` (one world per seat on one clock), `Event` (rounds / heats and the duel's tiebreak chain), the circuit generator |
| `flyskill.py` | the high level's skill | `FlyController`: the platform's `fly` (velocity loop, attitude from the thrust vector, throttle at the measured voltage) |
| `skill_api.py` | the skill contract | `FLY`: request ranges, measurement, tolerances (0.4 m/s + 25 % of the change, 8 degrees), feasibility |
| `plugin.py` | world, actions, referee, observation | `Drone` (MatchBase over one `race.Event`); `AcroLayer` (low), `FlyLayer` (high, with a per-step tick), the skill in the loop; `scene()` (the course without any drone), `spectator_scene()` / `spectator_state()` (the replay video: the course plus the drones), `spec()` |
| `npc.py` | the match's opponent | `ScriptedPilot`: the reference's line with the true course, a level-set pace, traffic rules (keeps clear, passes, gives way) |
| `looks.py` | display only | the venue, gate and quad look (`race.scene_xml(..., dressed=True)`): visual geoms only, the physics model is built from the undressed XML |
| `builtin_players.py` | built-in players | `Reference`: the camera-only pilot (maps the circuit from the FPV images on lap 1, tracks shutters and panels, flies a racing line); with `truth` it is the truth-perception variant; `Random` |
| `lowlevel/` | the low level | `evaluator.py` (API test on hidden requests from restored race states, competition test), `reference/fly.py` (our fly from the toolkit), `boundary/fly.py`, `cases/` |
| `seat/` | the low level's toolkit | `toolkit.toml`, `lib/quad_model.py` |
| `screen/` | screening (not in a task) | `hooks.py` (variants for step 4), `reference.py` (the stage-5 reference hook) |
| `grade.py` | reward fields | the reward keys from final.json |
| `tests/test_drone.py` | exploit list | E1-E12 and the B9 test |
| `golden/` | golden replays | recorded with built-in players (`tools/golden.py record`) |

The players' images: the FPV camera's world pose 30 ms before the observation (`Match.cameras`) drawn by the task's
renderer. racing: the course scene holds no drone. duel, race, match: the players' scene (`race.players_scene_xml`)
holds every drone as a mocap body with LED strips in its seat's colour (green A, yellow B and the scripted pilot, teal C,
lime D: outside the hue bands of the gates, shutters and panels), drawn where it was 30 ms ago. Mid-air collisions
(`race.Race.blame`): both flights end; the drone at fault (correcting a missed gate; slow in a gate's approach; a brake
test; closing faster; behind) is placed last and warned; three warnings disqualify; a collision before gate 1
restarts the heat once; a drone slow in a gate's approach for 3 s is stopped (obstruction). The replay video
(spectators only, core 0.2.28) draws the same course plus every seat's drone (mocap bodies with the quad's look and a
translucent beacon in the seat's colour: red A, blue B).

Run everything: `PYTHON=python3.12 tools/check drone`. Generate the tasks: `python3 tools/generate.py drone`. The API
cases: `python3 sports/drone/lowlevel/evaluator.py record DIR` then `make-cases DIR` (in the sport's image).
