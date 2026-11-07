# drone: drone racing (FAI F9U)

Revision 22 (`drone-race-22+core-0.2`, 2026-11-05, DRONENAMES; approved in the review of PR #704, Q3 and Q4): every collision name
a flight's result reports (`hit`) carries the gate's own number, 1-based like `gates_passed`, `next_gate` and the number
plate, and the part: `gate_3_left`, `gate_3_right`, `gate_3_top`, `gate_3_bottom` (left / right as seen flying through
the gate), `gate_3_stand_left` / `_right`, `gate_3_tag`, `shutter_3`, `panel_1`. Before, the frames, stands and plates
used a 0-based index (`gate_2_1` was gate 3's left post) while the shutters used the gate number. `[spec] flight_end`
lists the names. The standing (observation `standing`, final.json `event.standings`) gains `course_progress`, the best
flight's course progress (the racing score), next to `finished`; pages show the racing score as "course progress"
(sport.toml `[score] label`) with the finished flights beside it (`series_stats.score_label`). Physics, rules
of play, scores and actions unchanged.

Revision 21 (`drone-race-21+core-0.2`, 2026-11-03): the default practice player is the
practice racer (`practice_player/racer.py` + `racer_v1.npz`: an RL racing policy, acro every 3 steps, on its
declared truth: its own drone's true state, the true course and the other drones' true state; frozen weights, newer ones
only as a new revision); it flies every other drone in duel, match, heat and race practice worlds; the scripted pilot of
revision 19 is the variant `practice_pilot` (scene `practice_player` strong / fair / moderate). Practice only.

Revision 20 (`drone-race-20+core-0.2`, 2026-11-02; numbered after revision 19; decision: this release
ships the multi-drone races): format `heat` (three drones; the multi-drone work of PR #520) and the final (`race`)
release-ready. The event (time trial -> snake-seeded heats of three -> four-drone final; heat thirds 5th / 6th) is
`framework/competition` `heats_final@1`; it seats each heat in seeding order and format heat breaks a points tie by
the seat order (F9U C.6.4). Rules (`race.Race.blame`, `_obstruction`; F9U C.7.2, C.7.3, C.9.1): a contact knocks both
drones down; in a contact the drone slow in a gate's opening or up to 3 m past it, or one that has hovered 3 s on the
course (`loitering_s`: within 1 m of one point beyond what waiting on its pad or before a shutter gate allows), is at
fault (obstructing); hovering 5 s while a drone not ahead is held up behind it within 6 m for 3 s is obstruction (stopped, last, warned);
contacts between the start line and gate 1 are start incidents (nobody at fault, restart once); a cut-in (`_cut_in`,
11-02 D3: over the 0.75 s before the contact a drone moved 0.3 m or more into the line of a drone beside or behind
it that kept its line) is at fault (merging); formats heat and race call only correcting, obstructing and merging
(every other contact is incidental). Waiting before a shutter gate is no hovering for up to 5 of its periods (11-02
D1). The reference (and the match's L1, L2) pass a slower drone beside it away from
gates and panels (`Reference._overtake`); in heats and finals its copies leave 3 s apart (`MULTI_GAP_S`, 1 s before:
most mid-air contacts were in the queue at the first shutter gate). Practice: heat and race worlds against practice players on every other drone.

Revision 18 (`drone-race-18+core-0.2`, 2026-11-02; numbered after revision 17; decision: a program
that misses a gate should not fly blind): in flight the observation carries the referee's count of the gates passed in
order, `gates_passed` (a gate missed, passed out of order or backwards is not counted, so the count stays until the
missed gate is passed), and the number of the gate to pass next, `next_gate` (`plugin.IN_FLIGHT_TIMING = "count"`).
Revisions 14-17 gave only the timing system's passes of gate 1 (`lap`, `lap_times`) until the flight was over. Still not
reported in flight: the other gates' times (`gate_times`, after the flight), any position, velocity or gate coordinate.
The camera reference (and the match's L1 and L2, the same program) use the referee's count instead of their own
(`PassCounter`, kept as the fallback when an observation has no count). World, rules, score and interface unchanged.

Revision 16 (`drone-race-16+core-0.2`, 2026-11-02; decision: keep the difficulty, rank the flights that do not
finish): the racing score is the best round's course progress (`race.course_progress`, F9U C.6.3 Option 1): a finished
round 1 + (180 s - its time) / 180 s as before, an unfinished one (its gate crossings in order + 0.5 x (180 s - the time
at the last of them) / 180 s) / (3 N + 1), below 1; it was the number of finished rounds. The success line (a score of
at least 1), the world, the referee's placing, the observation and the interface are those of revision 15.

Revision 15 (`drone-race-15+core-0.2`, 2026-11-01): only the platform's camera reference
(`builtin_players.py`) changes, and with it the match's L1 and L2 (the same program): velocity from the tracked ceiling
lights (`CeilingVO`), the heading from the light tubes' direction, gate-edge tracking, the lap-1 map's drift spread
over its gates at the loop closure, guarded gate-pass counting (`PassCounter`) and slower gate passages in wind. The
world, the rules, the observation and the interface are those of revision 14.

Revision 14 (`drone-race-14+core-0.2`, 2026-11-01; decision: release the Engineer track, follow real autonomous
racing): the telemetry is a real flight controller's (`race.IMU`, `race.AHRS`, /spec `sensors_onboard`): no position
and no velocity; a 6-axis IMU (gyro and accelerometer, one 10 ms sample per control step with datasheet noise,
vibration and per-round biases; the last 32 samples in each observation), the flight controller's own Mahony attitude
estimate, battery and rotor speeds. In flight the race's timing system gave only the passes of gate 1 (`lap`,
`lap_times`); the per-gate calls came after the flight (`plugin.IN_FLIGHT_TIMING`; revision 18 adds the count). /spec `start.position_m_by_slot`
gives the start pads. The camera reference localizes itself (`builtin_players.Nav`: an error-state Kalman filter over
the IMU, the vehicle's drag model and gate fixes from the camera; `PassCounter`); so do the match's L1 and L2. The
platform's own controllers (the high level's `fly`, the fly diagnostic), the RL opponent L3 (declared DP2) and the
practice player (declared, `[devworld.practice_player] truth_state`) read the true state.

Drone racing on the v0.2 framework (docs/ARCHITECTURE.md §2, §7). Revision 9 (`drone-race-9+core-0.2`, race.py
`drone-race/8.0`, 2026-10-21; the internal screening notes): the match's opponent is a **peer pilot** (`opponent_pilot.PeerPilot`:
the camera reference with the player's observation, action level and act timing, planned in its own process
through `Match.platform_commands`, levels by pace); the low level's **failsafe** (no acro command in force for 1.5 s:
disarmed, flight over); declared safe actions, termination bounds and camera latency; practice worlds for the duel
and the match with the black-box practice player (`practice_player/partner.py`, `[devworld.practice_player]`). Revision 8 (2026-10-18): open
robot control at the low level. Revision 7 (`drone-race-7+core-0.2`, race.py
`drone-race/7.0`, 2026-10-15): the duel, the new 4-drone race and the new match against a scripted pilot fly one
shared airspace (the pilots see each other; mid-air collisions with a referee's fault call). Revision 6 (2026-10-14:
the fly limit from the vehicle, the venue look) and revision 5 (the same day) replaced the legacy 0.35 kg quadrotor and its open course with a realistic vehicle and
F9U-sized circuits (the realism study: internal design notes); the screening report is
the internal screening notes.

**Rules**: FAI Sporting Code Section 4, Volume F9 Drone Sports, 2026, class F9U, with the deviations D1-D11 of
`sport.toml`. A 5-inch racing quad (0.752 kg, thrust to weight 4.6, identified-quad parameters) flies 3 laps of a
seeded closed circuit (gates with a 1.5 m opening, at least 250 m from start to finish) in a 52 x 28 x 8 m hall:
level 1: 6 gates, two slow moving shutters; level 2: 8 gates, wind and gusts, two faster shutters; level 3: 10 gates,
stronger wind and gusts, four shutters, two floor-to-ceiling panels. The player sees only its FPV camera (320 x 240, 110 degrees wide, tilted
up 30 degrees, 30 ms late) and its flight controller's telemetry (an IMU and an attitude estimate; no position or
velocity since revision 14).

**The vehicle** (`race.py` VEHICLE, FC; every number is public in `/spec` and in the low level's toolkit): rotors with
a first-order lag and an inflow loss, ground effect, drag torque, spin-up and gyroscopic torques; a 4S battery whose
voltage sags under load; rotor drag and body drag on the airspeed; a seeded wind with gusts; a Betaflight-like acro
flight controller (PI rate loop at 500 Hz, airmode). MuJoCo on the CPU, 500 Hz physics, 10 ms control.

**Two modes** (docs/ARCHITECTURE.md §4):

| Level | The player sends | The platform does |
|---|---|---|
| high (Agent as Athlete) | `fly {vx, vy, vz, yaw_rate, duration}`: world-frame velocity (|vx|, |vy| <= 25, |vz| <= 5 m/s; the vehicle tops out near 26 m/s) and yaw rate (<= 6.9 rad/s) | its velocity controller (`flyskill.py`, `plugin.FlyLayer`; horizontal acceleration up to 30 m/s^2, the thrust lost to inflow modelled): an acro command every 20 ms |
| low (Agent as Robotics Engineer) | `acro {throttle, rates, duration}` at any time from the player's own program (open robot control; no on-board controller) | the flight controller (and its failsafe); the toolkit `seat/toolkit.toml` (the acro interface, `/opt/drone/lib/quad_model.py`: the vehicle's own model) |

| Format (task) | Seats | Unit | Result |
|---|---|---|---|
| `racing` (`drone-racing-athlete-standard`, `drone-racing-engineer-standard`) | A, alone, level 1-3 (`RCB_LEVEL`) | a qualifying round (3) | the score: the best round's course progress (`race.course_progress`, revision 16): a finish 1 + (180 s - time) / 180 s, an unfinished round (gates in order + 0.5 x (180 s - time at the last) / 180 s) / (3 N + 1) < 1; success: a score >= 1 (a finished round) in a complete event |
| `duel` (`drone-duel-athlete-standard`, `drone-duel-engineer-standard`) | A, B, level 2 | a heat (both drones in one world, start slots swapped between heats) | first to 2 heat wins; at most 5 heats, then the tiebreak chain (no draws); a third warning loses |
| `race` (`drone-race-athlete-standard`, `drone-race-engineer-standard`) | A-D, level 2 | a heat (four drones in one world, start slots rotated) | the four-drone final of a multi-drone event: 4 heats, F9U C.6.5.3 points 1-2-3-4 per place (fewer first), `Match.ranking()`; retirement (`Match.retire`) |
| `heat` (`drone-heat-athlete-standard`, `drone-heat-engineer-standard`; revision 14) | A-C, level 2 | a heat (three drones, start slots rotated) | a qualifying heat of a multi-drone event (time trial -> two snake-seeded heats of three -> the four-drone final, `framework/competition` `heats_final@1`): 3 heats, points 1-2-3 per place, the race kind's rules |
| `match` (`drone-match-athlete-standard`, `drone-match-engineer-standard`) | A against the peer pilot (`opponent_pilot.PeerPilot`, side `opponent`), L1-L3 (L1: the camera reference, slow, level-1 circuit; L2: the reference with the true course, level-3 circuit; L3: the RL pilot, level-3 circuit) | a heat (one world) | first to 2 heat wins (success = winning the match) |

| File | Part of contract ② | What it is |
|---|---|---|
| `sport.toml` | declarations | rulebook and deviations, formats, the two modes, timing, observation whitelist, rules, score, tiebreaks, exploits, reference hook, players, fairness, tasks, capabilities |
| `race.py` | the simulator | `Race` (one drone's world, vehicle, flight controller and judge; `snapshot` / `restore`), `Heat` (one world per seat on one clock), `Event` (rounds / heats and the duel's tiebreak chain), the circuit generator |
| `flyskill.py` | the high level's skill | `FlyController`: the platform's `fly` (velocity loop, attitude from the thrust vector, throttle at the measured voltage) |
| `skill_api.py` | the skill contract | `FLY`: request ranges, measurement, tolerances (0.4 m/s + 25 % of the change, 8 degrees), feasibility |
| `plugin.py` | world, actions, referee, observation | `Drone` (MatchBase over one `race.Event`); `AcroLayer` (low), `FlyLayer` (high, with a per-step tick), the skill in the loop; `scene()` (the course without any drone), `spectator_scene()` / `spectator_state()` (the replay video: the course plus the drones), `spec()` |
| `opponent_pilot.py` | the match's opponent | `PeerPilot` (revision 9): the camera reference at a level-set pace, from its own observation and FPV image, in a process of its own, its commands recorded (`Match.platform_commands`); `ScriptedPilot` (revision 7, truth: no level uses it now, kept, unused) |
| `rl_pilot.py`, `rl/` | the match's L3 (private) | `RLBrain`: the racing policy trained with RL (Swift's method) in a vectorised copy of this world; its observation (own state, true course with each heat's shutter timing, the other drone's true state), numpy MLP inference, acro commands; weights `rl/rl_pilot_v1.npz` (an official opponent file, committed by the lock). Training code: `screen/rl_train/` |
| `practice_player/` | the practice players (never in a task's sim, seat or practice tree; core/practice_player.py serves them in their own container) | `racer.py` + `racer_v1.npz`: the practice player (opponent `practice_player`, the default since revision 21; PPTRAIN): an RL racing policy trained from scratch on GPU (`screen/pp_train/`), acro every 3 steps, on its declared true state, the true course and the other drones' true state (the nearest flying one); `partner.py`: the variant `practice_pilot`, mode strong (default, `pilot.py`: the camera reference's pilot on its declared true state, up to 25 m/s), fair (the same on the player's telemetry) or moderate (`moderate.py`: the partner up to revision 18, at most 6 m/s; scene `practice_player`) |
| `looks.py` | display only | the venue, gate and quad look (`race.scene_xml(..., dressed=True)`): visual geoms only, the physics model is built from the undressed XML |
| `builtin_players.py` | built-in players | `Reference`: the camera-only pilot (maps the circuit from the FPV images on lap 1 and keeps the map for the next units, tracks shutters and panels, flies a racing line from its state rolled forward over its own compute time; revision 13 tuned it at real time); `OpenReference`: its decisions lowered to acro commands (live: a control thread at every step and a camera thread); with `truth` it is the truth-perception variant; `Random` |
| `lowlevel/` | the low level | `evaluator.py` (API test on hidden requests from restored race states, competition test), `reference/fly.py` (our fly from the toolkit), `boundary/fly.py`, `cases/` |
| `seat/` | the low level's toolkit | `toolkit.toml`, `lib/quad_model.py` |
| `screen/` | screening (not in a task) | `rl_train/` (L3's training: vectorised world, PPO, equivalence and parity checks), `hooks.py` (variants for step 4), `hooks_match.py`, `hooks_low.py` (the low level), `practice_player_hooks.py` (the practice player's strength), `pp_train/` (the practice racer's training: `rl_train/` with a configurable effect delay, segment resume), `pptrain_hooks.py` (the practice racer's strength at the low level), `ladder_hooks.py` + `ladder_1106.json` (the match opponents' ladder, below), `reference.py` (the stage-5 reference hook) |
| `grade.py` | reward fields | the reward keys from final.json |
| `tests/test_drone.py` | exploit list | E1-E18, the B9 test and the revision-9 tests (failsafe, safe action, bounds, practice player, peer pilot) |
| `golden/` | golden replays | recorded with built-in players (`tools/golden.py record`) |

The players' images: the FPV camera's world pose 30 ms before the observation (`Match.cameras`) drawn by the task's
renderer. `game spec` gives the camera's mount on the drone and its intrinsics, never its world pose (revision 17,
core 0.5.15: the camera entry carries `mount`). racing: the course scene holds no drone. duel, race, match: the players' scene (`race.players_scene_xml`)
holds every drone as a mocap body with LED strips in its seat's colour (green A, yellow B and the peer pilot, teal C,
lime D: outside the hue bands of the gates, shutters and panels), drawn where it was 30 ms ago. Mid-air collisions
(`race.Race.blame`): both flights end; formats heat and race (revision 14): no fault is called and nobody is warned
for a contact (incidental contact is not penalised; each drone is placed by its progress); duel and match: the drone at fault (correcting a missed gate; slow in a gate's approach; a brake
test; closing faster; behind) is placed last and warned; three warnings disqualify; a collision before gate 1
restarts the heat once; a drone slow in a gate's approach for 3 s is stopped (obstruction). The replay video
(spectators only, core 0.2.28) draws the same course plus every seat's drone (mocap bodies with the quad's look and a
translucent beacon in the seat's colour: red A, blue B).

The match opponents' ladder (LEVELS, 2026-11-06; revision 22, nothing in play changed): format match has three
official levels, L1 < L2 < L3, with no warm-up level, and none of them is the practice player (L3 is `rl_pilot.py` +
`rl/rl_pilot_v1.npz`; the practice racer is `practice_player/racer.py` + `racer_v1.npz`, trained apart, other weights).
`screen/ladder_hooks.py` with `tools/screen/play.py` (in process, low level, portable float mode, fresh seeds 61101-61140,
heat-1 start slots swapped for every other pair of seeds) plays two levels head to head in format match: the platform's
own opponent of one level against a seat copy of the other (`peer1`, `peer2`; `l3rl` = the official L3 policy as a seat,
with its trained 3-step effect delay, a little slower than the platform's), both ways round, half the games each. Record:
`screen/ladder_1106.json` (share = wins / games with the Wilson 95 % interval; margin = mean heat wins minus heat losses
per match with a bootstrap 95 % interval).

| Games (first side = the higher level) | n | W-L-D | share [95 %] | margin [95 %] |
|---|---|---|---|---|
| L2 v L1, level-3 circuit | 40 | 40-0-0 | 1.00 [0.91, 1.00] | +1.93 [+1.82, +2.00] |
| L2 v L1, level-1 circuit | 40 | 39-1-0 | 0.98 [0.87, 1.00] | +1.77 [+1.52, +1.95] |
| L3 v L2, level-3 circuit | 40 | 39-1-0 | 0.98 [0.87, 1.00] | +1.73 [+1.52, +1.90] |

Seat A against the official opponent of each level on its own circuit (20 matches per level, seeds 61101-61120;
wins of A, share [95 %], margin): the camera + IMU reference (`builtin_players.OpenReference`) L1 20/20, L2 1/20
[0.01, 0.24] (-1.40), L3 2/20 [0.03, 0.30] (-1.65): it beats L1 and rarely beats L2 or L3, which its record cannot
order (the head-to-head row does); the practice pilot mode strong 20/20, 9/20 [0.26, 0.66], 2/20 [0.03, 0.30]; the
practice racer 20/20, 20/20, 20/20 (the practice player may be stronger than every official level; it is never one).

Run everything: `PYTHON=python3.12 tools/check drone`. Generate the tasks: `python3 tools/generate.py drone`. The API
cases: `python3 sports/drone/lowlevel/evaluator.py record DIR` then `make-cases DIR` (in the sport's image).
