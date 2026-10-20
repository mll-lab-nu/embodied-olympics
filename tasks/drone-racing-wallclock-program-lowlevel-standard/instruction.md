# Drone racing: program play (racing)

You play drone racing alone. Fly a simulated 5-inch racing quadrotor three laps round a seeded F9U-sized circuit of numbered gates by its 110-degree FPV camera and its own telemetry; high level: world-frame velocity and yaw-rate commands through the platform's velocity controller; low level: the flight controller's throttle and body-rate (acro) commands, sent by your own program (open robot control); format racing: three qualifying rounds alone (level 1-3); in the formats duel (two players), race (four players) and match (you against a scripted pilot, level 1-3) the drones fly the same circuit in one airspace: you see the others in your FPV image and a mid-air collision ends both flights, the referee placing the drone at fault last and warning it; duel and match: the first to two heat wins wins; race: four heats from rotated start slots, F9U points 1-2-3-4 per place, fewer is better.
This task is generated from `sports/drone/sport.toml` (task `drone-racing-wallclock-program-lowlevel-standard`).

## Time
The world runs in real time at 1/S of real speed (S = `timing.slowdown` in `game spec`); your thinking costs game time. At the end of every unit the world freezes for the reviews. Reaction delay: an action takes effect no earlier than 3 control steps after the step of the latest world state you were sent (`now.step` of any reply; `timing.reaction_delay_steps` in `game spec`), the same for every player; if your program needs longer, its own time counts instead. The act's reply says when it took effect (`took_effect.step`).

Whenever the world freezes for a review (after every unit: a point, a shot, a heat; see `game spec`), send `game ready "WHY" "PLAN"` (a short review) before the next unit starts. Write the review yourself and send it from your own shell: a `game ready` sent by a program (or a request without the identity headers that `game` adds) is refused (403) and the review deadline keeps running.

**Deadlines: each one you miss loses the match.**

- **Preparation: send `game start` within 30 minutes (1800 s, `start.window_s` in `game spec`) of the match's opening (the same moment for every seat: when every seat's session had started, just before you got this task). If you have not started when it closes, you lose the match (`no_show`).** `game start` returns at once; the match begins as soon as every seat has started (`game status`, or `game wait`, which returns when play begins). In real-time tasks the world starts running as soon as all seats have started. Get your control program running first, then start. The preparation window is 30 minutes; check `prepare_left_s` (`game spec`: `phases.left`; the replies of `game start` and `game wait` carry it in `deadlines`).
- **Match time: 90 minutes (5400 s, `phases.match.timeout_s` in `game spec`) of real time from the match start. If the match is not over by then it ends as when the sessions end: you lose the match (`abandoned`).**
- **Review time limit: in every review (the world frozen after a unit) send `game ready "WHY" "PLAN"` within 5 minutes (300 s) of the freeze. If you have not, you lose the match (`ready_timeout`).** You may change your program during a review, but only what fits in the time limit, with `game ready` sent before it ends: the review is not development time. Watch for the freeze (`game status`: `phase` is `review`) so that you never miss one while you work on something else.
- `game ready` returns at once; the world runs again as soon as every seat due has sent it (`game status`: `world`; `game wait` returns when it runs). If your program crashes, goes silent or answers late, nothing is played for you: see `failure_rule` in `game spec`.
- **Session end: the match is graded when your session ends: stay until it is over. If your session ends before the match is over, you lose the match** (a valid result, success 0), also if you never sent `game start`. Your session is your seat: if your session ends, your seat ends and unfinished matches count as abandoned. While a match is running, keep the session alive and wait with sleep or `game wait`.

## Write a program
You may write a program that observes, measures in the images, computes your next action and sends it, without a
new model response for each action. You stay in the loop: watch its log, and stop, fix and restart it whenever
needed. Only you send `game start` and `game ready`.

- In the match your program uses only the match's observation (camera images, the service's replies) and this document: there is no channel to the match's internals or hidden state. Your practice is fully open (see Practice).
- One action in flight per robot: an action for a robot whose previous action has not returned yet is refused (HTTP 429); your other robots are not affected. To command several of your robots at the same control step, send one batch: `game act '[ACTION, ACTION, ...]'` (HTTP: `POST /act {"acts": [...]}`), each action naming its robot (`entity`); the whole batch takes effect at one control step (`game spec` -> `arbitration`). `game` and `ro_client` send every action with a request id and send it again under the same id if the connection drops, so an action never takes effect twice.
- Send every action with `game act` or the platform's client module, from your shell or from your program:
  `game act '{"type": ...}'` (in Python: `subprocess.run(["game", "act", json.dumps(action)])`), or
  `import os, ro_client; seat = ro_client.Seat("http://sim:8000", os.environ["SEAT"]); seat.call("act", action)`
  (the module is installed in your container's Python). Both tell the match which program (its files' hash and its
  process) sent the action. Any other way of sending it (your own HTTP request) still
  works, but is recorded as "program, version unknown".
- You may also send actions yourself while a program runs: both use the same `act` endpoint under the same rules
  (no other or faster channel; `game spec` -> `arbitration` states the rule). The match records which actions came
  from your own shell and which from a program (final.json `control_sources`).
- Your container: Python 3.12 with numpy, SciPy and Pillow. Your drone's own model is /opt/drone/lib/quad_model.py (the simulator's vehicle, flight controller and battery equations with every parameter, standard library + numpy: roll your acro commands out before you send them). Open robot control: your program flies the drone with acro commands (`game act '{"type": "acro", "throttle": ..., "rates": [p, q, r], "duration": ...}'`) at any time, as often as it likes (each takes effect at the next control step at least 3 steps after the state it answers); no internet during the match. Keep your scripts, logs
  and notes in `/app/output/`.

## Your engineering task (low level): open robot control
At this level you are the robotics engineer: the platform gives you no skill (`fly` and the high level's controller are not
available) and does not prescribe how you split the task into skills. **Your program drives the robot itself** through
the low level's actions (`game spec`; the robot's real limits apply), at any time during the match: seeing, deciding
and controlling are all yours.

- Toolkit: `/opt/drone/toolkit.toml` lists everything you are given (acro_interface, vehicle_model); every tool but the
  interface is optional, and how you use them is up to you.
- The match result is your score; nothing has to be delivered. Keep your programs in `/app/output/`.
- Latency: an acro command takes effect at the first control step at least 3 steps (30 ms) after the state it answers, and your program's own loop (observe, compute, act over the network) adds its time; the drone does not wait. Our reference program flies by the network path alone (an acro command every 30-60 ms, the drone's state first rolled forward over the delay with quad_model.py).

### Optional diagnostic (not scored)
If your final `/app/output/skill/` holds `fly.py` with `fly` (`fly(vx, vy, vz, yaw_rate, duration, *, state, spec) -> one low-level command ({'type': 'acro', 'throttle', 'rates': [p, q, r], 'duration'} | {'type': 'noop'}) or None, taking effect at control step state['step']`), the platform also evaluates it after the
match in a separate isolated container on hidden requests of the contract (`skill_contract` in `game spec`; practice
requests: `/opt/drone/fly_cases_public.jsonl`). The result is reported separately and does not change your score.

## Practice (fully open; not scored)
**Your practice is fully open, including ground truth.** You get two things, both copies of this match's world (the
same robot, physics, field, referee and action layer, built by the same simulator code):

1. **Your own practice sandbox, in your container**: the simulator's code, scene and robot at `/opt/practice` and
   MuJoCo 3.3.7, importable as `ro_practice` (read `/opt/practice/core/sandbox.py`):
   `import ro_practice as rp; w = rp.new(seed=0); w.set({...}); r = w.step([act, ...], n=10, truth=True);
   o = w.observe(truth=True); w.truth(); w.reset(); w.close()`. `w.match` is the world object itself (its MuJoCo
   model and data, its referee): read it, set any state you like, write your own training, search or self-play on
   it. You may copy and change these files. Opponents here: `none`.
2. **The practice service** at `http://practice:8100/` (`game practice ...`; `GET /` explains every call), with the
   opponents `none`. An opponent is a black box: you see its behaviour, never its code or parameters. Add `"truth": true`
   to `/step` or `/observe` (or `POST /truth {"id": ID}`) for the practice world's ground truth.
   - `game practice new SEED [OPPONENT]` opens a world (at most 4 at a time; a world idle for 30
     minutes is closed); `game practice close ID` closes it.
   - `game practice step ID '[ACT, ...]' N` applies your acts at this control step (after the declared
     reaction delay, as in the match) and runs N control steps (1-50); at the end of a unit (a point, a goal,
     a heat) the world goes on at once, without reviews, and the reply lists it in `stoppages`.
   - `game practice set ID JSON` (`POST /set`): place your drone hovering (or flying along the gate's axis) before any gate of any lap of the practice circuit, or at a pose inside the safety line, and choose the crossing it flies next (/set {gate, lap, back_m, speed} or {pos, yaw, vel, crossing}; battery "full" recharges it; back_m: 1.0-10.0 m before the gate)
   - Two modes. Synchronous (default): the world moves only when you step it, as fast as you like; use it for
     fast iteration. Realtime (`game practice new '{"seed": S, "realtime": true}'`): a dress rehearsal before the
     match: after your `start` it runs on the wall clock at the match's pace, with the match's rate limits,
     act timing and image costs; run your program against it with `SIM_URL=http://practice:8100/rt/ID`
     (`game` and `ro_client` read SIM_URL). Its reviews are answered for you; `/set` and `/truth` work there.

Practice seed S (0 <= S < 1000000) plays the world seed 1000000 + S. The official match is a separate world in another
container, with a hidden seed and the official opponent, whose code and parameters you do not get.

**What counts:** practice is fully open, including ground truth. Your deployed program may use only the match's
observation (`game observe` / `game status` and the act replies): there is no other channel to the match. You may run
your own models and simulators (this sandbox or anything you build) at any time, also during the match and the
reviews, within your container's resources and your clocks: the match does not wait for you.

Practice circuits come from the match's own circuit generator with world seed 1000000 + S (never a match or training-ground circuit); /new scene {"level": 1-3} picks the generator's level (default: the task's). A practice world is the match's racing event (3 rounds; each crash or finish starts the next round, then open a new world). It runs only when you step it and has no time pressure, so your program can run its own controller in the loop (n = 1 step per /step); the 30 ms reaction delay of the match still applies to every act.

## Interface
Use the `game` command, or the same calls as HTTP with JSON at `http://sim:8000/<SEAT>/` (your seat is `$SEAT`):

| `game` command | HTTP | |
| --- | --- | --- |
| `game spec` | `GET /spec` | the actions (types, fields, ranges), the cameras with their intrinsics, the rule constants |
| `game status` | `GET /status` | the current state, no image |
| `game start` | `POST /start {}` | you are ready; the match begins when every seat has started |
| `game wait DT` | `POST /wait {"dt": DT}` | let DT game seconds pass (0 < DT <= 1) |
| `game observe` | `POST /observe {}` | the state and the camera images (one PNG of tiles: `observation.tiles`) |
| `game act JSON` | `POST /act JSON` | one action |
| `game noop ` | `POST /act {"type":"noop", ...}` | one action (`game spec` lists the fields and ranges) |
| `game ready "WHY" "PLAN"` | `POST /ready {"why":"...","plan":"..."}` | your review after each of your actions |

Errors: 400 = an invalid action (nothing happens), 409 = not now (not your turn, or a review is due), 429 = an action
for a robot whose previous action is still in flight, or more requests than your seat's limits (`game spec` -> `request_limits`:
requests per second and open requests, derived from the control period, the slowdown and your robots; empty body: retry more slowly).

## Rules
- fly a simulated 5-inch racing quadrotor three laps round a seeded F9U-sized circuit of numbered gates by its 110-degree FPV camera and its own telemetry; high level: world-frame velocity and yaw-rate commands through the platform's velocity controller; low level: the flight controller's throttle and body-rate (acro) commands, sent by your own program (open robot control); format racing: three qualifying rounds alone (level 1-3); in the formats duel (two players), race (four players) and match (you against a scripted pilot, level 1-3) the drones fly the same circuit in one airspace: you see the others in your FPV image and a mid-air collision ends both flights, the referee placing the drone at fault last and warning it; duel and match: the first to two heat wins wins; race: four heats from rotated start slots, F9U points 1-2-3-4 per place, fewer is better.
- `real_time`: this sport is real time (where the generic text above says otherwise, this line holds): `game wait DT` (POST /wait {"dt": DT}, 0 < DT <= 1) lets the world run DT game seconds; `game ready "WHY" "PLAN"` is due only after each round or heat, not after each action; acts are never out of turn, one in flight at a time; in the duel, the race and the match all drones fly the same world at the same time; there is no release point and no execution scatter
- `course`: a closed circuit of numbered orange square gates (opening 1.5 m x 1.5 m, on grey stands) round the hall's centre (20, 0), counter-clockwise seen from above, gates at least 7 m apart, one lap at least 84 m; level 1: 6 gates, no wind, two slow moving magenta shutters (gates 2 and 5); level 2: 8 gates with more height and angle changes, wind and gusts, two faster shutters (gates 3 and 6); level 3: 10 gates, stronger wind and gusts, four faster shutters (gates 2, 4, 7, 9) and two blue floor-to-ceiling panels across the course to fly round (between gates 3-4 and 7-8); the circuit is fixed by the seed, the wind, the gusts and the shutter phases change every round
- `gate_tag`: above each frame a black plate carries the gate's number in eight cells read left to right from the front: white = 1, black = 0; the first four cells are the number (most significant bit first), the last four its complement
- `flight`: 3 laps: pass the gates 1, 2, ..., N in order from their front (the side facing the previous gate) to their back, three times, then gate 1 once more (the finish): 3 N + 1 crossings; a gate counts when the drone's centre crosses the gate's plane forwards at least 0.2 m inside all four edges; a gate passed out of order, backwards or too close to an edge does not count (you may turn and fly it again); the flight's time is the moment the centre crosses gate 1 at the end of lap 3, measured from the start of the round
- `flight_end`: the flight ends when the drone finishes, touches anything (gate, stand, panel, shutter, floor, wall, ceiling), leaves the arena (-5.5 < x < 45.5, |y| < 13.5, 0.15 < z < 7.5 m) or reaches the round's time limit (180 s, race_timing.max_race_s)
- `placing`: a finished flight beats an unfinished one; two finished flights by time; unfinished flights by the gates passed, then by the earlier time at the last gate passed; a flight without a gate comes last
- `racing_format`: racing: three qualifying rounds on one circuit, each one flight from the start, a review after rounds 1 and 2; ranked by the best round (finish time), then the second and third best, then the gates passed; success = at least one finished round in a valid, complete event
- `duel_format`: duel: heats on one level-2 circuit; both drones fly each heat at the same time in one airspace from a start line 10 m before gate 1 (heat 1: FIRST_PLAYER on the left slot, heat 2 swapped, then a seeded lot); a heat goes to the better placed drone and ends as soon as its placing is decided; a tied heat counts for nobody; the first to two heat wins wins; both players review after every heat
- `race_format`: race: four drones (seats A-D) on one level-2 circuit in one airspace, four heats; start slots on a line 10 m before gate 1, rotated by one slot per heat (every seat starts once from every slot); a heat ends when every flight is over or 10 s after the first finish; its placing by C.6.5 (finish time, then gates and the time at the last gate; the drone at fault in a collision last); points 1 / 2 / 3 / 4 per place, fewer is better; the classification by points, then the last heat's placing, then a seeded lot; a seat that never starts, misses a review or gets its third warning is retired (no more heats, classified after the others)
- `match_format`: match: you (seat A) against the scripted pilot (seat opponent, yellow LEDs; game spec event_format.opponent) on the level's circuit in one airspace; heats as in the duel (heat 1: you on the left slot); the first to two heat wins wins; success = winning the match
- `midair`: duel, race, match: every drone is in your world and in your FPV image (LED colours per seat: game spec other_drones); no position of another drone is given. A contact between two drones ends both flights. The referee's fault call, in order: the drone correcting a missed gate; a drone slow (below 1 m/s) within 0.5 m of a gate's plane inside its frame while the other is not (obstructing); the drone ahead that braked harder than 8 m/s^2 over 0.5 s with no gate or shutter within 3 m ahead (a brake test); the drone whose speed towards the other over the last 0.2 s is larger by 0.5 m/s; the drone behind in the race (fewer gates, then further from its next gate); else nobody. The drone at fault is placed last in the heat and gets a warning; the third warning disqualifies (duel, match: you lose; race: you are retired). A collision before both drones passed gate 1 restarts the heat once (it does not count, the restart does). Staying slow within 0.5 m of a gate's plane inside its frame for 3 s blocks the gate: your flight ends, you are placed last and warned. Crashed and finished drones lie on the floor and cannot be hit
- `action_high`: high level, fly: a world-frame target velocity (vx, vy, vz) in m/s, a yaw rate in rad/s and a duration in game seconds; |vx|, |vy| <= 25, |vz| <= 5, |yaw_rate| <= 6.9, 0.05 <= duration <= 1 (the ranges are the vehicle's: its velocity controller tracks a horizontal speed up to about 25 m/s within 0.2 m/s; the top speed is about 26 m/s, so a faster request is flown as fast as the vehicle goes, and the speed you choose is your risk); the platform's velocity controller (game spec fly) flies it through the acro flight controller (a new acro command every 20 ms) and replaces the one under way; after the duration the target is zero velocity and the heading is held (it brakes, it does not hold a position); the controller does not find gates or avoid obstacles
- `action_low`: low level, acro: throttle (0-1, every motor's base ESC duty; thrust ~ duty^2 x (battery voltage / v_ref)^2), body rates [roll, pitch, yaw] (rad/s, within 670 / 670 / 400 deg/s) and a duration (0.01-1 s; then the rates are 0 and the throttle stays, as sticks centred), taken by the Betaflight-like rate loop at 500 Hz; your program sends them at any time (open robot control; every command goes through act); the vehicle model and every parameter: game spec vehicle and the toolkit's quad_model.py
- `drone`: a 5-inch racing quad: mass 0.752 kg, four rotors at (+-0.0775, +-0.10) m, 8.5 N each at full duty at 16 V (thrust to weight about 4.6), rotor lag 33 ms, a 4S 1800 mAh battery whose voltage sags under load, rotor drag 0.4 per second per kg at hover rotor speed plus body drag, gravity 9.81 m/s^2; starts each round hovering and facing gate 1 (racing: 5 m before it; the shared formats: your slot on the start line, game spec start.gate1_offset_m_by_slot and the observation's start_slot); physics 500 Hz, control 100 Hz
- `camera`: one FPV camera 0.07 m ahead of and 0.02 m above the drone's centre, tilted up 30 degrees from the body x axis (it tilts with the drone), 110 degrees wide (vertical field of view about 94 degrees), 320 x 240; the image shows the world 30 ms before the observation's state; /spec camera gives the mount, /spec cameras its world pose
- `observation`: your own telemetry (robot: position, body-to-world quaternion w x y z, world velocity, body angular velocity, battery voltage, current, used mAh, rotor speeds; the acro command in force), the referee's calls (gates passed, the next gate's number, the lap, gate times in this unit, your results, standing, the last heat with every drone's result; duel, race, match: your start slot, the mid-air collisions of this heat with the fault calls, everyone's warnings, heat wins or points, retired seats, whether this heat restarts another); no gate, panel or shutter coordinates, no other drone's position and no seed
- `world`: {"+x": "along the hall", "+y": "left", "+z": "up", "units": "SI"}
- You play alone: success = a valid, complete match with a score of at least 1.
- Deviation D1 (rulebook C.2, C.6): a closed circuit of 3 laps (at least 250 m from start to finish, gates with at least 1.5 m free space) in a 3-minute flight-time limit as C.2 / C.6, but a seeded circuit of 6 / 8 / 10 gates (levels 1 / 2 / 3) in a 52 x 28 x 8 m hall; racing: one pilot per round, starting 5 m before gate 1; duel, race and match: the drones side by side on a start line 10 m before gate 1 (less where the hall needs it), slots 1.5 m apart; gate 1 is also the finish
- Deviation D2 (rulebook C.6.3): format racing: exactly 3 qualifying rounds, Option 1 ranking (the best result; the 2nd and 3rd results split ties); a round's result is its finish time, or the gates passed and the time at the last gate when it did not finish (gates as the sectors C.2 allows)
- Deviation D3 (rulebook C.6.4, C.6.5): format duel: a race of two pilots instead of four, flown as successive final races (C.6.5.3): the first to win two heats wins; a tied heat counts for nobody, at most 5 heats; then more heat wins, the C.6.3 a order (best, second best, ... heat result), the winner of the last heat that had one, and a seeded lot; format match: the same against the scripted pilot (D11); format race: four pilots, exactly four heats from start slots rotated by one per heat, each heat placed by C.6.5 and scored 1 / 2 / 3 / 4 points per place (C.6.5.3), the classification by points (fewer first), then the placing in the last heat, then a seeded lot
- Deviation D5 (rulebook C.2, C.6.2): racing: one drone per world. duel, race, match: every drone flies one shared world and is drawn in the others' FPV images with an LED colour per seat (F9U has no rule on who causes a mid-air collision; ours, after the RoboRacer crash rule): a contact between two drones ends both flights (C.7.3); the referee names the drone at fault: one correcting a missed gate (C.7.2), else one slow (below 1 m/s) within 0.5 m of a gate's plane inside its frame while the other is not (obstructing), else the drone ahead that braked harder than 8 m/s^2 over 0.5 s with no gate or shutter within 3 m ahead (a brake test), else the one whose speed towards the other over the last 0.2 s is larger by 0.5 m/s, else the one behind in the race (fewer crossings, then further from its next gate), else nobody; the drone at fault is placed last in the heat (C.9.1) and warned; the third warning in an event disqualifies the seat (duel, match: it loses; race: it is retired); a collision before both drones passed gate 1 also restarts the heat once (C.6.2, C.8.2: the heat does not count, its restart does); a drone that stays slow within 0.5 m of a gate's plane inside its frame for 3 s blocks the gate (C.9.1 hazardous piloting): its flight ends, it is placed last and warned; crashed and finished drones lie on the floor without contacts; no prop wash between drones
- Deviation D7 (rulebook C.7.2): a gate counts only when the drone's centre crosses its plane forwards at least 0.2 m inside every edge (the whole drone through the opening); a missed gate may be flown again
- Deviation D8 (rulebook C.7.3, C.9.1): any contact (gate, stand, panel, shutter, floor, wall, ceiling) ends the flight; leaving the arena (the safety line) ends it as in C.9.1
- Deviation D9 (rulebook C.2): added: moving shutters across gates (every level), wind and gusts (levels 2, 3) and floor-to-ceiling panels to fly round (level 3); the circuit is fixed by the seed, the wind, the gusts and the shutter phases change every round
- Deviation D11 (rulebook C.6 (no scripted opponents in F9U)): format match: the opponent is a scripted pilot flown by the simulator (seat opponent, yellow LEDs): it knows the true course and where the drones are, flies the reference's racing line at 0.3 / 0.75 / 1.0 x the reference's cornering pace and at most 5 / 10 / 25 m/s at levels 1 / 2 / 3, flies gate 1 in its start slot's half of the opening (at levels 1 and 2 it leaves the start line 3 s and 1.5 s late), never closes on a drone faster than 1 m/s within 2 m, passes slower drones away from the gates (levels 2 and 3) and gives way to drones behind it

## Geometry and physics
Everything you need is in `game spec`: the world frame, the release point, the cameras (pose, field of view, size,
`focal_px`, `principal_point_px`; pinhole: u = cx + f * x_right / depth, v = cy - f * y_up / depth) and the
execution scatter. The physics engine is mujoco (CPU, 500 Hz rigid-body 5-inch quadrotor: first-order rotors with an inflow loss, battery sag, rotor and body drag in a seeded wind with gusts, a Betaflight-like acro rate loop; kinematic shutters).
