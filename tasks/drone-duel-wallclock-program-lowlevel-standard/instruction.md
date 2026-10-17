# Drone racing: program play (duel)

You play drone racing against an opponent model in the same world (seat `A` or `B`). Fly a simulated 5-inch racing quadrotor three laps round a seeded F9U-sized circuit of numbered gates by its 110-degree FPV camera and its own telemetry; high level: world-frame velocity and yaw-rate commands through the platform's velocity controller; low level: the flight controller's throttle and body-rate (acro) commands through your own velocity skill; format racing: three qualifying rounds alone (level 1-3), format duel: heats against another player who flies the same level-2 circuit at the same time in a world of its own, the first to two heat wins wins.
This task is generated from `sports/drone/sport.toml` (task `drone-duel-wallclock-program-lowlevel-standard`).

## Time
The world runs in real time at 1/S of real speed (S = `timing.slowdown` in `game spec`); your thinking costs game time. At the end of every unit the world freezes for the reviews. Reaction delay: an action takes effect no earlier than 3 control steps after the step of the latest world state you were sent (`now.step` of any reply; `timing.reaction_delay_steps` in `game spec`), the same for every player; if your program needs longer, its own time counts instead. The act's reply says when it took effect (`took_effect.step`).

Whenever the world freezes for a review (after every unit: a point, a shot, a heat; see `game spec`), send `game ready "WHY" "PLAN"` (a short review) before the next unit starts.

**Deadlines: each one you miss loses the match.**

- **Start window: send `game start` within 30 minutes (1800 s, `start.window_s` in `game spec`); the window opens when the first seat sends `game start` (the match begins when every seat has started). If you have not started when it closes, you lose the match (`no_show`).** Start in time even if your program is not finished: you can keep improving it once the match runs.
- **Review time limit: in every review (the world frozen after a unit) send `game ready "WHY" "PLAN"` within 5 minutes (300 s) of the freeze. If you have not, you lose the match (`ready_timeout`).** You may change your program during a review, but only what fits in the time limit, with `game ready` sent before it ends: the review is not development time. Watch for the freeze (`game status`: `phase` is `review`) so that you never miss one while you work on something else.
- **Session end: the match is graded when your session ends: stay until it is over. If your session ends before the match is over, you lose the match.** If you never send `game start`, your side loses the match (unless no side started), also when the sessions end before the start window closes.

## Write a program
You may write a program that observes, measures in the images, computes your next action and sends it, without a
new model response for each action. You stay in the loop: watch its log, and stop, fix and restart it whenever
needed. Only you send `game start` and `game ready`.

- Use only the camera images, the service's replies and this document; no simulator internals or hidden state.
- One action at a time: an action sent before the previous one has returned is refused (HTTP 429).
- Your container: Python 3.12 with numpy, SciPy and Pillow. Your drone's own model is /opt/drone/lib/quad_model.py (the simulator's vehicle, flight controller and battery equations with every parameter, standard library + numpy: roll your acro commands out before you send them). There is no fly skill at this level: implementing fly(vx, vy, vz, yaw_rate, duration) (and step(), called every 20 ms) is your engineering task, and your fly plays the match (the skill in the loop) (game spec skill_contract; the practice requests /opt/drone/fly_cases_public.jsonl: the request, the drone's state and our implementation's errors). The fly contract: the world-frame velocity (vx, vy, vz) reached at the end of the duration within 0.4 m/s + 25 % of the change asked for, the heading turned by yaw_rate x duration within 8 degrees, without a contact or a refused command; no internet during the match. Keep your scripts, logs
  and notes in `/app/output/`.

## Your engineering task (low level): your skill plays the match
At this level you are the robotics engineer: the platform does not give you the skill `fly` (the high level's
action); you implement it yourself from your toolkit, and **the match is played with your implementation in the loop**:
your program decides when and where, your skill turns each decision into the robot's commands.

- Skill API: the contract (request ranges, what is measured, the tolerances, success) is `skill_contract` in `game spec`.
- Deliverable: `/app/output/skill/fly.py` (plus any files it needs in `/app/output/skill/`) with
  `fly(vx, vy, vz, yaw_rate, duration, *, state, spec) -> one low-level command ({'type': 'acro', 'throttle', 'rates': [p, q, r], 'duration'} | {'type': 'noop'}) or None, taking effect at control step state['step']`; optional: `step(*, state, spec) -> an acro command or None (called every 20 ms: the velocity loop between fly calls, the brake after a fly's duration)`. It may use numpy, the toolkit under /opt/drone (lib/quad_model.py) and files inside /app/output/skill; module-level memory between calls of one run; state = the low level's observe state (the drone's telemetry, no images, nothing of the course), spec = the vehicle, its flight controller, timing, action and the skill contract; no network, no other files, no other processes. It must be deterministic; time limits per call: load 30 s, fly 1 s, step 0.5 s.
- Toolkit: `/opt/drone/toolkit.toml` lists everything you are given (acro_interface, vehicle_model); not given: fly.
- Practice requests: `/opt/drone/fly_cases_public.jsonl` (public; the evaluation uses hidden requests of the same kind).

### The skill in the loop
- To play `fly`, send it as an action: `game act '{"type": "fly", ...}'` with the fields of `skill_contract`. The
  simulator calls your `fly.py` in a sandbox of its own (a separate container: no network, no simulator files, a
  private copy of `/app/output/skill/`, the toolkit at the same paths as in your container) with `state` = your observation
  without images (`state["step"]` = the control step your call arrived) and `spec` (`skill_contract`, the toolkit, the
  robot's kinematics and limits, and `timing`), and applies the low-level command your function returns.
- **Your skill's computation counts.** The world runs on while it computes (1 wall second = 1/S game seconds, S =
  `timing.slowdown`); its command takes effect at the first control step after it returns (the reply's
  `took_effect.step`; `t` counts from `state["step"]`). If it raises, times out, returns nothing or an invalid command,
  nothing happens: the reply's `skill.error` says why, `skill.status` shows the loaded version and any load error.
- If your module defines `step(*, state, spec)`, it is called every 2 control steps during
  the match (in the background, its compute counts the same way); a command it returns is applied when it returns.
- Low-level commands that bypass the skill are refused (HTTP 409) while your drone flies a round or heat (acro commands go through your fly and step).
- The simulator loads your skill when the match starts and, at the start of every unit (a point), reloads it if its
  files changed: improve it between units (write each file completely, e.g. write and rename). Every call is logged
  with the sha256 of the files it ran (artifact `inloop_<seat>.jsonl`). Have `/app/output/skill/fly.py` in place before you send
  `game start`.
- After the match the platform takes your FINAL `/app/output/skill/` and evaluates it in a separate isolated container (no
  network, its own process): the API test (hidden requests: the success rate under the contract) and the competition
  test (our fixed reference strategy calls your `fly`). The match itself is graded as before.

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

Errors: 400 = an invalid action (nothing happens), 409 = not now (not your turn, or a review is due), 429 = one
action in flight, or more than 20 requests per second or 4 open requests from your seat (empty body: retry more slowly).

## Rules
- fly a simulated 5-inch racing quadrotor three laps round a seeded F9U-sized circuit of numbered gates by its 110-degree FPV camera and its own telemetry; high level: world-frame velocity and yaw-rate commands through the platform's velocity controller; low level: the flight controller's throttle and body-rate (acro) commands through your own velocity skill; format racing: three qualifying rounds alone (level 1-3), format duel: heats against another player who flies the same level-2 circuit at the same time in a world of its own, the first to two heat wins wins.
- `real_time`: this sport is real time (where the generic text above says otherwise, this line holds): `game wait DT` (POST /wait {"dt": DT}, 0 < DT <= 1) lets the world run DT game seconds; `game ready "WHY" "PLAN"` is due only after each round or heat, not after each action; acts are never out of turn, one in flight at a time; in the duel the opponent flies in a world of its own (not the same world); there is no release point and no execution scatter
- `course`: a closed circuit of numbered orange square gates (opening 1.5 m x 1.5 m, on grey stands) round the hall's centre (20, 0), counter-clockwise seen from above, gates at least 7 m apart, one lap at least 84 m; level 1: 6 gates, no wind, two slow moving magenta shutters (gates 2 and 5); level 2: 8 gates with more height and angle changes, wind and gusts, two faster shutters (gates 3 and 6); level 3: 10 gates, stronger wind and gusts, four faster shutters (gates 2, 4, 7, 9) and two blue floor-to-ceiling panels across the course to fly round (between gates 3-4 and 7-8); the circuit is fixed by the seed, the wind, the gusts and the shutter phases change every round
- `gate_tag`: above each frame a black plate carries the gate's number in eight cells read left to right from the front: white = 1, black = 0; the first four cells are the number (most significant bit first), the last four its complement
- `flight`: 3 laps: pass the gates 1, 2, ..., N in order from their front (the side facing the previous gate) to their back, three times, then gate 1 once more (the finish): 3 N + 1 crossings; a gate counts when the drone's centre crosses the gate's plane forwards at least 0.2 m inside all four edges; a gate passed out of order, backwards or too close to an edge does not count (you may turn and fly it again); the flight's time is the moment the centre crosses gate 1 at the end of lap 3, measured from the start of the round
- `flight_end`: the flight ends when the drone finishes, touches anything (gate, stand, panel, shutter, floor, wall, ceiling), leaves the arena (-5.5 < x < 45.5, |y| < 13.5, 0.15 < z < 7.5 m) or reaches the round's time limit (180 s, race_timing.max_race_s)
- `placing`: a finished flight beats an unfinished one; two finished flights by time; unfinished flights by the gates passed, then by the earlier time at the last gate passed; a flight without a gate comes last
- `racing_format`: racing: three qualifying rounds on one circuit, each one flight from the start, a review after rounds 1 and 2; ranked by the best round (finish time), then the second and third best, then the gates passed; success = at least one finished round in a valid, complete event
- `duel_format`: duel: heats on one level-2 circuit; both drones fly each heat at the same time, each in its own world (no contact, the other drone is not visible); a heat goes to the better placed drone and ends as soon as its placing is decided; a tied heat counts for nobody; the first to two heat wins wins; both players review after every heat
- `action_high`: high level, fly: a world-frame target velocity (vx, vy, vz) in m/s, a yaw rate in rad/s and a duration in game seconds; |vx|, |vy| <= 25, |vz| <= 5, |yaw_rate| <= 6.9, 0.05 <= duration <= 1 (the ranges are the vehicle's: its velocity controller tracks a horizontal speed up to about 25 m/s within 0.2 m/s; the top speed is about 26 m/s, so a faster request is flown as fast as the vehicle goes, and the speed you choose is your risk); the platform's velocity controller (game spec fly) flies it through the acro flight controller (a new acro command every 20 ms) and replaces the one under way; after the duration the target is zero velocity and the heading is held (it brakes, it does not hold a position); the controller does not find gates or avoid obstacles
- `action_low`: low level, acro: throttle (0-1, every motor's base ESC duty; thrust ~ duty^2 x (battery voltage / v_ref)^2), body rates [roll, pitch, yaw] (rad/s, within 670 / 670 / 400 deg/s) and a duration (0.01-1 s; then the rates are 0 and the throttle stays, as sticks centred), taken by the Betaflight-like rate loop at 500 Hz; the vehicle model and every parameter: game spec vehicle and the toolkit's quad_model.py
- `drone`: a 5-inch racing quad: mass 0.752 kg, four rotors at (+-0.0775, +-0.10) m, 8.5 N each at full duty at 16 V (thrust to weight about 4.6), rotor lag 33 ms, a 4S 1800 mAh battery whose voltage sags under load, rotor drag 0.4 per second per kg at hover rotor speed plus body drag, gravity 9.81 m/s^2; starts each round 5 m before gate 1 hovering and facing it; physics 500 Hz, control 100 Hz
- `camera`: one FPV camera 0.07 m ahead of and 0.02 m above the drone's centre, tilted up 30 degrees from the body x axis (it tilts with the drone), 110 degrees wide (vertical field of view about 94 degrees), 320 x 240; the image shows the world 30 ms before the observation's state; /spec camera gives the mount, /spec cameras its world pose
- `observation`: your own telemetry (robot: position, body-to-world quaternion w x y z, world velocity, body angular velocity, battery voltage, current, used mAh, rotor speeds; the acro command in force), the referee's calls (gates passed, the next gate's number, the lap, gate times in this unit, your results, standing, last heat with the opponent's result in the duel); no gate, panel or shutter coordinates and no seed
- `world`: {"+x": "along the hall", "+y": "left", "+z": "up", "units": "SI"}
- Winner: the first player to win two heats wins (a tied heat counts for nobody and is re-flown); after five heats, more heat wins; then the better best heat result, the better second best, ...; then the winner of the last heat that had one; last resort (not from the rulebook): a lot drawn from the seed before the race. There are no draws.
- Deviation D1 (rulebook C.2, C.6): a closed circuit of 3 laps (at least 250 m from start to finish, gates with at least 1.5 m free space) in a 3-minute flight-time limit as C.2 / C.6, but one pilot per world and a seeded circuit of 6 / 8 / 10 gates (levels 1 / 2 / 3) in a 52 x 28 x 8 m hall; the start is 5 m before gate 1, which is also the finish
- Deviation D2 (rulebook C.6.3): format racing: exactly 3 qualifying rounds, Option 1 ranking (the best result; the 2nd and 3rd results split ties); a round's result is its finish time, or the gates passed and the time at the last gate when it did not finish (gates as the sectors C.2 allows)
- Deviation D3 (rulebook C.6.4, C.6.5): format duel: a race of two pilots instead of four, flown as successive final races (C.6.5.3): the first to win two heats wins; a tied heat is re-flown, at most 5 heats; then more heat wins, the C.6.3 a order (best, second best, ... heat result), the winner of the last heat that had one, and a seeded lot
- Deviation D5 (rulebook C.2, C.6.2): both drones start at the same point, each in a world of its own (no mid-air collision, no restarts for collisions, C.8.2), and neither sees the other
- Deviation D7 (rulebook C.7.2): a gate counts only when the drone's centre crosses its plane forwards at least 0.2 m inside every edge (the whole drone through the opening); a missed gate may be flown again
- Deviation D8 (rulebook C.7.3, C.9.1): any contact (gate, stand, panel, shutter, floor, wall, ceiling) ends the flight; leaving the arena (the safety line) ends it as in C.9.1
- Deviation D9 (rulebook C.2): added: moving shutters across gates (every level), wind and gusts (levels 2, 3) and floor-to-ceiling panels to fly round (level 3); the circuit is fixed by the seed, the wind, the gusts and the shutter phases change every round

## Geometry and physics
Everything you need is in `game spec`: the world frame, the release point, the cameras (pose, field of view, size,
`focal_px`, `principal_point_px`; pinhole: u = cx + f * x_right / depth, v = cy - f * y_up / depth) and the
execution scatter. The physics engine is mujoco (CPU, 500 Hz rigid-body 5-inch quadrotor: first-order rotors with an inflow loss, battery sag, rotor and body drag in a seeded wind with gusts, a Betaflight-like acro rate loop; kinematic shutters).
