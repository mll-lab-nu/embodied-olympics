# Athletics: 100 m and 110 m hurdles (humanoid robots): program play (110mh-duel)

You play athletics: 100 m and 110 m hurdles (humanoid robots) against an opponent model in the same world (seat `A` or `B`). The straight sprints for humanoid robots under the World Athletics rules: a simulated Unitree G1 humanoid (29 joints, real motor limits) in its own lane of a straight 8-lane track runs 100 m, or 110 m over ten hurdles; at the high level (100 m) your command is the velocity of the platform's G1 running policy (up to about 4 m/s before the robot falls), so you react to the gun, choose the speed and keep your lane from the camera; at the low level there is no walking or running controller: your commands are plans of joint position targets (10 ms rows, gains, feed-forward torques), so standing up to the gun, the start, the gait, steering and clearing a hurdle are your own program; you see the track only through the robot's head camera and know the robot only from its joint encoders, motor torques and two IMUs (no position, no velocity); the starter's commands (on your marks, set, the gun) come in the observation, a start movement less than 0.100 s after the gun is a false start; a meeting is three races (heat, semi-final, final); format `100m` / `110mh`: alone, success = a valid finish within the time limit; `100m-duel` / `110mh-duel`: against another player in the next lane, the first to win two races wins.
This task is generated from `sports/athletics/sport.toml` (task `athletics-110mh-duel-wallclock-program-lowlevel-standard`).

## Time
The world runs in real time at 1/S of real speed (S = `timing.slowdown` in `game spec`); your thinking costs game time. At the end of every unit the world freezes for the reviews.

Whenever the world freezes for a review (after every unit: a point, a shot, a heat; see `game spec`), send `game ready "WHY" "PLAN"` (a short review) before the next unit starts.
The match is graded when your session ends: stay until it is over. **If you never send `game start`, your side loses the match** (unless no side started), also when the sessions end before the start window closes.

## Write a program
You may write a program that observes, measures in the images, computes your next action and sends it, without a
new model response for each action. You stay in the loop: watch its log, and stop, fix and restart it whenever
needed. Only you send `game start` and `game ready`.

- Use only the camera images, the service's replies and this document; no simulator internals or hidden state.
- One action at a time: an action sent before the previous one has returned is refused (HTTP 429).
- Your container: Python 3.12 with numpy, SciPy and Pillow; also mujoco==3.3.7, absl-py==2.5.0, etils==1.14.0, fsspec==2026.9.0, glfw==2.10.2, PyOpenGL==3.1.10, typing_extensions==4.16.0, zipp==4.1.0. Your robot's own model is /opt/robot/g1_robot.xml (MJCF, meshes in /opt/robot/meshes: the G1 on a flat floor with its foot contact spheres, leg collision pairs, IMU sensors and head camera, the match's physics options, actuators as torque motors: ctrl = joint torque, so apply the PD law yourself; nothing of the track, hurdles or referee), with MuJoCo at the simulator's version; no walking or running policy. The toolkit manifest is /opt/robot/toolkit.toml; practice requests for your run skill: /opt/robot/practice.jsonl; no internet during the match. Keep your scripts, logs
  and notes in `/app/output/`.

## Your engineering task (low level)
At this level you are the robotics engineer: the platform does not give you the skill `run` (the high
level's action); you implement it yourself from your toolkit, and you play the match as usual with your own strategy
and your own commands.

- Skill API: the contract (request ranges, what is measured, the tolerances, success) is `skill_contract` in `game spec`.
- Deliverable: `/app/output/skill/run.py` (plus any files it needs in `/app/output/skill/`) with
  `run(vx, vy, wz, *, state, spec) -> {'type': 'plan', 'groups': [...], 'q': [[...], ...], ...} or None`; optional: `reset(*, state, spec) -> None`. It may use the Python standard library, numpy, scipy, mujoco, the toolkit under /opt/robot and files inside /app/output/skill (for example weights you trained during the match, CPU only); module-level memory between calls of one run; no network, no other files, no other processes. It must be deterministic; time limits per call: load 30 s, run 1 s.
- Toolkit: `/opt/robot/toolkit.toml` lists everything you are given (robot_model, robot_meshes, robot_licence, plan_interface); not given: run.
- Practice requests: `/opt/robot/practice.jsonl` (public; the evaluation uses hidden requests of the same kind).
- After the match the platform takes your FINAL `/app/output/skill/` and evaluates it in a separate isolated
  container (no network, its own process): the API test (hidden requests: the success rate under the contract) and
  the competition test (our fixed reference strategy calls your `run`). The match itself is graded as before; improve
  your skill and your strategy after every review.

## Interface
Use the `game` command, or the same calls as HTTP with JSON at `http://sim:8000/<SEAT>/` (your seat is `$SEAT`):

| `game` command | HTTP | |
| --- | --- | --- |
| `game spec` | `GET /spec` | the actions (types, fields, ranges), the cameras with their intrinsics, the rule constants |
| `game status` | `GET /status` | the current state, no image |
| `game start` | `POST /start {}` | you are ready; the match begins when every seat has started |
| `game wait` | `POST /wait {"timeout_s": 60}` | block until it is your turn (or the match is over) |
| `game observe` | `POST /observe {}` | the state and the camera images (one PNG of tiles: `observation.tiles`) |
| `game act JSON` | `POST /act JSON` | one action |

| `game ready "WHY" "PLAN"` | `POST /ready {"why":"...","plan":"..."}` | your review after each of your actions |

Errors: 400 = an invalid action (nothing happens), 409 = not now (not your turn, or a review is due), 429 = one
action in flight.

## Rules
- the straight sprints for humanoid robots under the World Athletics rules: a simulated Unitree G1 humanoid (29 joints, real motor limits) in its own lane of a straight 8-lane track runs 100 m, or 110 m over ten hurdles; at the high level (100 m) your command is the velocity of the platform's G1 running policy (up to about 4 m/s before the robot falls), so you react to the gun, choose the speed and keep your lane from the camera; at the low level there is no walking or running controller: your commands are plans of joint position targets (10 ms rows, gains, feed-forward torques), so standing up to the gun, the start, the gait, steering and clearing a hurdle are your own program; you see the track only through the robot's head camera and know the robot only from its joint encoders, motor torques and two IMUs (no position, no velocity); the starter's commands (on your marks, set, the gun) come in the observation, a start movement less than 0.100 s after the gun is a false start; a meeting is three races (heat, semi-final, final); format `100m` / `110mh`: alone, success = a valid finish within the time limit; `100m-duel` / `110mh-duel`: against another player in the next lane, the first to win two races wins.
- `lanes`: [4, 5]
- `frame`: metres, seconds: x along the track towards the finish (the start line's far edge at x = 0, the finish line's near edge at x = the distance), y to the left facing the finish, z up; lane n is centred at y = (4.5 - n) * 1.22 (lane 4: +0.61, lane 5: -0.61); you are never told your position: find it in the head camera (lane lines, distance boards every 10 m on both sides, hurdles, the finish line and its posts)
- `track`: 8 straight lanes of 1.22 m, white 5 cm lines; start line 5 cm wide (x from -0.05 to 0), finish line 5 cm wide from the distance on; distance boards (white numbers on black boards, 0.9 m high) every 10 m 0.9 m outside both edges of the track
- `start`: standing start: your robot stands in its stand pose (`robot.stand_q`) with its toes 2 cm behind the start line, held by the stand gains until your first command; 'on your marks' at 0 s, 'set' at 2.0 s, the gun 1.2-2.2 s later (the observation's `events` and `race_phase`); after 'set' a start movement (the pelvis 0.05 m from its place at 'set', or a toe on the start line) earlier than 0.100 s after the gun is a false start: disqualified (marching in place moves the feet)
- `race`: your time runs from the gun to the instant the front of your robot's torso reaches the finish line (0.001 s); keep your pelvis within your lane (at most 0.61 m from its centre line) or you are disqualified; a robot down (pelvis below 0.40 m) for 10 s does not finish; time limit 240 s (100 m) or 300 s (110 m hurdles) after the gun
- `hurdles`: 110 m hurdles: ten hurdles 0.20 m high in your lane at 13.72 m and then every 9.14 m (13.72, 22.86, ..., 95.98 m; 14.02 m from the last to the finish); the bar's near face is at the mark, its feet point back towards you; it tips forwards when pushed (17.4 N at the bar's centre); knocking hurdles down is allowed; disqualified: a foot or leg beside a hurdle below its top while passing it (TR 22.6.1), any hand, wrist or forearm contact with a hurdle (TR 22.6.2), touching another lane's hurdle
- `robot`: Unitree G1 (29 joints in the Unitree SDK order: legs 2 x 6, waist 3, arms 2 x 7), 33.3 kg, about 1.32 m: the robot library's bodies/unitree_g1 (its body.toml: real limits with sources); /spec `robot`: joint order, groups, ranges, speed and torque limits, the stand pose
- `actions`: withdraw = leave the race (did not finish; TR 17.6). High level (100 m): run = vx, vy, wz, the velocity command of the platform's G1 running policy in the robot frame (0 <= vx <= 5 m/s, |vy| <= 0.12 m/s, |wz| <= 0.5 rad/s, rate-limited: forward 1.5 m/s per second; the first run starts the policy from the stand at once; measured on this G1: 100 m in 27.1 s at vx 4.0, the robot falls within about 5 s at 5.1). Low level: plan = groups (some of legs, waist, arms, in order) and q: 1-300 rows of their joint targets, one per 10 ms control step (the last row held), optional qd, tau (q's shape), kp, kd (one per column, capped); every 1 ms the motors apply kp (q_row - q) + kd (qd_row - qd) + tau_row through their torque-speed curves; rows within the joint ranges (else HTTP 400) and within the speed limits row to row and from the current target (else the plan is rejected at its effect step); at most one plan per 20 ms; a planned group gets no gravity compensation; no walking policy. A command takes effect at the next control step
- `observation`: robot: joint positions q, velocities dq, motor torques tau, the joint targets now in effect q_target (29 each, `joints` order), who controls each joint group (owner: hold, plan) and the plans' progress, the running command now applied (high level), the pelvis and torso IMUs (orientation quaternion w x y z in the track frame, gyro rad/s, accelerometer m/s^2, all in the IMU's frame); the head camera (one tile, 480 x 270, 58 degree vertical field of view, the G1's head camera tilted 0.35 rad down; skip it with the observation query {"images": false}); race_phase (on_your_marks, set, running, finished), clock_s (since the gun), your status, the starter's commands and your own referee calls, the results of finished races (both robots); no position, velocity or ground truth
- `meeting`: three races: heat, semi-final, final; after each race every player reviews (game ready WHY PLAN) and the robots are placed for the next race (your lane may change: `your_lanes` in /spec)
- `single_format`: 100m / 110mh: your robot runs alone in lane 4; your result is your best valid time of the three races; success = a valid finish within the time limit
- `duel_format`: 100m-duel / 110mh-duel: two robots in lanes 4 and 5 (FIRST_PLAYER in lane 4 in race 1, swapped in race 2, drawn in race 3); each race is won by the faster finisher, else by the farther robot that did not finish (a disqualified robot is last); the first to win two races wins the meeting
- Winner: the duel: the side that won more races wins (each race: the faster finisher, else the robot that got farther without finishing, a disqualified robot last); if level (races without a winner), the better best valid time; then the farther best distance; then (last resort, not from the rulebook) a draw fixed by the seed. There are no draws.
- Deviation D1 (rulebook TR 16.3-16.4 (starting blocks, crouch start)): standing start without starting blocks: each robot is placed standing in the library's stand pose (the walking policy's leg angles, arms at rest) with its toes 2 cm behind the start line, held by the stand gains until its first command; 'on your marks' at the race's start, 'set' 2.0 s later, the gun 1.2-2.2 s after 'set' (drawn from the seed per race, in steps of 10 ms)
- Deviation D2 (rulebook TR 16.6-16.8 (false start, start information system)): the start movement is measured on the robot instead of the blocks: the pelvis moving more than 0.05 m from its place at 'set', or a foot reaching the start line; a start movement earlier than 0.100 s after the gun (or before it) is a false start and disqualifies at once (TR 16.8, no recall: the race goes on for the others, whose lanes are separate)
- Deviation D3 (rulebook TR 22.1 (hurdle height), hurdle specification): hurdle height 0.20 m (official 1.067 m for men, scaled to a robot of 1.32 m with legs of about 0.6 m); bar 1.18 m wide and 0.07 m high; the hurdle is hinged at the foot of its uprights and tips forwards; its toppling force at the bar's centre is 17.4 N (official 3.6-4.0 kg, about half for a 33 kg robot); the distances are official: 13.72 m to the first hurdle, 9.14 m between hurdles, 14.02 m from the last hurdle to the finish
- Deviation D4 (rulebook TR 17.1, TR 20 (rounds, seeding, qualification)): a meeting is three races (heat, semi-final, final) between the same robots without qualification; the single format: the result is the best valid time of the three races; the duel: each race is won by the better result (a finisher's time, else the farther distance of a robot that did not finish, a disqualified robot last), the first to win two races wins; lanes 4 and 5, the first side in lane 4 in race 1, swapped in race 2, drawn from the seed in race 3
- Deviation D7 (rulebook TR 17.3.1-17.3.5 (running in lanes)): the referee judges the lane by the pelvis: its centre more than half a lane width (0.61 m) from the lane's centre line disqualifies at once (feet on the lines are not judged); touching another lane's hurdle disqualifies (TR 22.6.3)
- Deviation D8 (rulebook TR 22.6.2 (knocking a hurdle down deliberately)): intent cannot be judged: any contact of a hand, wrist or forearm with a hurdle disqualifies; knocking hurdles down with the legs or body is not an offence (TR 22.7), the robot only loses time and balance
- Deviation D9 (rulebook TR 17 (a fallen athlete), no handlers): a robot whose pelvis is below 0.40 m is down; it may get up and run on, but down for 10 s in a row it does not finish (DNF); a race ends when every robot has finished, been disqualified or not finished, or at the time limit (100 m: 240 s after the gun, 110 m hurdles: 300 s; robots still running then do not finish)

## Geometry and physics
Everything you need is in `game spec`: the world frame, the release point, the cameras (pose, field of view, size,
`focal_px`, `principal_point_px`; pinhole: u = cx + f * x_right / depth, v = cy - f * y_up / depth) and the
execution scatter. The physics engine is MuJoCo 3.3.7 (1 ms physics steps, 10 ms control steps; Unitree G1 humanoids of the robot library (Menagerie meshes, foot contact spheres, left-right leg collision pairs), joint PD through Unitree's motor torque-speed curves; hinged hurdles that tip over when hit).
