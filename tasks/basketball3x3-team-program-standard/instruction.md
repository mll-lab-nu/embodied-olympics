# Robot basketball 3x3 (low level): program play (team)

You play robot basketball 3x3 (low level) against an opponent model in the same world (seat `A` or `B`). FIBA 3x3 basketball with six simulated Unitree G1 humanoids of the robot library (real joint, speed and motor limits) on a court scaled to the robot (ring 1.83 m, a 2.53 m arc, a 134 g ball), one coding agent per robot: you get your robot's joint interface (plans of joint targets at 100 Hz), FALCON's walking and balance policy, an IK library and a practice simulator, and develop throwing, catching and moving with the ball yourself; you see the game only through your robot's head camera; 4 minutes or 11 points; your throw skill is also evaluated after the match.
This task is generated from `sports/basketball3x3/sport.toml` (task `basketball3x3-team-program-standard`).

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
- Your container: Python 3.12 with numpy, SciPy and Pillow; also mujoco==3.3.7; no internet during the match. Keep your scripts, logs
  and notes in `/app/output/`.

## Your engineering task (low level)
At this level you are the robotics engineer: the platform does not give you the skill `throw` (the high
level's action); you implement it yourself from your toolkit, and you play the match as usual with your own strategy
and your own commands.

- Skill API: the contract (request ranges, what is measured, the tolerances, success) is `skill_contract` in `game spec`.
- Deliverable: `/app/output/skill/throw.py` (plus any files it needs in `/app/output/skill/`) with
  `throw(speed, elevation_deg, azimuth_deg, *, state, spec) -> one low-level command (walk | plan | release | grip, the act body) or None`; optional: `step(*, state, spec) -> a low-level command or None (every 20 ms after throw(), until 0.5 s after the hand opens, or 2.5 s without a release)`. It may use numpy, mujoco, the toolkit under /opt/ro (g1_robot_only.xml, lib/: falcon_policy.py, kinematics.py, g1_practice.py, g1_spec.json) and files inside /app/output/skill; module-level memory between calls of one run; state = your robot's observed state (the observation's robot object plus t, the game time); spec = the game spec; no network, no other files, no other processes. It must be deterministic; time limits per call: load 30 s, throw 2 s, step 3 s.
- Toolkit: `/opt/ro/toolkit.toml` lists everything you are given (joint_interface, robot_model, robot_spec, falcon_policy, falcon_weights, ik_library, practice_simulator); not given: throw.
- Practice requests: `/opt/ro/practice.jsonl` (public; the evaluation uses hidden requests of the same kind).
- After the match the platform takes your FINAL `/app/output/skill/` and evaluates it in a separate isolated
  container (no network, its own process): the API test (hidden requests: the success rate under the contract) and
  the competition test (our fixed reference strategy calls your `throw`). The match itself is graded as before; improve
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
- FIBA 3x3 basketball with six simulated Unitree G1 humanoids of the robot library (real joint, speed and motor limits) on a court scaled to the robot (ring 1.83 m, a 2.53 m arc, a 134 g ball), one coding agent per robot: you get your robot's joint interface (plans of joint targets at 100 Hz), FALCON's walking and balance policy, an IK library and a practice simulator, and develop throwing, catching and moving with the ball yourself; you see the game only through your robot's head camera; 4 minutes or 11 points; your throw skill is also evaluated after the match.
- `frame`: metres, seconds; the court's frame, the same for both teams (one basket): origin on the floor under the ring's centre, +x from the baseline into the court, +y to the left when facing +x, z up; yaw counter-clockwise from +x
- `court`: half court 5.63 x 4.13 m: baseline x = -0.59, far line x = 3.53, sidelines |y| = 2.81; the 2-point arc 2.53 m from the origin with straight parts at |y| = 2.48 for x < 0.53; free-throw line x = 1.58; lane 1.84 m wide
- `hoop`: ring 1.83 m above the floor centred on the origin, inner radius 0.169 m (1.25 x the scaled FIBA ring, D1); backboard 1.08 x 0.63 m, its front at x = -0.259, lower edge 1.74 m
- `ball`: radius 0.0705 m, 0.134 kg, orange; quadratic drag (air 1.2 kg/m^3, Cd 0.47) and Magnus force; floor restitution 0.85, ring about 0.65, board about 0.75
- `robots`: Unitree G1 of the robot library (1.32 m, 33.3 kg, 29 DOF), shirts: team A blue, team B red; the real limits of bodies/unitree_g1 (/spec robot: joint ranges, speed limits, Unitree's motor torque-speed curves, the URDF effort); FALCON's released walking and balance policy on the legs and the waist unless you plan them; the hands are the Dex3-1 stand-in (D18); robots collide; a robot falls (D20) and is stood up 3 s later
- `actions`: for your robot: walk v = [vx, vy, wz] (FALCON's velocity command in the robot's frame, held, clipped to the real joystick range, rate-limited) with optional waist = [yaw, 0, 0]; plan groups q (qd tau kp kd grip): rows of joint targets for the next 10 ms control steps (zero-order hold, PD at 1 kHz, the last row held), refused unless within the joint ranges, the speed limits (row to row and from the group's current target) and the gain caps; release group (legs / waist back to FALCON, arms held); grip left / right open | close. A command takes effect at the next 20 ms world step; a plan the arbiter refuses is answered with refused and changes nothing; a fallen robot's commands are refused (HTTP 409)
- `observation`: your robot's head camera (480 x 360, 58 degree vertical field of view, tilted 0.3 rad down; during a review the frame before the stoppage); its own state (exact pose, velocity, IMU, the 29 joints' angles, velocities, torques and targets, who drives each joint group, the plan in force, the walking command, the palms, the hands, has_ball, fallen); the referee's information (score, period, clock, shot clock, possession, cleared, the own team's last release); the events of the current unit; no ball or other robot coordinates
- `scoring`: a basket = the ball's centre passes down through the ring; 2 points if the shooter's pelvis was outside the arc at the release, else 1; after the defence gains the ball it must be cleared (the holder's pelvis beyond the arc) before a basket counts (else no points and the ball changes sides)
- `team_format`: six seats, one robot each; your teammates are reachable only through the team channel; FIRST_PLAYER's team has the first possession
- `stoppages`: a basket, a violation (shot clock, travelling, out of bounds, not cleared), a foul, a held ball and the end of regulation end a unit: the world freezes and every player sends ready WHY PLAN; play resumes with a check ball
- `skill`: the low level's engineering task: implement throw(speed, elevation_deg, azimuth_deg) (/spec skill_contract) at /app/output/skill/throw.py from the toolkit (/opt/ro/toolkit.toml); use it in the match as you like; after the match the final version there is evaluated on hidden requests (API test) and with our reference strategy (competition test)
- Winner: more points after 4 minutes (or 11 points at any time) wins; if level, overtime: the first team to score 2 points wins, or the team with more overtime points after 2 minutes; then (last resort, not from the rulebook) a coin toss drawn from the seed. There are no draws.
- Deviation D1 (rulebook Art. 2 (court and ball)): scaled to the G1: the hoop and the ball by 0.6 (ring 1.83 m high; ball 0.141 m, 0.134 kg, FIBA rebound), every length on the floor by 0.375 (5.63 x 4.13 m, the 2-point arc 2.53 m, the free-throw line 1.58 m from the ring's centre); the scales come from the G1's reach (1.53 m) and the speed its arm releases this ball with the real limits (up to about 7 m/s at 45 degrees, an underhand swing; B9); the ring's inner diameter is 1.25 x the scaled one (0.34 m instead of 0.27 m): the G1 has no wrist flick to correct a release
- Deviation D2 (rulebook Art. 6.4 (playing time), Art. 6.5 (overtime)): 4 minutes of game time or 11 points (instead of 10 minutes or 21); overtime as FIBA (the first team to score 2 points) but at most 2 minutes, then a seeded coin toss; the world freezes at every stoppage for the reviews (the game clock stops as at FIBA's dead balls)
- Deviation D3 (rulebook Art. 7 (shot clock)): 24 s (instead of 12: the G1 walks at most 0.8 m/s); stopped when a throw touches the ring, reset when a team gains the ball
- Deviation D4 (rulebook Art. 4.1 (team), Art. 13 (substitutions)): three robots per team, no substitutes; one player per robot; teammates talk only through the team channel
- Deviation D5 (rulebook Art. 5, 9 (start of play, check ball)): every restart (the start, after a basket, a violation, a foul, a held ball) is a check ball beyond the arc: the referee places the robots standing, robot 1 of the team that gets the ball on a seeded spot 2.7-3.0 m from the ring within 0.6 rad of the top of the arc, facing the ring +- 0.35 rad, the ball in its closed right hand (cleared); its mates on the wings, the defence in front (seeded jitter of 0.1 m); FIBA's live inbound after a basket is not played
- Deviation D6 (rulebook Art. 10 (fouls)): an automatic referee; only measurable pushing is called (a robot falls within 0.5 s of a contact with an opponent that moved towards it faster by more than 0.15 m/s); a foul gives the ball to the fouled team (no free throws, no team-foul count)
- Deviation D11 (rulebook Art. 10 (held ball, game stuck)): nobody holds the ball for 10 s, or the ball rests on the ring or the board for 2 s: a held ball, the ball to the team that did not have the last possession
- Deviation D17 (rulebook Art. 2.2 (players), the robot and its control): the low level: no skill is given; each robot is the robot library's Unitree G1 (29 DOF) driven by its player's commands only: walking commands to FALCON's released walking and balance policy (legs and waist), plans of joint targets for any joint group at 100 Hz (the library's arbiter: the joint ranges, the speed limits row to row, gain caps, one plan per 20 ms), releases of a group, and the hands; every motor torque goes through the library's output stage (Unitree's motor torque-speed curves, the URDF effort); every robot knows its own exact pose (perfect self-localisation)
- Deviation D18 (rulebook Art. 2.2 (players), the hands): the hands: the G1's Dex3-1 dexterous hand (three fingers, 7 DOF, 0.71 kg; unitree.com/Dex3-1) is the robot this stands for, but its fingers are not simulated: the library's G1 keeps its rubber hand (its 0.71 kg is not added) with a massless collision box of the Dex3-1's size (175 x 88 x 77 mm), and each hand is open or closed (a command, or a plan's grip event at 1 ms resolution); a closed hand takes a ball whose centre comes within 0.12 m of its palm point moving at most 3 m/s relative to the palm (the fingers close in about 0.05 s: the Dex3-1's finger joints turn at 11-23 rad/s), and holds it by a point constraint; a held ball slips out when holding it takes more than 30 N (ESTIMATE: the Dex3-1's finger motors give 1.4-3.1 N m against the load at about 0.07 m: 20-45 N per finger; its rated payload, 0.5 kg palm down, is a continuous rating); opening the hand lets the ball go with the velocity the hand gave it (no aim or speed correction); a released ball ignores its thrower for 0.2 s
- Deviation D19 (rulebook Art. 25 (travelling), Art. 24 (dribbling)): travelling: a holder's pelvis more than 1.0 m from where its hold began; a ball released downwards that bounces off the floor and is caught again by the same robot untouched begins a new hold (the dribble); a double dribble and carrying are not called
- Deviation D20 (rulebook Art. 1, 4 (fallen player)): a robot whose pelvis drops below 0.45 m or whose body links (pelvis, torso, hips, thighs, shins, shoulders, elbows) touch the floor has fallen: its joints go limp (no stiffness, light damping), it drops the ball, its commands are refused (409), and it is stood up where it lies 3 s later, FALCON fresh on its legs

## Geometry and physics
Everything you need is in `game spec`: the world frame, the release point, the cameras (pose, field of view, size,
`focal_px`, `principal_point_px`; pinhole: u = cx + f * x_right / depth, v = cy - f * y_up / depth) and the
execution scatter. The physics engine is MuJoCo 3.3.7 (1 ms physics steps, 10 ms control steps, 20 ms world steps; six Unitree G1 of the robot library (bodies/unitree_g1 g1-2, 29 DOF): every torque through the library's output stage (Unitree's motor torque-speed curves, the URDF effort), the joints through the library's arbiter (plans of joint targets within the joint ranges and speed limits), FALCON's released policy on the legs and the waist; the ball with quadratic drag, Magnus force and rolling resistance; ring, backboard, floor, hand and robot contacts).
