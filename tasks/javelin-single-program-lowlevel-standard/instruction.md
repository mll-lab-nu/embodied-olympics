# Javelin throw: program play (single)

You play javelin throw against a scripted opponent (you are seat `A`). A Unitree G1 humanoid throws a 500 g javelin in a six-round final (World Athletics rules); it must stay behind the arc and stay standing; the nose turns down in flight and the tip must land first, and the wind changes every round and is read from windsocks in the camera images.
This task is generated from `sports/javelin/sport.toml` (task `javelin-single-program-lowlevel-standard`).

## Time
The world runs in real time at 1/S of real speed (S = `timing.slowdown` in `game spec`); your thinking costs game time. At the end of every unit the world freezes for the reviews.

Whenever the world freezes for a review (after every unit: a point, a shot, a heat; see `game spec`), send `game ready "WHY" "PLAN"` (a short review) before the next unit starts. Write the review yourself and send it from your own shell: a `game ready` sent by a program (or a request without the identity headers that `game` adds) is refused (403) and the review deadline keeps running.

**Deadlines: each one you miss loses the match.**

- **Start window: send `game start` within 30 minutes (1800 s, `start.window_s` in `game spec`); the window opens when the match service starts. If you have not started when it closes, you lose the match (`no_show`).** In real-time tasks the world starts running as soon as all seats have started. Get your control program running first, then start. The preparation window is 30 minutes; check `prepare_left_s` (`game spec`: `phases.left`; the replies of `game start` and `game wait` carry it in `deadlines`).
- **Review time limit: in every review (the world frozen after a unit) send `game ready "WHY" "PLAN"` within 5 minutes (300 s) of the freeze. If you have not, you lose the match (`ready_timeout`).** You may change your program during a review, but only what fits in the time limit, with `game ready` sent before it ends: the review is not development time. Watch for the freeze (`game status`: `phase` is `review`) so that you never miss one while you work on something else.
- **Session end: the match is graded when your session ends: stay until it is over. If your session ends before the match is over, you lose the match** (a valid result, success 0), also if you never sent `game start`. Your session is your seat: if your session ends, your seat ends and unfinished matches count as abandoned. While a match is running, keep the session alive and wait with sleep or `game wait`.

## Write a program
You may write a program that observes, measures in the images, computes your next action and sends it, without a
new model response for each action. You stay in the loop: watch its log, and stop, fix and restart it whenever
needed. Only you send `game start` and `game ready`.

- Use only the camera images, the service's replies and this document; no simulator internals or hidden state.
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
- Your container: Python 3.12 with numpy, SciPy and Pillow; also mujoco==3.3.7, absl-py==2.5.0, etils==1.14.0, fsspec==2026.9.0, glfw==2.10.2, PyOpenGL==3.1.10, typing_extensions==4.16.0, zipp==4.1.0. Your toolkit is /opt/robot/toolkit.toml: your robot's own models, /opt/robot/robot_only.xml (the robot alone, a site grip where the javelin is held) and /opt/robot/thrower.xml (the robot holding the javelin on flat ground: the match's physics without the scenery and the air), MuJoCo at the simulator's version, and the robot library as the simulator has it (/opt/robot/bodies: the G1, its servo and joint arbiter, the walking policies, the IK library bodies/control/kinematics.py): with it your own simulation of the robot follows a command sequence exactly as the match does. There is no throw skill and no library of throws at this level: you develop throw yourself (game spec skill_contract), and the match is graded as before; no internet during the match. Keep your scripts, logs
  and notes in `/app/output/`.

## Your engineering task (low level): your skill plays the match
At this level you are the robotics engineer: the platform does not give you the skill `throw` (the high level's
action); you implement it yourself from your toolkit, and **the match is played with your implementation in the loop**:
your program decides when and where, your skill turns each decision into the robot's commands.

- Skill API: the contract (request ranges, what is measured, the tolerances, success) is `skill_contract` in `game spec`.
- Deliverable: `/app/output/skill/throw.py` (plus any files it needs in `/app/output/skill/`) with
  `throw(speed, angle, heading, *, state, spec) -> one low-level command (stance | plan | walk | handback) or None`; optional: `step(*, state, spec) -> a command or None (called every 20 ms after throw until the trial ends: the next part of a plan, corrections, a run-up)`. It may use numpy, mujoco, the toolkit under /opt/robot (the models, meshes, the IK library, the walking policies) and files inside /app/output/skill; module-level memory between calls of one request; state = the observe state (no images), spec = game spec at the low level; no network, no other files, no other processes. It must be deterministic; time limits per call: load 30 s, throw 5 s, step 1 s.
- Toolkit: `/opt/robot/toolkit.toml` lists everything you are given (joint_interface, robot_model, thrower_model, g1_model, g1_body, g1_declaration, g1_falcon, g1_agile, g1_kick, g1_package, g1_license, g1_meshes, g1_meshes_25k, g1_policy_license_falcon, g1_policy_license_agile, g1_policy_agile_g1_velocity_height_npz, g1_policy_license_unitree_rl_gym, g1_policy_falcon_g1_29dof_npz, g1_policy_g1_deploy_mujoco_yaml, g1_policy_motion_npz, robot_library_init, servo, selfcollision, limits, sources, assembly, hands, control_init, arbiter, ik_library); not given: throw.
- Practice requests: `/opt/robot/throw_cases_public.jsonl` (public; the evaluation uses hidden requests of the same kind).

### The skill in the loop
- To play `throw`, send it as an action: `game act '{"type": "throw", ...}'` with the fields of `skill_contract`. The
  simulator calls your `throw.py` in a sandbox of its own (a separate container: no network, no simulator files, a
  private copy of `/app/output/skill/`, the toolkit at the same paths as in your container) with `state` = your observation
  without images (`state["step"]` = the control step your call arrived) and `spec` (`skill_contract`, the toolkit, the
  robot's kinematics and limits, and `timing`), and applies the low-level command your function returns.
- **Your skill's computation counts.** The world runs on while it computes (1 wall second = 1/S game seconds, S =
  `timing.slowdown`); its command takes effect at the first control step after it returns (the reply's
  `took_effect.step`; `t` counts from `state["step"]`). If it raises, times out, returns nothing or an invalid command,
  nothing happens: the reply's `skill.error` says why, `skill.status` shows the loaded version and any load error.
- If your module defines `step(*, state, spec)`, it is called every 2 control steps during
  the match (in the background, its compute counts the same way); a command it returns is applied when it returns.
- Low-level commands that bypass the skill are refused (HTTP 409) in your trial every plan, walk and handback goes through your throw.py (throw, then step every 20 ms); send them directly and they are refused (409); a stance you may send yourself before the robot moves; `stance` at any time.
- The simulator loads your skill when the match starts and, at the start of every unit (a point), reloads it if its
  files changed: improve it between units (write each file completely, e.g. write and rename). Every call is logged
  with the sha256 of the files it ran (artifact `inloop_<seat>.jsonl`). Have `/app/output/skill/throw.py` in place before you send
  `game start`.
- After the match the platform takes your FINAL `/app/output/skill/` and evaluates it in a separate isolated container (no
  network, its own process): the API test (hidden requests: the success rate under the contract) and the competition
  test (our fixed reference strategy calls your `throw`). The match itself is graded as before.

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
| `game stance X Y FACING` | `POST /act {"type":"stance", ...}` | one action (`game spec` lists the fields and ranges) |
| `game ready "WHY" "PLAN"` | `POST /ready {"why":"...","plan":"..."}` | your review after each of your actions |

Errors: 400 = an invalid action (nothing happens), 409 = not now (not your turn, or a review is due), 429 = an action
for a robot whose previous action is still in flight, or more requests than your seat's limits (`game spec` -> `request_limits`:
requests per second and open requests, derived from the control period, the slowdown and your robots; empty body: retry more slowly).

## Rules
- a Unitree G1 humanoid throws a 500 g javelin in a six-round final (World Athletics rules); it must stay behind the arc and stay standing; the nose turns down in flight and the tip must land first, and the wind changes every round and is read from windsocks in the camera images.
- `world`: {"origin": "where the arc crosses the runway's middle line, on the ground", "+x": "down the runway, the middle of the landing sector", "+y": "left", "+z": "up"}
- `arc_radius_m`: 8.0
- `sector_deg`: 28.96
- `runway_width_m`: 4.0
- `implement`: {"mass_kg": 0.5, "length_m": 2.0, "tip_to_cg_m": 0.83, "diameter_m": 0.022, "head_length_m": 0.25, "pitch_inertia_kg_m2": 0.155}
- `aero`: {"cp_behind_cg_m": 0.196, "k_lift": 0.03, "k_cross": 0.7, "k_axial": 0.35, "k_damp": 0.6}
- `air_density_kg_m3`: 1.2
- `gravity_m_s2`: 9.81
- `flight`: the javelin flies as a rigid body under gravity and an air load on its velocity relative to the air u = v - wind: with q = 0.5 rho |u|^2, S = length x diameter and the angle a between u and the javelin's axis, a normal force q S (k_lift sin a cos a + k_cross sin^2 a) against the part of u across the axis, acting at the centre of pressure cp_behind_cg_m behind the centre of mass (it turns the nose down along the path); an axial drag q (12 pi d^2 / 4) k_axial cos a |cos a| along the axis; and a pitch damping torque -q S k_damp length^3 / (8 |u|) times the angular velocity across the axis
- `wind_max_m_s`: 5.0
- `wind`: horizontal and uniform; a new wind each round (speed uniform from 0 to wind_max_m_s, any direction), the same for every athlete of the round; no wind numbers are given: read the windsocks
- `windsock_full_speed_m_s`: 10.0
- `windsocks`: a windsock points downwind and droops below horizontal by 90 deg x (1 - speed / windsock_full_speed_m_s), horizontal at that speed or more; 1.8 m long, 5 stripes (orange at the mouth, orange-white-orange-white-orange); two, on 4 m poles beside the sector (/spec `windsocks` gives their mouths)
- `release_jitter_s`: 0.002
- `settle_s`: 1.0
- `trial_cap_s`: 60.0
- `scatter`: the gripper lets go release_jitter_s (1 sigma, clipped at 3 sigma) early or late, its effect growing with the speed of the hand; each player's execution scatter is independent of the opponent's within a match (its own seeded stream, the scripted robots' too: your errors cannot be read off another athlete's throws)
- `plan`: low level, from the athlete on turn: game stance X Y FACING (before the robot moves: it stands ready in its stand, /spec robot.stand, held there by a plan of the sport, with its pelvis over (X, Y) on the runway (X from -36 to -1, Y from -1.5 to 1.5), facing FACING deg, 0 = +x, + = left); then, as often as you like (game act), plans of the robot library's joint arbiter: {'type': 'plan', 'groups': G, 'rows': [[targets], ...], 'release_s': T} with G one of the joint groups' combinations (default 'legs,waist,arms': all 29 joints; columns in /spec robot.groups order, the joints of /spec robot.joints): row i is the targets held over control step k0 + i (zero-order hold, 10 ms; k0 default: the next step), at most 300 rows; the servo's law is /spec robot.servo.law: each motor torque kp (target - q) + kd (qd - q') + tau within its torque-speed curve (/spec robot.joints motor) and peak torque; optional 'qd' and 'tau' (a row each per row: the joints' speeds and torques fed forward), 'kp' and 'kd' (both or neither, one per column, up to /spec robot.servo kp_max and kd_max per group; default: the gains in force, every trial starting with /spec robot.servo kp, kd). A plan whose rows move a joint faster than its max_speed (row to row, or its first row from the target in force) is refused with the reason, and so is a second plan within 20 ms; a plan replaces the groups' current one from its first row, and the last row holds when the rows run out. Optional 'k0': the match's control step (observation step) of row 0, ahead only for groups already under a plan: until then their current plan goes on (the two go to the arbiter as one plan, at most 300 rows in all), rows of steps already past are skipped, and T counts from the start of step k0 (at once if that is past). One request is at most 64 KiB (about 190 rows of all 29 joints with qd, 330 without): send a longer motion as several plans, each with its k0 where the one before ends; they join exactly whenever they arrive. {'type': 'walk', 'vx': VX, 'vy': VY, 'wz': WZ}: the robot's walking policy (/spec robot.walk; planned legs are handed back to it first); {'type': 'handback', 'group': G}: the legs back to the walking policy, the waist or the arms to the robot's hold. With T >= 0 the hand lets go T s after that plan starts (plus your timing error; once per trial). After the javelin lands the robot must stand settle_s more with only its feet on the ground; a trial without a release ends after trial_cap_s
- `high`: high level, from the athlete on turn, once per trial: game throw SPEED ANGLE HEADING: the planner stands the robot where the throw of /spec throws nearest to that release was measured (its stance: x, y, facing), turns it in place by up to 20 deg so that the throw leaves at HEADING, and throws it at once (speed m/s, angle above horizontal, heading 0 = +x, + = left; a unit of distance is 10 % of the speed, 5 deg of angle, or 5 deg of heading beyond the 20 deg turn); there is no stance command at the high level; /spec throws lists the javelin's throws of this robot: each technique with its release shifted up to 40 ms either way, the release as the robot measures it in still air from a standing start at its stance (speed, angle, heading against the facing), the ones that stand, each with valid_share: how often its technique's throw (unshifted, from its stance) was valid in 30 rounds of a match's wind and gripper timing error; a request farther than 1.5 units from every throw is refused (HTTP 400), naming the nearest. The throw becomes one low-level plan of all 29 joints with their speeds (its stance, joint targets and release time).
- `robot`: the robot library's Unitree G1 humanoid (bodies/unitree_g1: 1.32 m, 33.3 kg, MuJoCo Menagerie's model; no hand mounted): each leg 6 joints, the waist 3, each arm 7 (3 at the wrist), Unitree's motors with their speed limits, peak torques and torque-speed curves; it stands on four contact spheres under each foot; the javelin is held at its grip (its centre of mass) across the right palm, its tip to the robot's left at the stand (/spec robot.hold), and passes through the robot's body without touching it; /spec robot has the joint table (range, max_speed, max_torque, motor curve), the groups, the servo (law, default gains, caps), the walking policy's command range, the stand, and the robot's MJCF (a site grip where the implement is held) for your own simulation
- `measuring`: a valid trial: the javelin is thrown over the shoulder (D6); no part of the robot touches the arc, the lines from its ends or the ground beyond them until the trial ends, settle_s after the javelin lands (TR 32.14.4; D1); the tip of the metal head touches the ground first (TR 38) beyond the arc inside the sector lines (TR 32.16); its mark is the distance from where the tip first lands to the inside edge of the arc along the line to the arc's centre, rounded down to the centimetre (TR 32.20); otherwise a failure (X)
- `series`: 6 rounds; rounds 1-3 in the draw order (bib 1, 2, ...), rounds 4-6 in the reverse ranking after round 3 (athletes without a valid mark first, in draw order) (TR 25.5); each athlete is credited with the best mark; a tie is decided by the second best mark, then the third best and so on (TR 25.22)
- `images`: during your trial: while your robot stands ready, and on request once it moves (game observe '{"images": true}'): two camera tiles, behind (from behind the runway down the sector) and side (from beside the landing area), both showing the windsocks; the runway and the arc, the sector lines and an arc every 10 m from the arc (thicker at 50 m); a magenta peg marks where your last valid or invalid trial first landed; the distance boards are drawn only; /spec `cameras` gives every camera's pose and intrinsics
- `body`: observation.body: last_release (the javelin's state as your hand let it go last time, as your robot measured it: t (s from that trial's whistle, the clock of trial.t_s), pos (m, world frame), speed (m/s), angle (deg above horizontal), heading (deg, 0 = +x, + = left), attitude (deg: the javelin's axis above horizontal)), and during your trial its sensors: joints, joint_speeds (joint encoders, /spec robot.joints order), pelvis_quat (pelvis orientation, w x y z), pelvis_gyro (pelvis angular velocity in its own frame, rad/s), fallen (the pelvis below fall_z_m), holding (the implement still in the hand), control (who drives each joint group: plan, walk, handover, hold); observation.trial: yours, t_s (game time since the whistle), moving, released
- `field`: single format: you and 7 scripted robots of the configured level (1-3) contest one final; you succeed by winning it. The scripted robots throw a standing technique of their level, aimed a few degrees apart; from round 4 one that does not lead the final (yours included) throws its level's bolder technique (farther, valid less often); they do not read the wind
- `field_levels`: {"1": {"technique": "level1", "spread": 6.0}, "2": {"technique": "level2", "spread": 6.0}, "3": {"technique": "level3", "spread": 4.0}}
- `reference_m`: 18.88
- `rounds`: 6
- Winner: the better best mark wins; if equal, the second best mark, then the third best and so on (TR 25.22); if every mark is equal, a drawing of lots from the match seed decides (last resort, not from the rulebook). In the single format you are compared with the best of the scripted robots in the same way. There are no draws.
- Deviation D1 (rulebook TR 32.14, 32.17, 38.1): a robot throws: the robot library's Unitree G1, the javelin at its grip in a fixed hold of its right hand (no fingers); it is a failure if it touches the arc, the lines from its ends or the ground beyond (TR 32.14.4), or if any part other than its feet touches the ground before settle_s after the implement lands (in place of TR 32.17: the robot does not walk out); the runway's side lines and turning one's back to the arc (TR 38.1) are not judged
- Deviation D2 (rulebook TR 25.17): each trial is played in real time at 1/slowdown of real speed (your thinking costs game time); the 1-minute limit counts game time from the whistle (trial_cap_s): a trial without a release by then is a failure
- Deviation D3 (rulebook -): the wind changes once per round and is the same for every athlete of the round (identical conditions within a round)
- Deviation D4 (rulebook TR 25.22): a complete tie (every mark equal) is not shared (the rulebook declares a tie): a drawing of lots from the match seed decides (last resort)
- Deviation D5 (rulebook TR 25.5): single format: the final is filled with 7 scripted robots of one level (they throw through the same world: same robot, wind and scatter)
- Deviation D6 (rulebook TR 38.1): the throw over the shoulder, measured on the robot: as the hand lets go, the origin of right_wrist_yaw_link (the throwing hand's wrist) is at least as high as the origin of right_shoulder_pitch_link (the throwing shoulder); slinging and hurling are not otherwise judged
- Deviation D7 (rulebook TR 38 (the javelin)): every athlete throws the 500 g javelin of the under-18 women (the lightest of the rulebook; 2.00-2.10 m long, its centre of mass 0.78-0.88 m from the tip): the G1 (35 kg) weighs about 40 % of a senior thrower, and 40 % of the men's 800 g is 320 g. Its pitch inertia and centre of pressure are the men's javelin's (0.42 kg m^2, 0.255 m behind the centre of mass) scaled by mass x length^2 and by length

## Geometry and physics
Everything you need is in `game spec`: the world frame, the release point, the cameras (pose, field of view, size,
`focal_px`, `principal_point_px`; pinhole: u = cx + f * x_right / depth, v = cy - f * y_up / depth) and the
execution scatter. The physics engine is MuJoCo 3.3.7 (1 ms steps): the robot library's 29-joint Unitree G1 (bodies/unitree_g1: Unitree's motor curves and limits, every torque through the library's servo) stands on the ground and follows the player's plans through the library's joint arbiter; the held javelin (weld grip) is let go at a set time and flies as a rigid body with a crossflow model (kit.aero.Slender) in the round's wind until it first lands; the robot collides with itself (the library's self-collision: arms with the body and the legs, arm with arm, leg with leg; bodies/selfcollision.py) and the held javelin with the robot (but the hand holding it and the link above): contacts block, hard hits are recorded in the match record (self_collision), not penalized.
