# basketball3x3 (Engineer track)

FIBA 3x3 basketball for six simulated Unitree G1 humanoids of the robot library (`bodies/unitree_g1`). The official
formats are the coach formats (the owner, 2026-10-22): `match` (one seat commands team A's three robots against the
platform's scripted team, levels 1-3) and `duel` (two such seats); `team` (one coding agent per robot, seats A1-A3
against B1-B3, teammates talk only through the core's team channel) is a preview. One track is published, the **Engineer track** with **open robot control** (`[modes.low] official = "open"`, low-9): every
joint of a player's robot, legs included, through the robot library's open-control arbiter with the real limits;
FALCON's released walking policy is an optional walking service whose use is recorded; a public toolkit (the robot
library itself, an IK library, a practice simulator). No skill is given. A throw of the player's own
(`/app/output/skill/throw.py`) is optional: if present it is evaluated after the match as a diagnostic, reported
separately, never scored.

## Formats, termination and the safe action (low-9)

* **Coach formats** (`[formats.match]`, `[formats.duel]`): a coach seat commands its team's three robots; every act
  names its robot (`"entity": "1" | "2" | "3"`, `"robot"` as an alias; the core keeps one act in flight per robot and
  takes batches); its observation holds each robot's own state (`robots`) and its image one head-camera tile per
  robot (`head1`-`head3`, `[observation] columns = 3`). One review per side; the platform side has none. Tests E22.
* **The scripted team** (`coach.py`, private; format `match`, the side `opponent`, team B): each of its robots is
  played by its own player on what a team-format seat of that robot gets and that robot's head camera, through the
  entrant's action layer. It plans off the world thread (`Match.platform_commands`: snapshots handed to its own
  process, `python3 coach.py peer`), every 5 world steps, and is recorded, so a replay applies its commands without
  planning (E23). Platform parity (core 0.4.7, `core/parity.py`): each player reads the state of its snapshot's step
  and the head-camera frame a seat's camera delivers then (2 steps older, `[observation] latency_steps`, through
  `core.parity.PlatformLink`); its decision step is the snapshot + 3 (`coach.LEAD_STEPS`, its planning budget: a
  reaction delay of 60 ms) and its commands take effect the seat's D + L = 0 steps after it (`decided_step`,
  `info_steps`): handicaps only, nothing declared in `[[asymmetry]]`; `[parity] checked = true`. The levels are
  **placeholders** of 2026-10-22:
  L1 `shootnow` (the holder shoots at once, the others stand), L2 `reflex` (L1, the others chase a ball they see), L3
  the camera reference team; default level 2 when `RO_LEVEL` is empty.
* **The reference on a coach seat**: `builtin_players.Reference` given a coach seat's /spec is a `CoachReference` (a
  Reference per robot on its part of the observation and its tile; one act per call: the holder first, then the robot
  that has waited longest), so every entry naming `builtin_players:Reference` plays every format.
* **Termination** (D23, `[termination]` max_units 41, max_unit_sim_s 480, max_sim_s 480): at most 40 reviewed
  stoppages (reviews of 120 s); every later stoppage restarts at once inside its world step (its check ball, the ball
  to the team its rule names; events `stoppage`, `restart`; referee `reviews_left`); the match ends at 480 s of world
  time (referee `world_time_left_s`): more points wins, if level the seeded coin toss. Worst case 1800 + 41 x 120 +
  480 x 10 = 11,520 s of wall time. Tests E20.
* **The safe action** (`[safe_action.engineer]`, `plugin.SILENCE_S`): a seat silent for 2 s of world time has each
  robot finish the rows of its legs and waist (a plan's or a joints command's) and then stand on the walker (walk 0;
  the waist and the arms hold their targets, the hands are kept); a side that leaves stands at once
  (`Match.failsafe` park), never zero torque. Tests E21.

## The robot and its control (B0: the real limits)

* **Robot**: `bodies/unitree_g1` (g1-4, 29 DOF, 33.3 kg) mounted by the library (`B.mount`), no attachment. Robot k's
  collision geoms get contact bit k on the compiled model, and its bodies the matching `body_contype` /
  `body_conaffinity` (MuJoCo's broad phase filters body pairs by them; low-1 and low-2 set only the geoms' bits, so
  two robots passed through each other: the #58 pre-review's B1) (`world.contact_bits`: robots touch each other, the
  floor and the ball; the library's convention keeps robots apart). A foot stands on its 4 sole spheres; its box (the
  library's kick strike box, the size of the drawn foot) gets a foot bit: it touches the other robots, their feet and
  the ball, never the floor (low-7: without it two robots' feet passed through each other by up to 5 cm). Test E12:
  two robots walking into each other touch, their feet too.
* **Self-collision** (#44, real limits B0): each robot carries the library's self-collision pairs
  (`bodies/selfcollision.py`, body.toml `[self_collision]`: arm x body, left x right arm, leg x leg, shin x foot), with
  this sport's hand boxes (`world.self_collision_plan`); recorded per robot (`World.summary()["self_collisions"]`), not
  penalised. An arm driven across the chest stops at the torso (1.8 mm deep; without the pairs 8.5 cm, pre-review S5).
* **One limit / servo path, open control** (low-9): every robot is driven only through the robot library's
  open-control arbiter (`bodies/control/opencontrol.py` OpenArbiter, unchanged; `world.RobotArbiter` adds only the
  referee's two physical states: limp after a fall, the check ball's carry pose); every motor torque goes through
  `bodies/servo.py` `Actuators` (Unitree's motor torque-speed curves, the URDF effort). A `joints` command's targets
  are saturated at the joint ranges and at the speed limits from the previous step's target and counted (`tests`
  E24); a plan is refused outside the joint ranges, faster than the speed limits (row to row and from the group's
  current target) or above the gain caps (E2). Gains `capped` (the player's kp / kd within body.toml [lowlevel]
  caps, else the platform's) and feed-forward torques allowed (`[modes.low] gains`, `feedforward`).
* **Walking and balance: FALCON, optional** (Zhang et al., *FALCON: Learning Force-Adaptive Humanoid
  Loco-Manipulation*, arXiv 2505.06776, L4DC 2026; github.com/LeCAR-Lab/FALCON, MIT): the released G1-29DoF policy
  as the robot library runs it (`bodies/unitree_g1/falcon.py`, walker `falcon_legs`: the legs only, no wrist
  residual; `[modes.low] walker`). It holds every robot standing after the referee's placement; a `walk` (or `joints`
  with `walk`) gives it the legs at once, 29 joint targets take them back, and while the player has them it runs in
  the shadow (its leg targets in the observation). Its use is recorded per robot over the match (`final_fields`
  `walker_usage`, E25), not scored. low-8 ran the sport's own FALCON port (`falcon.py`, `seat/lib/falcon_policy.py`,
  removed) on the legs and the waist, with a heading hold at gain 3 and the history filled with the first frame. The
  library's starts from a zero observation history at every reset, which turned a robot placed in the carry pose
  about 0.11 rad in its first second (0.19 rad in 4 s) and spoilt the check-ball throw (undefended check-ball shots,
  seeds 1-12: 5/12, low-8 9/12; with the warm start 7/12): the sport warm-starts it at every referee placement (`world.RobotArbiter`,
  `[modes.low] walker_warm_start`: its history filled with the placed robot's first frame, as if it had stood
  there; 0.02 rad in 1 s). Walking straight it holds its heading less well than low-8's port (0.13-0.19 rad over 4 s
  at 0.3-0.6 m/s against 0.01-0.03); its steady speed for a command is the same (0.47 m/s for 0.5).
* **The hands (D18)**: the Unitree Dex3-1 (three fingers, 7 DOF, 0.71 kg; unitree.com/Dex3-1) is the hand this stands
  for, but its fingers are not simulated: the library's G1 keeps its rubber hand (the 0.71 kg is not added) with a
  massless Dex3-1-sized collision box; a hand is open or closed; a closed hand takes a ball within 0.12 m of its palm
  moving at most 4 m/s relative to the palm (the fingers close in about 0.05 s at 11-23 rad/s and the arm gives; at
  3 m/s no 3 m pass of an upper-bound passer was caught, at 4 m/s all 28 of 2-3 m); a held ball slips out above 30 N
  (an estimate from the finger motors' 1.4-3.1 N m); an opening hand lets the ball go 0.05 s after its command (the
  fingers opening, an estimate), in a game with a seeded jitter of 2 ms per opening (each team its own stream, the
  first team's 1 and the other's 2, so the two matches of a pair swap them; none in the skill and B9 tests), with the
  hand's velocity (no aim or speed correction).

## The game (FIBA 3x3 2024 with the deviations of `sport.toml`)

* **After a made basket play goes on** (FIBA Art. 9.1, D5): the net (`court.py` `NET_*`: a ball through the ring is
  slowed in a cone under it; without it a made basket flew on past the baseline at 2.8 m/s) drops the ball under the
  ring; the other team takes it there and must clear it beyond the arc; the scoring team may not take it inside the
  no-charge semicircle. Not taken within 4 s, or dead on the floor: the referee hands it to that team's robot nearest
  the ring, where it stands. The start and every dead ball restart with a check ball at the top of the arc, the
  holder's defender 1.1 m in front of it, live 0.5 s after the referee's placement (the defence sets; until then the
  holder's hand does not open, the ball cannot be taken and the clocks stop). Screening step 4: the G1's throw takes
  about 1.4 s from the decision to the release and a pressing defender a step away blocks it; with the defender
  0.95 m away pressing teams made 4-7 % of their check-ball shots, at 1.1 m 54 %, at 1.2 m or more 70-80 % (an
  alternating shoot-out). Robots that fall in the same step are judged together (a push on each team: a double
  foul, the ball stays).
* **Walking with the ball is dribbling** (D19; the G1 has no dribble): a holder that walks is dribbling until it has
  stood for 0.5 s; then it may not dribble again (1 m: travelling). While it dribbles, an opponent's closed hand that
  reaches the ball takes it (a steal; the ball so taken cannot be stolen back for 1 s); a held ball is taken only by
  knocking it loose (more than 30 N). Measured (step 2 of the screening, upper-bound players with the true state): a
  walker that does not shield the ball lost it in 7 of 8 approaches; a slow reach at a standing holder's ball never
  knocked it loose, a swipe from in front always did.
* **A ball on the floor is dead** (D22): the G1 cannot take it (FALCON's lowest palm is about 0.29 m above the floor,
  the hand reaches 0.12 m; whole-body plans that bend lower fall), so a loose ball below 0.40 m for 1 s is a held
  ball, the defence's.

## The joint interface (per robot; a coach seat's act names its robot, `entity`)

`joints {q, walk, qd, tau, kp, kd, grip}` (OpenArbiter.command: 29 targets or the 17 of the waist and arms, one row or
up to 300, saturated and counted) | `walk {v}` (FALCON, optional) | `plan {groups, q, qd, tau, kp, kd, grip}` (rows of
joint targets at 100 Hz, refused beyond the limits) | `release {group}` | `grip {left, right}`; hand events at 1 ms in
a joints command or a plan; observation: the robot's own state (exact pose, IMU, joints with targets and torques,
owners of the joint groups, the plan in force, the walker and its shadow leg targets, the joints saturated this step,
palms, hands, its dribble), the referee, the team's events, the head camera (480 x 360, 58° vertical, the D435i
stand-in). /spec carries every number (`robot`: `seat/lib/g1_spec.json`; `open_control`: OpenArbiter.spec()).
The match record: `walker_usage` and `saturation` per robot (final_fields).

## The toolkit (`seat/toolkit.toml`, shipped to `/opt/ro`)

Toolkit 2.0.0 (low-9): `g1_robot_only.xml` (the match's robot alone: `toolkit_build.py`; its collision meshes in
`meshes/`, the match's self-collision pairs, no visual meshes), `g1_spec.json` (the interface's numbers, with
`open_control`), the robot library itself under `/opt/ro/bodies` (the package, the servo path, the arbiter and
OpenArbiter, the G1's body, declaration, model and meshes, FALCON's code, weights and MIT licence), `kinematics.py` (the
library's IK library, unchanged: it keeps the arms out of the body when the model has self-collision pairs) and
`g1_practice.py`, a practice simulator of the robot alone with the ball and this sport's hands, executed by the
library's own code (the rig, OpenArbiter, FALCON): with one robot it reproduces the match's robot to floating-point
precision (`tests` E9: the same release and pelvis, also with the legs on the player's joints). `Practice.sync(state)`
sets it to an observed state (rehearsals). `LICENSES/`: the G1 model's and meshes' BSD-3-Clause.

## The optional diagnostic: `throw(speed, elevation_deg, azimuth_deg)` (`skill_api.py`)

Optional and never scored (open control): if the player's final `/app/output/skill/` holds `throw.py`, it is evaluated
after the match and reported separately. A shot and a pass are both throws. Measured: the ball's velocity at the release (speed within 0.10 m/s + 2 %,
elevation and azimuth within 2°) and where it leaves the hand (within 0.05 m of the release point the reference
strategy aims from: 0.16 m ahead of the pelvis and 0.235 m to its right in the frame of the requested heading, 0.64 +
0.0032 x elevation m above the floor; `skill_api.RELEASE_POINT` = `builtin_players.RELEASE`), released within 2.5 s, no
fall, no slip, standing. `lowlevel/evaluator.py`: the API test (hidden requests from our reference players' matches,
kept if our implementation delivers them), the competition test (our reference team with the evaluated throw, one
process per robot, step() every 0.1 s, the team-program tick, where the API test calls it every 20 ms: a skill times
itself from `state["t"]`, never by counting calls; against our reference team), `make-cases`.

* **Reference** (`lowlevel/reference/`, also the platform's implementation): an underhand swing of the right arm. Aim
  with a plan of the waist (low-9; FALCON's waist command in low-8) while FALCON stands on the legs; a wind-up plan
  that holds the legs (FALCON is out of the loop from here) and turns the waist by the last aim correction; the swing
  at shoulder speed w with the hand opening at the requested elevation; the legs back to FALCON 0.1 s after the
  release (at once: open control has no blend); the reference player turns the waist back to straight afterwards.
  Calibrated in the practice simulator (`calibrate.py`: 270 swings over 9 waist angles x 30 shoulder speeds, twice:
  0.2 s after the robot is placed, and after it stood 3 s; recalibrated for low-9 on the open-control path with the
  warm-started walker: no fall in the swings, 64-68 slips, where low-8's fresh table had 53 falls), then refined per
  request by rehearsals in the practice simulator synced to the robot's state (at most five). Hidden API requests
  (low-9, 12): the table alone 7/12 within the tolerances, the rehearsed throw 5/6; the misses are mostly the release
  point (0.051-0.060 m from the contract's point, measured on low-8's throw; 0.05 m allowed). low-8's table on the
  low-9 path: 1/6 (azimuth +1.5 to +6.9°).
* **Boundary** (`lowlevel/boundary/`): the arm slewed straight at its speed limits to point along the elevation, the
  hand opened when it gets there: no swing.
* **B9** (`tests`, `test_b9_shots_feasible_under_the_real_limits`): an upper-bound shooter (the true ring position, our
  throw, a search over the elevation and a small speed correction) makes baskets from at least 90 % of 16 legal spots
  2.0-2.9 m from the ring. With the real limits the G1 releases this ball at up to about 7 m/s (45°), from about
  0.8 m above the floor; closer than about 1.8 m it cannot bring the ball down into the ring.

## The reference player (`builtin_players.Reference`)

Camera-only (an orange threshold in the head image, the ball placed along the pixel's ray), one command per call, no
messages between the seats (a team plan every robot knows, and the referee's events). The holder: not cleared and
inside the arc, it dribbles out (walks, round a blocker) to 0.2 m beyond the arc; then stands still 0.8 s facing the
ring (a check ball's placement counts as a settled stance; it starts the throw when the ball is live within 1 s, the
hand opens after) and shoots through our
throw (an arc of 52-60° drawn per shot from its seed, else the steepest from 60° down, whose flight comes down into
the ring at 30° or more; the two calibration tables are embedded: `GRID_B64` for a throw started within 0.5 s of a
check ball's placement, `GRID_SETTLED_B64` for any other). After the other
team scores, robot 1 goes under the ring with its hands where the ball falls out of the net, its mates beyond the arc.
On defence it presses: every robot steps to the other team's held ball it sees at 0.5 m/s, arms forward and hands
closed (the ball not seen: spots between the ring and the arc). A loose ball within 2.5 m: walk to it with both hands
forward and closed. No passes. Its commands are the same joint-level actions any program can send (`walk`, `plan`
with hand events, `grip`; low-9: the throw's aim by a plan of the waist, at least 0.21 m/s while short of a spot, the
waist turned back to straight after a throw); it uses FALCON for walking and standing (recorded in `walker_usage`).

## Known issues

* **The scripted team's levels are placeholders** (coach.py, 2026-10-22), not calibrated against the entrant's oracle;
  under platform parity they have only handicaps against the entrant (a decision every 5 world steps, a 3-step
  reaction delay, each robot on its own state and camera; in real time no decision before their process has
  started). No hidden-seed cells are registered for
  `match` and `duel` yet (the 20 hidden seeds of low-8 are in the cell `team`).
* **The reference's throw on low-9 is less accurate in matches** than on low-8 (reference vs reference, seeds 3-8:
  field goals 57/150 = 38 % against 51/91 = 56 %; undefended check-ball shots 7/12 against 9/12; the throw starts at
  the placement, and the library walker's heading hold is weaker). Not tuned: the court changes in a later revision,
  which rebuilds the throw.
* **Restarted for the release** (2026-10-22): low-8 was frozen on 2026-10-16 (20 hidden seeds in the cell `team`;
  screening report: docs/screening/basketball3x3.md, whose numbers are low-6 / low-7's); low-9 changes the
  interface (open control, the library's walker) and has not been screened again.
* **The library's FALCON after a placement** (low-9): the robot library's walker starts from a zero observation
  history at every reset (FALCON's deployment script does); the sport works around it with its warm start (above)
  until the library offers one (the maintainers).
* **The reference plays no team game yet, and the game is mostly check balls.** Reference vs reference (screening step
  4 on low-6): live-ball shots 11 of 2051 in 800 games (both teams press; a pressing robot a step away blocks the 1.4
  s throw); check-ball shots 57 %. After a made basket the referee hands the ball to the other team under the ring,
  the scorers press it into a dead ball (D22) and get the next check ball: the first dead ball after a basket went to
  them 3190 of 3314 times (96 %). "Make it, take it". No passes.
* **The first team wins 446/800 (55.8 %), +5.8 pp [+2.3, +9.2]** (the screening's gate is ±5 pp): the team with a
  check ball usually gets the next one too; paired matches (both first orders) cancel it. Accepted by the owner
  (2026-10-14).
* **Hidden Dex3-1 mass**: the 0.71 kg hand is not in the model (the library has no Dex3-1 attachment yet).
* **tools/live.py** runs every local seat from one address: `core/http.py` gives them the first seat's 4 request slots
  (six seats share them).
