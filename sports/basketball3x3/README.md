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

## The court (low-10, the owner 2026-10-26; study C of 2026-10-22/23)

* **FIBA's official 3x3 court at full size** (`court.py`): the 15 x 11 m half court, the 2-point arc at 6.75 m, every
  line, the ring at **3.05 m** (`court.RIM_Z`: one named constant; FIBA mini-basketball's 2.60 m is the one-line switch
  `RIM_Z = 2.60`), the official backboard (1.80 x 1.05 m, lower edge 0.15 m below the ring, front 0.151 m behind the
  ring's inner edge), bracket, stanchion (2 m behind the baseline) and net (0.45 m). low-9 and earlier scaled the floor
  by 0.375 (partly from FALCON's walking speed) and the hoop by 0.6 (ring 1.83 m): both gone.
* **Two deviations, sized by the robot (D1)**: the ball is FIBA's 3x3 ball x 0.6 (0.141 m, 134 g, FIBA's rebound):
  the Dex3-1 hand cannot hold the 0.23 m, 0.6 kg ball in one hand; the ring's inner diameter is 0.34 m, 1.25 x the
  ring proportioned to that ball.
* **Feasibility** (`tests` B9, D1's data): study C's upper-bound free-standing whole-body underhand thrower (the Dex3-1's
  mass, open control with capped gains and feed-forward, every real limit, the 30 N grip, standing 1 s after the release;
  up to 11.7 m/s) scores at least 90 % under the 2 ms release jitter from 15 of the court's 16 spots. On this world
  (its scene with the hand mass, its official hoop, its ball physics and basket test, the elliptic friction cone; C's
  search re-run on it, 4000 evaluations from C's elites; agent L 2026-10-26): under the ring 0.6 m 0.96, 0.9 m 1.00;
  mid-range 5.33 m 1.00; the arc 6.8 m 0.95; the corners 6.65 m 0.985; the 7.73 m spot fails (0.67); the check-ball
  spots 6.95 and 7.25 m 0.95. With the 2.60 m ring 16 of 16 (the weakest 0.96). On MuJoCo's pyramidal cone (C's
  physics) C's throws give C's rates here exactly (15/16, the weakest passing spot 0.96; 2.60 m: 16/16, 0.95). Release
  speeds needed: 6.8-7.0 m/s under the ring, 9.5 m/s mid-range, 10.5-10.6 m/s from the arc, 11.1 m/s at 7.73 m. B9
  replays the 16 throws through the world's joint interface at the spots' real headings: 16/16 made (also with the
  2.60 m switch). The verdict rests on the grip's 30 N (an estimate, D18: at 20 N the 3.05 m ring fails everywhere)
  and on the open control with capped gains and feed-forward.
* **An isotropic floor** (`world.FRICTION_CONE = "elliptic"`, low-10): MuJoCo's default pyramidal friction cone has
  its edges along the world's x and y, so a foot's friction is mu N along them and mu N / sqrt(2) along the diagonals:
  the same joint commands threw differently when the robot faced 45 degrees (a 0.6 m shot's release velocity 0.3 m/s
  off sideways; identical at 0, 90 and 180 degrees), and the 2.60 m court's B9 lost 3 of 16 spots. With the elliptic
  cone (soccer_hsl, the throwing kit, discus, javelin and table tennis use it) a throw is the same whichever way the
  robot faces; the robot's feet grip as well in every direction, so its throws are a little faster (6.99 against 6.73
  m/s for the same 0.6 m throw). The walker and every rule test pass with it; study C's throws were re-searched on it
  (above).
* **The hand's mass** (D18): each wrist-yaw link carries the Dex3-1's 0.71 kg (`world.DEX3_LINK`, Unitree's
  with-hand URDF scaled to the vendor's mass: +0.54 kg per hand over the library's rubber hand; the robot 34.4 kg), in
  the match and in the toolkit's robot model (toolkit 2.1.0). The robot library has no Dex3-1 option yet: the sport
  sets the inertials itself until the maintainers add one (`world.HAND_MASS = False` restores the rubber hand).
* **Rules from study C**: FIBA's 12 s shot clock (D3 dropped: a clear-and-shoot possession on this floor takes 8.5-10.5 s
  at the G1's 2 m/s); a ball on the floor is live (D22 dropped: a joint-level squat picks it up in about 2.9 s, `tests`
  E28 does it through the joint interface with the world's hand rule, the pelvis at 0.47 m, 2 cm above the fall line);
  after a made basket nobody hands the ball over (FIBA Art. 9.1; a ball nobody takes is a held ball after 10 s, D11:
  `world.TAKE_S = None`, a number restores low-9's hand-over); a ball that rises up through the ring never counts
  (FIBA's interference: a violation, E27); the check ball 6.95-7.25 m from the ring, just behind the arc (D5).

## Formats, termination and the safe action (low-9)

* **Coach formats** (`[formats.match]`, `[formats.duel]`): a coach seat commands its team's three robots; every act
  names its robot (`"entity": "1" | "2" | "3"`, `"robot"` as an alias; the core keeps one act in flight per robot and
  takes batches); its observation holds each robot's own state (`robots`) and its image one head-camera tile per
  robot (`head1`-`head3`, `[observation] columns = 3`). One review per side; the platform side has none. Tests E22.
* **The scripted team** (`coach.py`, private; format `match`, the side `opponent`, team B): each of its robots is
  played by its own player on what a team-format seat of that robot gets and that robot's head camera, through the
  entrant's action layer. It plans off the world thread (`Match.platform_commands`: snapshots handed to its own
  process, `python3 coach.py peer`), every 5 world steps; its commands take effect D + 3 steps after their snapshot
  and are recorded, so a replay applies them without planning (E23). The levels are **placeholders** of 2026-10-22:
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

* **Robot**: `bodies/unitree_g1` (g1-4, 29 DOF, 34.4 kg with the Dex3-1's mass in its hands) mounted by the library
  (`B.mount`), no attachment. Robot k's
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
  for: its mass is in the model (low-10, above), its fingers are not simulated: a massless Dex3-1-sized collision box; a hand is open or closed; a closed hand takes a ball within 0.12 m of its palm
  moving at most 4 m/s relative to the palm (the fingers close in about 0.05 s at 11-23 rad/s and the arm gives; at
  3 m/s no 3 m pass of an upper-bound passer was caught, at 4 m/s all 28 of 2-3 m); a held ball slips out above 30 N
  (an estimate from the finger motors' 1.4-3.1 N m; it now sets the court: the fastest throws hold the ball at
  29.8-30 N); an opening hand lets the ball go 0.05 s after its command (the
  fingers opening, an estimate), in a game with a seeded jitter of 2 ms per opening (each team its own stream, the
  first team's 1 and the other's 2, so the two matches of a pair swap them; none in the skill and B9 tests), with the
  hand's velocity (no aim or speed correction).

## The game (FIBA 3x3 2024 with the deviations of `sport.toml`)

* **After a made basket play goes on** (FIBA Art. 9.1, D5): the net (`court.py` `NET_*`: a ball through the ring is
  slowed in a cone under it; without it a made basket flew on past the baseline at 2.8 m/s) drops the ball under the
  ring; the other team takes it there (from the floor if need be) and must clear it beyond the arc; the scoring team may
  not take it inside the no-charge semicircle; nobody takes it for 10 s: a held ball, the scorers' (D11). The start and
  every dead ball restart with a check ball at the top of the arc (the holder 6.95-7.25 m from the ring), the holder's
  defender 1.1 m in front of it, live 0.5 s after the referee's placement (the defence sets; until then the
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
* **A ball on the floor is live** (low-10; D22, "the G1 cannot take it", dropped): study C found a joint-level squat
  that takes it off the floor and stands up with it (about 2.9 s, the pelvis at 0.47 m); a closed hand within 0.12 m of
  its centre takes it (D18). A ball nobody holds for 10 s is a held ball (D11). A ball that rises up through the ring
  never counts (a violation: FIBA's interference).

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
* **B9** (`tests`, `test_b9_shots_feasible_under_the_real_limits`, low-10): study C's upper-bound whole-body throws for
  the official court's 16 spots (`tests/b9_throws.json`, per ring height), replayed through the world's joint interface
  (29 targets, the gain caps, the legs' gravity support fed forward, the hand's open event) at the spots' real headings:
  at least 15 of 16 made (16 measured, at 3.05 m and at 2.60 m), the robot standing 1 s after the swing. Our reference throw is not one of them: it releases at
  5.3-5.9 m/s with the Dex3-1's mass, too slow for a 3.05 m ring from anywhere (below).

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

* **The reference team and the scripted levels cannot score on the official court** (low-10): their throw (our
  reference skill, an arm-only underhand swing calibrated on the rubber hand) releases at most about 6 m/s (5.3-5.9 m/s
  with the Dex3-1's mass, study C), and the throw contract's requests stop at 7 m/s, while the 3.05 m ring needs 6.7
  m/s from under the ring and 9.6-10.6 m/s from mid-range and the arc: `shot_request` finds no shot, so the holder
  stands until the 12 s shot clock. They pick nothing off the floor (no pick-up skill) and their taker waits where
  low-9's net dropped the ball (it now falls out of the 0.45 m net at about 6 m/s, above the 4 m/s catch limit). Games
  between them end 0:0 (overtime, then the coin toss): the four goldens (reference coach vs L1, reference duel, six
  reference seats, random players) all 0:0 at k 18776-18900 (about 376 s of world time), 31-33 stoppages each, almost
  all 12 s shot-clock violations; the only releases are held balls knocked loose by the pressing defence. A later agent builds the whole-body throw (study C's family U:
  the speeds and release heights in `tests/b9_throws.json`) and the pick-up, and recalibrates L1-L3.
* **The optional throw diagnostic** (`skill_api.py`, `lowlevel/`) is unchanged: its requests (2-7 m/s) and hidden cases
  come from low-9's scaled court, and our implementation's tables were swung with the rubber hand; it is not scored.
* **The head camera** keeps its 0.3 rad tilt (58° vertical field): standing, the ring at 3.05 m is in view only from
  about 8.8 m away (from the arc a robot leans back or relies on its exact pose and the ring's known place); a ball
  closer than about 1.2 m on the floor is out of view.

* **The scripted team's levels are placeholders** (coach.py, 2026-10-22), not calibrated against the entrant's oracle;
  their asymmetries: they decide every 5 world steps from a fresh frame (no camera latency; the entrant's frames are
  delivered 2 steps after they are taken, `[observation] latency_steps`) and act D + 3 steps after it; in real time they do not decide before their process has started. No hidden-seed cells are registered for
  `match` and `duel` yet (the 20 hidden seeds of low-8 are in the cell `team`).
* **The reference's throw on low-9 is less accurate in matches** than on low-8 (reference vs reference, seeds 3-8:
  field goals 57/150 = 38 % against 51/91 = 56 %; undefended check-ball shots 7/12 against 9/12; the throw starts at
  the placement, and the library walker's heading hold is weaker). Not tuned: the court changes in a later revision,
  which rebuilds the throw.
* **Restarted for the release** (2026-10-22): low-8 was frozen on 2026-10-16 (20 hidden seeds in the cell `team`;
  screening report: docs/screening/basketball3x3.md, whose numbers are low-6 / low-7's); low-9 changes the
  interface (open control, the library's walker), low-10 the court and the rules; neither has been screened again.
* **The library's FALCON after a placement** (low-9): the robot library's walker starts from a zero observation
  history at every reset (FALCON's deployment script does); the sport works around it with its warm start (above)
  until the library offers one (the maintainers).
* **The screening's numbers are of the scaled court** (low-6 / low-7, docs/screening/basketball3x3.md): there the
  reference played no team game and the game was mostly check balls (live-ball shots 11 of 2051 in 800 games;
  check-ball shots 57 %; after a made basket the referee's hand-over and D22's dead ball gave the scorers the next check
  ball 96 % of the time: "make it, take it"), and the first team won 446/800 (55.8 %, +5.8 pp; accepted by the owner,
  2026-10-14). Both the hand-over and D22 are gone in low-10, and the court is FIBA's: low-10 must be screened again
  once the reference can score.
* **The Dex3-1's mass is the sport's** (low-10): the library has no Dex3-1 attachment yet, so `world.DEX3_LINK` sets the
  wrist-yaw links' inertials in the match and the toolkit (a proposal for the maintainers: a `hand="dex3"` option).
* **tools/live.py** runs every local seat from one address: `core/http.py` gives them the first seat's 4 request slots
  (six seats share them).
