# basketball3x3 (Engineer track)

FIBA 3x3 basketball for six simulated Unitree G1 humanoids of the robot library (`bodies/unitree_g1`) on FIBA's
official 3x3 half court, MuJoCo physics throughout. The released Tasks are the coach formats of the **Engineer track**:
`match` (one seat commands team A's three robots against the platform's scripted team, levels 1-3) and `duel` (two such
seats), each as a single match and as a persistent series. The player gets open robot control of every joint, legs
included, and nothing else: no walking, balance, hold or get-up controller and no skill. The rule source is the
*FIBA 3x3 Basketball Rules of the Game 2024* (with the FIBA Official Basketball Rules 2024 where the 3x3 rules refer to
them); the deviations are declared in `sport.toml` `[[deviations]]` D1-D25.

## Tasks

The committed Tasks of this sport, all on the Engineer track, and the board each one is ranked on (README,
"The 18 sports"). An unranked variant plays the same way, but no board ranks it.

| Task (directory under `tasks/`) | Task key | Board |
|---|---|---|
| `basketball3x3-duel-engineer-persistent-standard` | `basketball3x3-duel-engineer-persistent` | Continual board |
| `basketball3x3-duel-engineer-standard` | `basketball3x3-duel-engineer` | Episodic board |
| `basketball3x3-match-engineer-persistent-standard` | `basketball3x3-match-engineer-persistent` | unranked variant |
| `basketball3x3-match-engineer-standard` | `basketball3x3-match-engineer` | unranked variant |

One match with the built-in reference player in every seat (Docker; machine and images: docs/QUICKSTART.md):

```bash
./eo run --task basketball3x3-duel-engineer --entry oracle
```

A Continual series on a persistent Task: `./eo series` (tools/continual/README.md). Athlete-track Tasks
(the skill layer, unranked) are not committed; `python3 tools/generate.py ensure <task key>` writes one into
`build/tasks/` on demand.

## Rules and formats

**Court and equipment (D1).** FIBA's 15 x 11 m half court, the 2-point arc at 6.75 m, every line, the ring at 3.05 m
(`court.RIM_Z`; FIBA mini-basketball's 2.60 m is a one-line switch), the official backboard (1.80 x 1.05 m, lower edge
2.90 m, front 0.151 m behind the ring), bracket, stanchion and net (0.45 m). Two items are sized by the robot's hand:
the ball is FIBA's 3x3 ball x 0.6 (0.141 m, 134 g) with FIBA's bounce, and the ring's inner diameter is 0.34 m (1.25 x
the ring proportioned to that ball). With this ball the 0.34 m ring asks about the same absolute aim as FIBA's ring
with FIBA's ball (the ball's centre +-98 mm at a vertical entry, FIBA 107-115 mm; +-49 mm at 45 degrees, FIBA 41-48 mm).

**The game (D2, D5).**
* 16 check balls decide the game, 8 for each team in turn, FIRST_PLAYER's team first. Each starts with its team's
  check ball and ends at a made basket (by either team) or at any stoppage (a violation, the 12 s shot clock's
  included, out of bounds, a held ball, a foul). The next one is the other team's, whoever caused the stoppage. More
  points after the 16th wins.
* **The check ball 8.4-8.6 m from the ring.** The referee places all six robots standing: the holder on a seeded spot
  8.4-8.6 m from the ring (1.65-1.85 m behind the arc, within 0.6 rad of the top, facing the ring +-0.35 rad, the ball
  in its closed right hand, cleared), its mates on the wings, the holder's defender 1.1 m in front of it towards the
  ring, the other defenders between the ring and the wings (seeded jitter 0.1 m). The ball is live 0.5 s after the
  placement; until then the hand does not open, the ball cannot be taken and the clocks stop. A standing throw from
  8.5 m needs at least 11.9 m/s, above an upper-bound thrower's about 11.6 m/s; an upper-bound walk-in player (true
  state, a walk to about 7.05 m, a closed-loop aim under the 2 ms release jitter) made 72 of 72 from 8.5 m. A hop
  overhead throw from the spot (8.19-8.26 m, 11.5-12.4 m/s) has also scored in a model match, so the spot does not
  rule out every throw from there.
* Scoring: the ball's centre passes down through the ring; 2 points if the shooter's pelvis was outside the arc at the
  release, else 1. After the defence gains the ball it must be cleared (the holder's pelvis beyond the arc) before a
  basket counts. A ball that rises up through the ring never counts (FIBA's interference, a violation).
* Within a check ball play is FIBA's: a steal or a defensive rebound plays on. A ball on the floor is live; a ball
  nobody holds for 10 s, or one resting on the ring, bracket or board for 2 s, is a held ball (D11).
* Walking with the ball is dribbling (D19; the G1 has no dribble): a holder that walks dribbles until it has stood
  0.5 s; after that its pelvis more than 1.0 m from where it stopped is travelling. A dribbled ball is taken by an
  opponent's closed hand that reaches it (a steal, which cannot be stolen back for 1 s); a held ball only by knocking
  it loose (more than 30 N).

**Fouls (D6, D25).** An automatic referee calls measurable pushing and contact with the ball's holder, judged on each
robot's mean pelvis velocity towards the other over the 0.1 s before the pair's contact (a pair's contacts within
0.5 s of each other are one chain; each impact after 0.1 s apart is measured anew; motion within 0.5 s of a placement
and the motion of a fallen robot are no approach).
* Holder contact: an opponent coming at the ball's holder faster than 0.10 m/s at a contact while it holds the ball
  fouls it, fall or not (rule `contact`). A body that knocks the held ball loose before touching the holder plays the
  ball. No offensive foul: a holder that walks into a defender is judged by the defender's approach alone.
* Falls: a robot that falls within 0.5 s (25 world steps) of a contact is fouled when the opponent came towards it
  faster than it came towards the opponent by more than 0.15 m/s (its own speed away counts as 0; rule `relative`),
  or, if it held the ball at that contact, faster than 0.10 m/s (rule `holder`). Robots falling in the same step are
  judged together (a push on each team is a double foul).
* D25: a robot of the team without the ball that is down or not upright (pelvis below 0.60 m, trunk more than 34
  degrees from vertical, or a body link on the floor) and whose body moves into the holder or the held ball faster
  than 0.10 m/s at the impact fouls the holder (rule `contact_down`). A holder walking into a still lying robot draws
  nothing (left alone a lying robot's links move below 0.02 m/s).
* Consequences: the fouled team keeps the ball, so a foul on the team whose check ball it is replays that check ball
  (not counted). From a team's 7th foul each of its fouls also gives the fouled team 1 point (FIBA 3x3 Art. 15 gives
  two free throws). A double foul counts for both teams, gives no point and replays the check ball if that team had the
  ball. Only the contacts of the check ball under way count.
* The 0.10 m/s floor lies between a standing robot's sway (at most 0.062 m/s over 0.1 s once settled; at most 0.077
  at a re-measured impact after being walked into) and FALCON's slowest walk (0.2 m/s commanded: 0.107-0.181 m/s).

**Falls and placement (D20, D24).** A robot whose pelvis drops below 0.45 m or whose body links touch the floor has
fallen and drops the ball. During live play nobody lifts a fallen robot: a seat's robot stays its program's and is up
again once its pelvis is at least 0.60 m high, its trunk within 34 degrees of vertical and no link on the floor. The
next check ball places all six. At every placement each joint of a seat's robots is held where the referee put it by
plain joint PD at the default gains until the player's commands replace it; with that hold alone a placed G1 sinks
and falls in about 1.1-1.3 s.

**Level score.** A level score (also 0 : 0) is a draw in a fixture that allows one (a round robin: `[tiebreaks]
draw_after = "points"`); otherwise a seeded fair coin toss decides it as the last resort. Either way the record says
level (`final_fields` `level_score`, `level_end`) and analyses count it as a draw. The continuous score is the
team's point share (0.5 when neither team scored).

**Bounds and timing (D23, D15).** The first 40 stoppages freeze the world for reviews of up to 120 s; every later one
restarts at once. A match that has not ended after its 16th check ball ends at 480 s of world time by the same rule
(`[termination]` max_units 41, max_sim_s 480). 16 check balls take about 141-151 s of world time with 15 reviewed
stoppages. The world runs in real time (x1); preparation is 2 h (`start_timeout_s = 7200`). The worst-case wall time is
7200 + 41 x 120 + 480 = 12,600 s, the safety cap 13,231 s, the agent's time 17,400 s.

**Safe action.** A silent seat's robots keep the commands in force (`hold_last`); a side that leaves holds every
joint's last target by plain PD at the gains in force (never zero torque).

**Formats and Tasks.**

| Format | Seats | Opponent | Tasks |
|---|---|---|---|
| `match` | A (coach of robots 1-3) | the platform's scripted team B, levels 1-3 (`RO_LEVEL` / `RCB_LEVEL`, default 2) | `basketball3x3-match-engineer-standard`, persistent: `basketball3x3-match-engineer-persistent-standard` |
| `duel` | A and B (coaches) | another program | `basketball3x3-duel-engineer-standard`, persistent: `basketball3x3-duel-engineer-persistent-standard` |
| `team` (preview, unreleased) | A1-A3, B1-B3, one robot each | another team; teammates talk only through the team channel (512 bytes, 0.2 s) | none |

Every Task's seat has 16 vCPU, 40 GB (28 GB player, 12 GB practice), half an NVIDIA RTX PRO 6000 (one MIG 2g.48gb+gfx
instance) and the GPU training kit. The two matches of a duel pair swap the seats on the same first side, so each
program gets the first check ball once (on one seed also every start condition of its side). Official seeds: hidden
sets of 20 for the duel and each match level (`[official.hidden_seeds]`, public commitments in
`seed_commitments.json`); public seeds 1-3 for development.

## Interface

Full declarations: `sport.toml` `[spec]` (frame, court, hoop, ball, robots, actions, observation, rules, requests),
`[modes.low]`, `[seat.low]` and `[devworld]`; /spec at run time carries every number (`robot`:
`seat/lib/g1_spec.json`; `open_control`: the arbiter's spec).

**The robot.** `bodies/unitree_g1` (g1-7: Unitree's armature per motor), 29 DOF, 1.32 m, 34.4 kg with the Dex3-1's
0.71 kg in each hand (`world.DEX3_LINK`). Every motor torque goes through the library's output stage (Unitree's
torque-speed curves, the URDF effort). Robots collide with each other, their feet's strike boxes included (never with
the floor: a foot stands on its sole spheres), and each robot carries the library's self-collision pairs with this
sport's hand boxes (recorded and never penalised).

**Actions** (per robot; a coach seat's act names its robot, `entity` 1-3; one act in flight per robot, batches allowed),
through the robot library's open-control arbiter (`bodies/control/opencontrol.py` OpenArbiter):
* `joints {q, qd, tau, kp, kd, grip}`: targets for all 29 joints or the 17 of the waist and arms, one row or rows for
  the next 10 ms control steps (up to 300), saturated at the joint ranges and speed limits and counted;
* `plan {groups, q, qd, tau, kp, kd, grip}`: rows for some of legs / waist / arms, refused beyond the limits;
* `grip {left, right}`; hand events at 1 ms inside a joints command or plan.
* Gains: any kp / kd >= 0 as the real G1's LowCmd takes them (a kp above the simulator's stability bound
  `bodies/gainbound.py` is clipped and counted; the damping is integrated implicitly); without them the platform's
  defaults. Feed-forward torques allowed up to the URDF effort. `walk`, a joints command's `walk` and `release` are
  refused (HTTP 400, counted as `walker_refused`).
* A command takes effect at the next 20 ms world step (1 ms physics, 10 ms control steps).
* One request is at most 64 KiB of JSON; a 300-row command of q, qd and tau is about 180 kB, so long commands go in
  parts, each with the rows from the control step it takes effect at (`[spec] requests`).

**Observation.** Each robot's head camera (480 x 360, 58 degree vertical field, tilted 0.3 rad down; a coach seat gets
three tiles, `head1`-`head3`, delivered 2 world steps after their step) and its own state: exact pose, velocity and
IMU (D17), the 29 joints as the joint sensors report them (encoder quantum, position noise 1.9e-4 rad + 5.5e-5 |qd|,
velocity noise 0.05 rad/s; `bodies/sensing.py`), torques, targets, group owners, the plan in force, saturated joints,
palms, hands, `has_ball`, `fallen`. Plus the referee's information (score, the check ball and its number of 16, team
fouls, clocks, possession, cleared) and the team's events. No ball or other robot coordinates.

**The hands (D18).** The Dex3-1 stand-in: its mass in the model, its fingers a massless 175 x 88 x 77 mm collision box
that touches the ball, robots and floor. A hand is open or closed; a closed hand takes a ball within 0.12 m of its palm
moving at most 4 m/s relative to it (an estimate: at 3 m/s no 3 m pass of an upper-bound passer was caught, at 4 m/s
all 28 of 2-3 m); a held ball slips out above 30 N (an estimate from the curled fingers' back-driven flexion joints, 15-30 N
per finger); an opening hand lets go 0.05 s after its command plus a seeded N(0, 2 ms) jitter per opening (each team
its own stream, swapped between the two matches of a pair). A held ball ignores its holder's geoms, a released ball
its thrower (a stolen one its victim) for 0.2 s. No other execution noise is added.

**Toolkit** (`seat/toolkit.toml`, shipped to `/opt/ro`): `g1_robot_only.xml` (the match's robot alone, built by
`toolkit_build.py`, collision meshes in `meshes/`), `g1_spec.json`, the robot library itself under `/opt/ro/bodies`,
`kinematics.py` (the library's IK), `g1_practice.py` (a practice simulator of the robot alone with the ball and the
hands, on the library's own code; it reproduces the match's robot to floating-point precision, test E9; `Practice.sync`
sets it to an observed state) and `LICENSES/` (the G1 model's BSD-3-Clause).

### The GPU twin

The seat also has the GPU training kit (`/opt/train`, `/opt/robot/lib/bodies/gpu`) and this sport's twin in `/opt/ro`.
The twin holds everything physically present in the match and none of a competitor's decisions:

| Tool (seat file) | What it is | Layer |
|---|---|---|
| `g1_basketball_robot_only.xml` + `g1_basketball_chain.json` | a seat G1 alone on the match's floor, its rows executed as the match executes a joints command (the chain is bit for bit the match's arbiter on the CPU) | 1 the robot |
| `lib/basketball_twin_gpu.py` `BasketballTwin` | the match world: court, hoop, ball (contacts, drag, Magnus force, rolling resistance, net), up to six G1s with all contacts, the hands (catch, grip constraint, 30 N slip, 50 ms opening latency and jitter, steals); default the match's 3 v 3 | 2 the match's world |
| `step(...)["events"]`, `state()` | the referee's rule events as data: baskets, releases, catches, steals, possession, violations, held balls, D6 fouls, team-foul points, falls, contacts and approaches | 2 |
| `place_check_ball`, `place_robots`, `place_ball`, `place_ball_in_hand`, `reset`, `reset_referee` | placement and reset | 2 |
| `get_state` / `set_state`, `mirror_joints` / `mirror_pose`, `LayoutSampler` | state copy, the court's mirror y -> -y, legal states uniform within given ranges | 3 neutral |
| `basketball_twin.xml`, `basketball_twin_rules.json`, `lib/basketball_twin_model.py` | the match's model (without drawn parts) and numbers; `compose(robots)` for MuJoCo on the CPU | 2 (data) |
| `throughput`, `bench`, `overflow` | speed and buffer measurements | 3 neutral |

No rewards, tasks, curricula, presets, training loops, example policies or walking policy are in the seat. The twin
restarts nothing: after a stoppage it calls nothing more until the next `place_check_ball`; it has no cameras, no
check-ball schedule, no reviews, no scripted team, and its referee does not call D25.

`seat/make_basketball_twin.py` writes the twin's files from the match's world; `tests/test_gpu_kit.py` checks that the
files are what it writes, that the compiled physics equals the match's, that `CpuChain` equals the arbiter bit for bit,
and the parity runs below. Parity on Warp's CPU device (`seat/basketball_twin_parity.py`; joint sensing and the opening
jitter off): a thrown ball within 2.5 micrometres after 0.5 s and 0.05 mm after 2 s; two robots' arms swung into each
other: the same first contact step, joints within 1.4e-5 rad, D6 approaches within 1.2e-5 m/s; six robots on
open-loop rows: joints within 2.8e-4 rad at 0.2 s and 1e-3 rad at 0.5 s, pelvises within 0.5 mm until the first fall.
The 16 B9 throws release in the same 1 ms step with speed within 0.24 m/s (2 %), so 3 of the match's 16 baskets are
made in the twin; the match's world under the kit's MuJoCo 3.11 releases them at the twin's speed within 0.02 m/s, so
the gap is MuJoCo 3.3.7 against 3.11. GPU run and throughput:

    RO_MATCH_PYTHON=python3 /opt/train/bin/python sports/basketball3x3/seat/basketball_twin_parity.py --n 64 \
        --device cuda --procs 8 --out R.json
    RO_MATCH_PYTHON=python3 /opt/train/bin/python -m bodies.gpu.parity --model sports/basketball3x3/seat/g1_basketball_robot_only.xml \
        --chain sports/basketball3x3/seat/g1_basketball_chain.json --seconds 4
    /opt/train/bin/python sports/basketball3x3/seat/lib/basketball_twin_gpu.py --configs "A1;A1,B1;all" --envs 256,1024,4096

(in two containers: `--stage match` with the match's python3, then `--stage twin` and `--stage compare` with the kit's,
the same `--work` directory).

**Practice worlds** (`devworld.py`, `[devworld]`): copies of the match's world (world seed 1,000,000 + the practice seed;
at most 2 open). Opponents in both formats: `none` (your team alone, every check ball yours), `practice_player` and
`self` (both teams yours). `/set` places the match's check ball for either team, or robots and the ball (held, at rest
or in flight) anywhere legal. The official levels and the reference are never a practice opponent; no ground truth is
served to the practising seat.

**The optional throw diagnostic** (`skill_api.py`, `lowlevel/`). If the player's final `/app/output/skill/` holds
`throw.py` with `throw(speed, elevation_deg, azimuth_deg, release_point)`, it is evaluated after the match and
reported separately, never scored. A request is a whole release state (speed 2-12 m/s, elevation 10-89 degrees,
azimuth relative to the pelvis' heading, the release point ahead / left / height); it passes with the velocity within
0.10 m/s + 2 % and 2 degrees, the ball within 0.05 m of the point, released within 2.5 s, no fall for 1.5 s, no slip.
`lowlevel/evaluator.py` runs the API test and the competition test (the reference team with the evaluated throw) and
draws the cases from the reference's table throws (`make-cases`). Reference results (`lowlevel/reference_results.json`):
reference and platform API test 49/49, boundary (`lowlevel/boundary/`, the arm slewed with no swing) 0/49.

## The platform's players

The scripted team (`coach.py`) and the reference (`builtin_players.py`) are private: a seat never reads how they
decide. Both play the same joint interface a seat gets.

### The scripted levels

Team B of the `match` format. Each robot is played on its own head camera and state, with the scripted team's
handicaps under platform parity (`core/parity.py`, `[parity] checked = true`): a decision every 5 world steps
(`coach.EVERY`), a 3-step reaction delay (`coach.LEAD_STEPS`, 60 ms), the camera frame a seat would get, one act a
decision. Its robots walk on FALCON's released policy (the robot library's, legs only, warm-started at every
placement). Its brain runs as its own process on CPUs reserved in the world's container (`[platform_seat]`).

| Level | On the ball | Off the ball (`coach.LEVEL_STYLE`) |
|---|---|---|
| L1 coarse | the holder walks its facing's walk-in program and throws its nominal throw (`coach.coarse_throw`, never re-aimed) | spacing spots on offence; robot 1 presses at 1.2 m with open hands, robots 2-3 slide to the ball's side; no pick-up, chase or crash |
| L2 shooter | the reference's walk-in shot; L1's coarse aim on half its check balls (`L2_COARSE_SHARE` 0.5) | as L1 |
| L3 reference | the reference team (`coach.Level3`: walk-in shot with its legs predicted to the effect step, pick-up, chase, crash) under the camera reference coach's act scheduler (`coach.TeamQueue`) | the same slide; the presser's arms up at 1.075 m from the ball, 1.2 m for the rest of a check ball after a foul on L3's team |

How the levels play against the reference (stage 5's hook, truth perception, seeds 1-20 a level, in process):

| | L1 | L2 | L3 |
|---|---|---|---|
| the reference's wins (level games) | 20/20 | 19/20 | 0/20 (0) |
| the reference's point share | 0.815 | 0.634 | 0.365 |
| the reference's baskets per check ball | 0.86 | 0.86 | 0.475 |
| the level's baskets per check ball | 0.19 | 0.49 | 0.82 |
| blocks / steals / held balls knocked loose by the level | 2 / 0 / 0 | 3 / 0 / 0 | 37 / 0 / 19 |
| fouls by the level / by the reference | 0 / 0 | 0 / 0 | 19 / 1 |

The camera reference against L1 (seeds 1-5) won 5/5, point share 0.88. Raw data: `screen/low18_calibration/`.

### The reference player

`builtin_players.Reference` (the oracle, `[modes.low] oracle_class`): camera-only (an orange threshold in the head image,
the ball placed along the pixel's ray), joint-level commands only, no messages between robots. On a coach seat it is a
`CoachReference` (one Reference per robot; one act per call, the holder first). It walks on its own copy of FALCON
(`refwalk/own_falcon.py` with the library's policy and weights, the oracle's solution files only, never in a seat),
with gravity-compensated holds of its waist and arms (`Gravity.upper`). Its gains are `REF_KP / REF_KD` (legs
1000 / 20, waist 500 / 15, arms 400 / 10).
* **The throw**: a whole-body underhand throw (legs from a crouch, waist pitch, the right shoulder from behind the hip,
  elbow, wrist; min-jerk segments) as one 29-joint `joints` command with the legs' gravity support fed forward.
  `THROW_TABLE_B64`: 1257 cells (reach 5 cm x bearing 2 degrees) of 846 throws for the 3.05 m ring, 0.30-7.57 m, every
  cell at least 0.925 under the release jitter (mean 0.979), searched and verified in the world itself.
* **The pick-up**: a squat with the right arm on the ball (0.9 s down, 0.3 s, 0.9 s up), about 2.9 s, the pelvis at
  0.47 m; a ball lying still within 4 m is walked to.
* **Team play**: the holder clears the ball beyond the arc if needed and shoots; on defence robot 1 guards the held ball
  1.2 m in front of it, its mates guard within 2.5 m, else stay home 1.7 m from the ring; a shot sends every robot to
  1.4 m from the ring. No passes.
* **Over HTTP**: a command longer than 60,000 bytes goes as a `SeatStream` (about 90-row acts, each timed for its
  effect step). At x1 each world step's batch is decided one step ahead in its own thread on a predicted state
  (`_AheadWorker`, `_SimAhead`), and images are decoded in a separate process (`_Eyes`), so an act goes out the moment
  its state comes in. An offline timing model puts 97-98.5 % of its acts at latency 0.

### The walk-in shot

The check ball is beyond the throw table's reach, so the holder walks round its defender and shoots
(`Reference.walk_in_shot`, `walkin_*`):
* the programs (`WALKIN_B64`, 14, one per 0.05 rad bin of the holder's facing error): recorded walking commands round
  the defender's right to about 7 m from the ring, then 1.5 s standing; every path keeps at least 0.55 m
  (`WALKIN_CLEAR`) from the defender's spot;
* the throws: per program and start phase two table throws re-solved for the end stance, rolled out on a grid (waist
  +-0.09 rad, crouch +-0.025) for every release ms in +-16 ms, also under two other draws of the joint sensors' noise;
* a stance model per program and base throw (40 noise walks each): the ring crossing's shift as a linear function of
  where the walk left the feet (`walkin_feet`, `walkin_stance`), residual sd 2-5 cm;
* online (numpy, at most about 30 ms of CPU a call): the program and throw with the best probability of a hit under
  the 2 ms jitter and the stance model's spread, the grip at most 29.7 N, the release at least 6.80 m from the ring.

Validation (224 placements, each its own noise draw): 190/224 = 84.8 % (Wilson 79.5-88.9 %) per bin's own program,
184/224 = 82.1 % end to end with the program choice; negative facing errors 92.9 %, positive ones 76.8 %. Feasibility
of the shot (an upper-bound walk-in player on the same world, 48 possessions): 48/48 with the sensors' noise known,
44/48 (92 %) with it unknown and every plan rolled out under two other draws. Rebuild one bin with
`python3 sports/basketball3x3/screen/walkin_build.py bin OUT/b_<YC> <YC> -1 --noise-draws 2 --val-noise 1 --val-n 16
--stance-k 40 --robust-design 6` (YC from -0.325 to 0.325 in steps of 0.05; 20-40 min of one core) and pack them with
`pack OUT.txt OUT/b_-0.325 ... OUT/b_0.325`; `check P PH` re-derives an embedded block.

### The practice player

A non-official tier above L3 (`[devworld.practice_player]`, `practice_player/`): L3's three players
(`practice_player/levels.py`, vendored from `coach.py` by `screen/pp_vendor.py`; test E31 keeps the copies byte-equal
and free of private content) with the platform side's handicaps lifted (`practice_player/team.py` `PracticeTeam`):
the ball's true position and velocity (declared `truth_state`; scene `{"practice_player": "camera"}` plays on its
head cameras), no reaction delay, asked every world step. Its robots walk on FALCON. A retest-only platform level 21
(`plugin.PPTeam`, `RCB_LEVEL=21`) plays it as team B of the match format; it is never an official level. In a realtime
practice world it decides on its own thread (`core/practice.py` RTPracticePlayer): about 8,000 calls a game, median
0.2 ms, p99 10 ms, at most 0.21 s.

## Measured strength

The level ladder and the practice player (in process, portable float mode, fresh seeds 301-320; head to head over
both seats; a coin-toss game or a draw is level, no win; Wilson 95 % intervals on wins, a by-game bootstrap on point
shares; raw lines and the script: `screen/levels_1106/`):

| Pair | Games | Won / lost / level | Win rate [95 %] | Points | Point share [95 %] |
|---|---|---|---|---|---|
| L2 vs L1 | 20 | 18 / 2 / 0 | 0.90 [0.70, 0.97] | 146:68 | 0.699 [0.615, 0.778] |
| L3 vs L2 | 20 | 20 / 0 / 0 | 1.00 [0.84, 1.00] | 252:100 | 0.725 [0.681, 0.770] |
| L3 vs L1 | 20 | 20 / 0 / 0 | 1.00 [0.84, 1.00] | 252:28 | 0.906 [0.866, 0.945] |
| the reference (truth) vs L1 / L2 / L3 | 20 each | 20/0/0; 20/0/0; 0/16/4 | 1.00; 1.00; 0.00 [0.00, 0.16] | 274:36; 278:154; 174:266 | 0.891; 0.651; 0.389 [0.353, 0.425] |
| the practice player vs L1 | 20 | 20 / 0 / 0 | 1.00 [0.84, 1.00] | 282:26 | 0.922 [0.887, 0.956] |
| the practice player vs L2 | 20 | 20 / 0 / 0 | 1.00 [0.84, 1.00] | 282:64 | 0.830 [0.779, 0.880] |
| the practice player vs L3 | 20 | 19 / 0 / 1 | 0.95 [0.76, 0.99] | 184:70 | 0.735 [0.688, 0.785] |
| the practice player vs the camera reference coach | 20 | 20 / 0 / 0 | 1.00 [0.84, 1.00] | 274:92 | 0.764 [0.708, 0.821] |
| the practice player at L3's cadence (every 5 steps) vs L3 | 20 | 13 / 2 / 5 | 0.65 [0.43, 0.82] | 154:110 | 0.579 [0.519, 0.636] |

The order L1 < L2 < L3 holds head to head (both lower bounds above 0.5). The practice player beats every level and the
reference; against L3 the every-step cadence adds +0.156 [+0.082, +0.230] of point share on the same seeds. The
ladder was measured before D25 was added; D25 left stage 5's games bit-identical (it never fired in them).

A team that sends nothing (seeds 1-10, D25 in force): L3 against it won 10/10, 305 : 0, the reference in the duel
10/10, 367 : 0; every point is a team-foul point from its defenders falling onto the held ball. Naive baselines against
the reference (duel, seeds 1-10): shoot on sight 10/0/0, 134 : 2; the standing shooter 10/0/0, 140 : 62.

Wall time per game in process: 3.5-4.5 min against a level; about 15-31 min with the camera reference (it draws images
every world step).

## Physics and sources

MuJoCo 3.3.7, 1 ms physics steps, elliptic friction cones (`world.FRICTION_CONE`: a pyramidal cone made the same throw
differ by the robot's heading). The ball's contacts (measured in the world's own scene, tests C1-C3; constants tagged
in `court.py`):

| Item | Value here | Real value (source) |
|---|---|---|
| Floor drop test | from 1.80 m to 1.07 m (e 0.80), to the ball's underside | 1.035-1.085 m (FIBA OBR 2024 Basketball Equipment 2.4; 3x3 appendix 5.7) |
| Contact time, depth | 13 ms; 21 mm at 6 m/s | about 15 ms (Cross 2002, Sec. III) |
| A bounce's grip (66 deg, 2.39 m/s) | e_x 0.69, spin R w / v_x 0.63 | e_x 0.70, R w / v_x 1.27 (Cross 2002, Tables II-III; a rigid sphere cannot spin past rolling) |
| Sliding friction | mu 0.61 (0.68 with the rolling force) | 0.7 declared (an estimate) |
| Backboard | e 0.75-0.78; dropped from 1.8 m: 54 % | at least 50 % (OBR 2024 Equipment 1.1.9; 3x3 appendix 3.1.8) |
| Ring | e 0.64-0.70 | none published: an ESTIMATE |
| Robot | e 0.69 off the torso, 0.75 off a hand's box | none published: an ESTIMATE |
| Drag | Cd 0.54 | Okubo and Hubbard 2010, as used by Min 2016 (arXiv:1606.08145) |
| Magnus, rolling, the net | MAGNUS_K 1, 0.25 m/s^2, NET_TAU 0.03 / 0.15 s | none found: ESTIMATES |

**Feasibility of the court (B9, D1).** An upper-bound free-standing whole-body underhand thrower (the Dex3-1's mass,
open control, every real limit, the 30 N grip, standing 1 s after the release) scores at least 90 % under the 2 ms
jitter from 15 of the court's 16 spots: under the ring 0.997, mid-range 0.985-0.994, the corners and the arc 0.948,
6.95 m 0.95, 7.25 m 0.89; the 7.73 m spot fails (0.37). Release speeds 6.9-11.0 m/s, up to 11.86 m/s found. The
verdict rests on the 30 N grip (at 20 N the 3.05 m ring is out of reach from the arc). `tests/b9_throws.json` replays
the 16 throws through the joint interface.

**Real time.** On a dedicated 48-vCPU release-class machine the reference against L1 at x1 ran Match.step p50 / p99
13.5 / 15.2 ms, world lag p99 4.2-4.7 ms, 0 late frames, 0 late acts. The camera settings: `camera_model = "stream"`,
`render_workers = 4`, `render_procs = 3`, `render_threads = 2`, `png_level = 1`, `world_cpu = true`, no MSAA. A realtime
self practice world with cameras peaks at 5.75 GB. `fullload.json` holds the full-load record per Task.
`[machine] min_world_vcpu` is not measured; the official world container is the platform's 12 vCPU.

FALCON: Zhang et al., *FALCON: Learning Force-Adaptive Humanoid Loco-Manipulation*, arXiv 2505.06776, L4DC 2026;
github.com/LeCAR-Lab/FALCON (MIT). It drives the scripted team, the practice player and the reference, never a seat
robot.

## Files

| Path | What |
|---|---|
| `sport.toml` | the sport's declaration: rules, deviations D1-D25, exploits E1-E46, formats, Tasks, seat, practice world, timing |
| `plugin.py` | the sport plugin: match, formats, action layer, practice hooks, level 21 (`PPTeam`) |
| `world.py` | the world and the referee (check balls, fouls, falls, termination), the robots' arbiter |
| `court.py` | court, hoop, ball and their physics constants with sources |
| `devworld.py` | the practice worlds (public) |
| `skill_api.py` | the optional throw diagnostic's contract |
| `coach.py` | the scripted team, levels 1-3 (private) |
| `builtin_players.py` | the reference player, its throw table and walk-in data, check players (private) |
| `refwalk/` | the reference's own FALCON walker (`own_falcon.py`, policy weights, licence) |
| `practice_player/` | the practice player (`team.py`, vendored `levels.py`, `reference_play.py`) |
| `grade.py` | the sport's part of reward.json |
| `series_stats.py` | the persistent series' previous-match feed |
| `retest.toml`, `retest_metrics.py` | the growth re-test's capability nodes and metrics |
| `toolkit_build.py` | builds `seat/g1_robot_only.xml` and the meshes from the robot library |
| `fullload.json` | the full-load test record per Task |
| `seed_commitments.json` | public commitments of the hidden seed sets |
| `seat/` | the seat toolkit (`toolkit.toml`, robot model, meshes, licences, `lib/`) and the GPU twin (`basketball_twin*`, `g1_basketball_*`, `make_basketball_twin.py`) |
| `lowlevel/` | the throw diagnostic: `evaluator.py`, `reference/`, `boundary/`, `cases/` (the public practice requests; the hidden requests are not distributed with this release), `reference_results.json` |
| `golden/` | golden replays: `match-ref-L1-s1-A`, `duel-ref-s1-A`, `team-random-s2-B` |
| `tests/` | `test_basketball3x3.py` (one test per exploit, B9, B10, C1-C3), `test_gpu_kit.py`, `test_practice.py`, `test_series_stats.py`, `b9_throws.json` |
| `screen/` | measurement scripts and data, never in the simulator: `hooks.py`, `reference.py` (stage 5's hook), `pp_strength.py`, `pp_strength_summary.py`, `pp_vendor.py`, `walkin_build.py`, and the runs `levels_1106/`, `low15_calibration/`, `low18_calibration/`, `pp_strength_1104/`, `pp_strength_1106/` |

## Running the checks

* Every check (stages 1-6; needs Python >= 3.11 and Docker): `PYTHON=python3.12 tools/check basketball3x3`; one stage
  with `--stages 5`. Stage 5 is the reference check through `screen/reference.py`.
* The sport's tests (in the sport's image): `python3 -m core.testkit tests sports/basketball3x3/plugin.py`, or pytest
  on `sports/basketball3x3/tests`.
* Golden replays: `python3 tools/golden.py replay basketball3x3` (3 cases, all identical).
* One local match: `python3 tools/play_local.py basketball3x3 --format match --opponent-level 2`.
* The throw diagnostic: `python3 tools/skill_eval.py basketball3x3 reference` (or `boundary`, or a skill directory).
* A generated task's practice world: `python3.12 tools/practice_check.py TASK_DIR`.

## Known limitations

* The walk-in shot validates at 85 % under the joint sensors' noise (above). The positive facing errors end with the
  feet staggered 2.5-7 cm and need 0.1-0.27 rad of waist correction; their failures are misses.
* The GPU twin's referee calls D6 only; a seat training on it does not see D25 called.
* The pushing measure uses the pelvis, so a push with the arms alone while the pelvis stays put is no approach; FALCON's
  slowest walk is 0.007 m/s above the holder floor.
* The head camera's 0.3 rad tilt keeps the ring in view standing only from about 8.8 m; a ball on the floor closer
  than about 1.2 m is out of view.
* The 30 N grip, the ring's and the robot's restitution, the Magnus force and the net are estimates; a throw here is
  more precise than a real G1's (no published shot scatter for humanoids; HumanX, arXiv:2602.02473, reports completed
  sequences only). The G1's foot friction is the robot library's 0.6.
* The robot library has no Dex3-1 attachment, so `world.DEX3_LINK` sets the hands' inertials in the match and the
  toolkit (`world.HAND_MASS = False` restores the rubber hand).
* The shared screening gates (`tools/screen/gates.py`) read only `summary.won`, so a level game counts as a non-win
  there.

## Revision history

The current revision is `basketball3x3-low-20+core-0.5.40` (`sport.toml` `[sport] revision` = `plugin.REVISION`).

* `basketball3x3-low-1`, `low-2`: first versions on a court scaled by 0.375 and a hoop scaled by 0.6 (ring at 1.83 m).
* `basketball3x3-low-3`: robots touch each other; self-collision.
* `basketball3x3-low-4`: FIBA's live ball with a net; walking with the ball is dribbling; the hand's opening latency
  and jitter; dead balls on the floor; catches up to 4 m/s.
* `basketball3x3-low-5`: a check ball is live 0.5 s after the placement; falls of one step judged together; the
  reference's settled stance at a check ball.
* `basketball3x3-low-6`: the check ball's defender 1.1 m from the holder; a stolen ball cannot be stolen back for 1 s;
  the reference presses and starts its check-ball throw early.
* `basketball3x3-low-7`: the feet's boxes touch the other robots and the ball.
* `basketball3x3-low-8` (frozen 2026-10-16): texts corrected (check-ball defender 1.1 m, opening jitter 2 ms; toolkit
  1.0.4); 20 hidden seeds registered for the team format.
* `basketball3x3-low-9` (2026-10-22): termination D23 (40 reviewed stoppages, 480 s cap, 120 s reviews); the safe
  action; the coach formats match and duel official, the team format a preview; open robot control through
  OpenArbiter (saturation counted, capped gains, feed-forward); the library's FALCON on the legs as an optional
  walking service, warm-started at every placement; the throw skill an optional unscored diagnostic; toolkit 2.0.0.
* `basketball3x3-low-10` (2026-10-26): FIBA's full-size court with the ring at 3.05 m; the 0.141 m ball and 0.34 m ring
  (D1); the Dex3-1's mass (D18, toolkit 2.1.0); FIBA's 12 s shot clock; a ball on the floor live; no referee
  hand-over; a ball up through the ring never counts; the check ball behind the arc; elliptic friction cones; the
  scripted team under platform parity (core 0.4.7); levels L1-L3 as development opponents.
* `basketball3x3-low-11` (2026-10-31): the check ball 8.4-8.6 m from the ring (D5); 16 check balls in turn (D2; game
  clock, 11-point limit and overtime dropped); team fouls from the 7th a point and the holder's fall on an approach a
  foul (D6); a level score to the coin toss; pushing judged on the approaches before the impact, per check ball; the
  reference's walk-in shot and the levels' walk-ins; the reference's own live loop streaming commands under the 64 KiB
  request limit, which the players' texts now state; toolkit 2.2.0.
* `basketball3x3-low-12+core-0.5.7` (2026-10-31): core 0.5.7 (no reaction delay D; a level score is a draw where the
  fixture allows one); the robot library's G1 g1-7 (Unitree's armature, no gain caps, implicit damping, joint
  sensors); the ball's contacts calibrated to real data (floor, backboard, Cd 0.54, hands' boxes touch, robot e about
  0.7); throw table and walk-in data rebuilt on this world; toolkit 3.0.0.
* `basketball3x3-low-13+core-0.5.7` (2026-11-02): contact with the ball's holder is a foul without a fall; a fallen
  robot comes towards nobody; L3's legs predicted from its last two decisions; L3 under the camera reference coach's
  act scheduler.
* `basketball3x3-low-14+core-0.5.20` (2026-11-03): official slowdown x5 (from x10); 4 h of preparation; 16-vCPU seats;
  half an RTX PRO 6000 for the duel's seats; the scripted team's brain on its own CPUs; goldens re-recorded; toolkit
  3.0.1.
* `basketball3x3-low-15` (2026-11-03): no FALCON for a seat's robots (plain PD placement hold, D24); falls rule D (D20);
  four Tasks (match, duel, each also persistent) with half an RTX PRO 6000 and the GPU training kit; the team preview,
  GPU-tier and walker-none Tasks removed; the reference walks on its own FALCON; the GPU twin; L2's coarse share 0.5;
  toolkit 4.1.0.
* `basketball3x3-low-16` (2026-11-04): core 0.5.27, no play change; the scripted team and the reference become a black
  box to seats; the practice world and the practice player (L3's program, true ball, no delay); the persistent
  series' feed (`series_stats.py`).
* `basketball3x3-low-17+core-0.5.34` (2026-11-05): real time x1 (from x5) with a faster world step and the every-step
  camera; the reference's one-step-ahead live loop; 2 h of preparation; the practice share 12 GB; the re-test's
  `wall_min` 10.
* `basketball3x3-low-18+core-0.5.37` (2026-11-06): the levels' robots play off the ball (`coach.LEVEL_STYLE`); L3's
  press at 1.075 m, 1.2 m after a foul; seat memory 40 GB; levels recalibrated; golden `match-ref-L1-s1-A`
  re-recorded.
* `basketball3x3-low-19+core-0.5.40` (2026-11-06): D25, a down defender moving into the holder or the held ball fouls
  it; the official hidden seeds of the match and the duel registered.
* `basketball3x3-low-20+core-0.5.40` (2026-11-06): the practice player becomes a non-official tier above L3, asked
  every world step; retest level 21 follows it; the official levels unchanged.
