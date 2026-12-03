# sports/tennis_g1: tennis on the Unitree G1 (Engineer track)

Robot tennis between two Unitree G1 humanoids, each holding a racket on a rigid wrist connector, on an 11.0 x 5.5 m
court inside the size range of the ITF red court (net 0.80 m, flat; the yellow ITF ball). The world runs in real time
(x1). Engineer track only: the program drives every joint of its G1 at 100 Hz, nothing is given (no walker, stand or
balance service), and it sees the ball only through two cameras. One tie-break game to 7 points; every serve is the
drop serve of the ITF wheelchair rules. Released Tasks: `tennis_g1-match-engineer-standard` (against the platform's
G1, levels 1-3), `tennis_g1-duel-engineer-standard` and `tennis_g1-duel-engineer-persistent-standard` (a series of
duels, each seat carrying its program, its notes and the previous matches' feed: `series_stats.py`). The rules are
the ITF Rules of Tennis 2026 with the deviations G0-G3, D1-D3, D5 and D7-D13 of `sport.toml` `[[deviations]]`.
Revision `tennis_g1-11`.

**Licence.** `trained/` holds trained G1 controllers, RL fine-tunes of ATHLETE's released m14_11 policy
(arXiv 2610.13572). ATHLETE's authors gave written permission to redistribute them with this benchmark, with no
further conditions; please cite ATHLETE (`trained/LICENSE.athlete`). The practice player's network file
(`practice_player/strong_nets.npz`) is under the same licence.

## Tasks

The committed Tasks of this sport, all on the Engineer track, and the board each one is ranked on (README,
"The 18 sports"). An unranked variant plays the same way, but no board ranks it.

| Task (directory under `tasks/`) | Task key | Board |
|---|---|---|
| `tennis_g1-duel-engineer-persistent-standard` | `tennis-g1-duel-engineer-persistent` | Continual board |
| `tennis_g1-duel-engineer-standard` | `tennis-g1-duel-engineer` | Episodic board |
| `tennis_g1-match-engineer-standard` | `tennis-g1-match-engineer` | unranked variant |

One match with the built-in reference player in every seat (Docker; machine and images: docs/QUICKSTART.md):

```bash
./eo run --task tennis-g1-duel-engineer --entry oracle
```

A Continual series on a persistent Task: `./eo series` (tools/continual/README.md). Athlete-track Tasks
(the skill layer, unranked) are not committed; `python3 tools/generate.py ensure <task key>` writes one into
`build/tasks/` on demand.

## Rules and formats

| | |
|---|---|
| Court (G0) | `sim/court.py` `VENUE_ID = "red_g1"`: 11.0 x 5.5 m singles lines (Appendix VIII's red range 10.97-12.80 x 4.27-6.10 m), the net 0.800 m everywhere (no rise at the posts), service lines 2.962 m from the net (an estimate: the full court's ratio). The yellow ball (Appendix I type 2: 57.7 g, 6.7 cm; restitution 0.76, 1.354 m rebound from 2.54 m). Why this size: the G1 is 1.32 m tall, the size of the players the red court is for; a G1 controller passes 11.0 x 5.5 m in rallies, serves and refereed games (B9 below) and fails the red court's largest (12.8 x 6.1 m, net 0.838 m) only in the game (returns 10/20, 6 falls). The red court with the red ball, the orange court, the full court and the `athlete` venue (ATHLETE's 10 x 5.5 m training court) are switches |
| Racket (G1) | the ATHLETE G1 tennis robot's racket (`seat/lib/rackets/tennis_racket_athlete.xml`: 0.30 kg at the head centre, 0.40 m from the wrist mount, a 0.24 x 0.34 m string ellipse), mounted by `seat/lib/g1_racket.py`; the ITF junior 23 in racket and an adult racket are switches (`sim/court.py` `HAND`; the wrist motors cannot track a fast swing of the adult racket) |
| Scoring (D1, D8) | one standard tie-break game: first to 7 with a lead of 2; the first server serves point 1, then each player serves two points from alternate halves. At 10:10 the game ends level: in format match the platform's level wins it (`referee.Game(level_to="B")`, so a seat must win at least one point on the level's serve); in format duel it is a draw where the fixture allows one (`[tiebreaks] draw_after = "game"`), else a fair coin drawn from the match seed (`referee.coin_toss`). The game also ends at 60 points (replays included) or 1500 s of game time: the player ahead wins, a level score is treated as at 10:10. final.json `level_end` records a level ending |
| Serve (D2, D10, D13) | the drop serve (`referee.DROP_SERVE`): the server sends `toss {pos, height}` with height 0, standing at rest with both feet behind the baseline; a toss device releases the ball from rest (0.3-1.9 m above the court, within 0.9 m of the pelvis), it bounces once behind the baseline, then it is struck. Each toss within 8 s of its window (1.0 s after the placement, 0.5 s after a fault or let), else a fault; a player's third undue-delay fault loses the match; the server's third service let in a point is a fault |
| Play (D3, D5, D7, D9, D12) | only the strings play the ball (frame, throat or handle loses the point); any second string touch before the opponent's loses the point; touching the net, a post or the cord while the ball is in play loses the point (both at once: a let); a point lasting 88 s of game time is a let; the ball meets the net and cord but not the posts or anything beyond the court |
| Placement (G3) | every point starts with both robots standing still in the ready pose: the server's pelvis 0.40 m behind its baseline and 0.45 m from the centre mark; the receiver 3.5 m from the net (2.0 m inside its baseline) at the centre of the service court the serve must land in, 1.375 m from the centre line (from the centre line 37 % of the uniform legal serves on this court are out of any G1's reach, from the box centre none). The seat's joints are held in the ready pose by plain joint PD at the default gains, under which the robot falls within about 1.2 s: the program must hold it up from the placement on |
| Real limits (G2) | a joint faster than 1.05 x its URDF speed, or the robot pressing on the net or a post with more than 20 N, stops the robot (its pose held for 1 s, commands refused); a fall (pelvis below 0.45 m or tilted more than 60 degrees) leaves it lying until the point ends |
| Formats (D11) | `match`: seat A against the platform's G1 (levels 1-3), the seat serves first; `duel`: two seats, the runner plays both orders |
| Timing | x1: 10 ms control steps, 1 ms physics; at most 135 requests a second per seat (`live_note`); preparation 2 h (`prepare_timeout_s = 7200`), a review window of 180 s after each point (`ready_timeout_s`), the agent limit 22 500 s per task (an idle seat's worst case 19 500.2 s, `tools/wallcap.py`) |

## Interface

- **Actions** (`bodies/control/opencontrol.py`, gains `capped`): joint position targets for the 29 joints as rows of
  10 ms with the player's own kp / kd (any non-negative values; a kp above the simulator's stability bound
  4 I / h^2, 15 760-238 000 by joint, is clipped and reported in final.json `gain_clipping`; the damping is
  integrated implicitly), saturated at the joint ranges and speed limits, through the motors' torque-speed curves;
  and the toss. An act takes effect at the first control step after it arrives (`[timing] layer_delay_steps`
  joint = 0); if the program stops sending, the robot keeps its last targets.
- **Observations**: the robot's state with its joints read through the sensor model of `bodies/sensing.py` (the
  encoder quantum, position noise 1.89e-4 rad + 5.47e-5 s x |qd|, velocity noise 0.05 rad/s, seeded by the match)
  and two cameras of four frames each, the newest taken 6 control steps before.
- **Toolkit** (`seat/toolkit_nothing.toml`, the release seat; one GPU per seat): the joint interface, the match's
  robot model and execution chain, the GPU twin of the robot with the match's ball, net and rules (below) and the
  general training libraries. The full declaration: `sport.toml` `[modes.low]`, `[seat.low]`, `[spec]`.

## The platform's players (not given to seats)

The opponent's levels, the reference program and the practice player are described to seats only by what they see,
how they act and which level they are. This section is what they are.

| Player | Program | What it reads |
|---|---|---|
| Level 1 | rally network F1 + drop serve S1C2 | its robot's state and its two cameras' frames as a seat's observe delivers them |
| Level 2 | F2b + S1C2; each incoming ball's estimate off by a bias drawn once per ball (`ball_noise_m` 0.02) | as level 1 |
| Level 3 | C8 + S1C2; one rally shot in ten aimed at a deep corner (`aim_corner_p` 0.1) | the ball's true position and velocity (asymmetry TG1L3; `LEVELS[3]` keeps `seed_level` 4) |
| Reference program (oracle) | `builtin_players.TrainedReference`: F3 + S1C2 | the seat's camera images, through a seat's interface |
| Practice player | `practice_player/strong.py` `StrongPartner`: level 3's networks and timing with corner aim 1.0 | its robot's state and the ball's true state (`state.robot.practice_truth`, its own seat only) |

- **How the levels play.** `sim/platform_side.py` drives robot B through the same joint interface with
  `trained/g1player.py`, in a process of its own. Each level decides every 2 control steps and hands its command over
  2 control steps after its decision (`LEVELS` `delay_steps` = 2: the timing the networks were fine-tuned for), so it
  takes effect at decision + 2, a handicap against the seat; the ball it plays is flown on to that step
  (`ball_lead_steps` = 2). The trained players send their own gains (ATHLETE's m14_11: kp 14-99 N m/rad, kd 0.9-6.3
  N m s/rad). Home rule (`g1player._recentre`): the receiver's policy home stays at its placement until its return is
  struck, then moves to the ready spot on the centre line 3.5 m from the net.
- **The reference program** schedules each command 2 control steps after the state it decided on (`DELAY_STEPS`) and
  flies its ball on to that step (`BALL_LEAD_STEPS`); it decides every 2 control steps with 2 requests (a `wait`, then
  its command with wait=True) and decodes the camera images in a separate process. The scripted baseline is the
  built-in `baseline` (`lowlevel/baseline`).
- **The practice player** is its own implementation of the ATHLETE actor and the trained player's logic; it imports no
  official module. Its networks (`strong_nets.npz`, packed by `screen/pp_pack.py` from `trained/`, weights.toml's
  sha256 checked) are value for value level 3's. `tests/test_npc.py` `test_strong_is_level3s_program` checks that,
  given its seat's view, it returns `trained/g1player.Player`'s commands bit for bit at its own aim over 1200 control
  steps (and on the receive). Variants: `corners` (aim 0.2) and `scripted` (`partner.py`: a weak camera player
  serving flat, about 9 m/s at 32 degrees, or a high lob, 9.4-10.1 m/s at 57-61 degrees, drawn per serve). Retest-only
  level 21 (`[devworld.practice_player] platform_levels`) puts the practice player on robot B for the growth re-test;
  it is never offered to a seat.
- **The networks** (`trained/`, loaded only through `trained/g1policy.py` from `weights.toml`): F1, F2b, F3 (rally
  fine-tunes for a random command delay of 0-3 extra rows and Unitree's armature), C8 (`rally_c8`, sha256
  4e16590a...8266: F3 fine-tuned on the receive at the box-centre placement with PPO in a MuJoCo Warp environment,
  the MLP head trained, the encoder frozen), C1-C3 (training stages 1-3) and S1C2 (the drop serve: released 1.3 m
  high, 0.30 m ahead and 0.50 m right of the pelvis).

## Measured strength

Head to head (`screen/levels_record.json` `ladder_1106`, `screen/pp_record.json`; fresh seeds, 12 points a game, the
sides swapped every other game; Wilson 95 % on points, by-game bootstrap 95 % in braces):

| Pair / player | Games | Result | Point share (first named) |
|---|---|---|---|
| L1 vs L2 (seeds 601-624) | 24 | L2 23, L1 0, 1 split | L1 0.212 [0.169, 0.263] {0.170, 0.257} |
| L2 vs L3 (seeds 631-654) | 24 | L3 21, L2 1, 2 split | L2 0.312 [0.261, 0.368] {0.270, 0.358} |
| reference vs L1 / L2 / L3 (stage 5, 20 seeds each) | 20 each | won 20 / 6 / 0 | 0.66 / 0.45 / 0.19 |
| practice player (aim 1.0) vs L1 | 24 | won 24 | 0.800 [0.741, 0.848] {0.764, 0.840} |
| practice player (aim 1.0) vs L2 | 24 | won 24 | 0.698 [0.638, 0.751] {0.655, 0.747} |
| practice player (aim 1.0) vs L3 | 40 | won 40 | 0.772 [0.726, 0.812] {0.734, 0.814} |
| corners (aim 0.2) vs L1 / L2 / L3 | 24 / 24 / 40 | won 24 / 24 / 24 (L3: 13 lost, 3 level) | 0.716 / 0.716 / 0.551 [0.506, 0.595] |

L1 returns almost no serve (9 of 214 in these games). The practice player's corner aim screened against L3 on seeds
701-740 (points won): 0.2: 0.551, 0.3: 0.615, 0.4: 0.644, 0.5: 0.675, 0.6: 0.719, 0.7: 0.737, 0.85: 0.751, 1.0:
0.772 [0.726, 0.812]; the default aims 1.0. Stage 5 (the reference program against each level) ran on a 48-vCPU CPU
machine; tools/check's calibration verdict: ok.

**B9** (`tests/b9_record.json`, built by `tests/b9.py` from `tests/b9/`): four 20-point games of the trained players on
the true ball, every command 2 steps after its state. Gate set `release_games_p2_c8_p05` (C8 + S1C2 at the box-centre
placement with the home rule): serves 80 / 80, returns of serve 80 / 80 (1.00, Wilson 95 % 0.954-1.00; the gate is
0.90), rally shots from the third hit 2435 / 2470 (0.986), 0 points with a fall, 32.9 hits a point, 25 lets at the
88 s cap. F3 at the same placement: 76 / 80 (0.95, 0.878-0.98). F3 at D = 0 (no player delay) fails: 65 / 80 (0.81,
0.71-0.88), every miss a serve from the left half.

## The GPU twin and its layers

`seat/ball_gpu.py` (`BallTwin`, in the seat as `/opt/robot/lib/ball_gpu.py`) adds to the official twin of the robot
the ball, the net, the court, the racket impact, the touches, the toss device and the referee's rules on the ball,
each read from the simulator's own files (`sim/ball.py`, `sim/court.py`, shipped beside it); one robot per world, with
a cross-world state transfer. Parity with the match's code: `seat/ball_parity.py` (against `sim/g1world.py`,
`sim/ball.py`, `sim/referee.py` on MuJoCo 3.3.7; `--device cuda`) and `tests/test_gpu_kit.py`. Measured on the task's
GPU (a MIG 2g.48gb slice of an RTX PRO 6000 Blackwell, joint sensors off): every flight event in the same 1 ms step
(1024 balls, 8062 events, 1e-12 m); the first event of 512 aimed swings the same in all 512; the outgoing ball within
0.04 mm/s at the median and 3.4 mm/s at the 95th percentile; touches and the referee's first decision on 8000 random
event sequences all the same; with the sensors on 255 / 256 and 10 / 54 mm/s. Speed: about 23 800 robot control
steps a second at 1024 worlds and 58 500 at 4096 (the plain twin 66 800 and 122 600). The remaining differences are
MuJoCo Warp 3.11 in float32 against MuJoCo C 3.3.7 in float64.

| Tool (seat file) | What it is | Layer |
|---|---|---|
| `twin_model`, `execution_chain` (`/opt/robot/g1_tennis_robot_only.xml`, `g1_tennis_chain.json`) | the match's robot model and execution chain | 1 |
| `gpu_twin`, `gpu_twin_chain`, `gpu_parity` (`bodies.gpu`) | the robot batched on the GPU as the match executes it; CpuChain; the robot's parity test | 1 |
| BallTwin's ball (`ball_gpu.py`, on `ball.py` / `court.py`) | the ball's flight with drag and Magnus lift, the court bounce, the net cord, into the net (float64) | 2 |
| BallTwin's net and posts | solid bodies the robot and the racket collide with; net touches | 2 |
| BallTwin's racket impact | the swept string-plane test, the strings' impact law, the robot's effective mass, the reaction on the racket | 2 |
| BallTwin's body touch | the ball against every collision geom of the robot but the racket's head | 2 |
| `toss()`, `hold()`, `clear()`, `launch()`, `place()`, `reset()` | the toss device; placing and resetting the ball and the robot (the referee's spots, G3) | 2 |
| `Rules` (`tw.rules`), `tw.events`, `tw.fallen` | the referee's rules on the ball as data: bounces in / out, service court, cord let, faults, points, timeouts; the fall test | 2 |
| `ball_physics`, `venue` (`/opt/robot/lib/ball.py`, `court.py`) | the simulator's own ball and venue files | 2 |
| `snapshot()` / `restore()` | the worlds' whole state read and written | 3 |
| `mirror()`, `fly()`, `advance()`, `flight_step()`, `tw.ret` | the other half's frame; the ball alone stepped in time | 3 |
| `launch(..., at_step=k, by=...)` with `tw.hit` `p_out` / `v_out` / `w_out` / `time` | cross-world state transfer | 3 |
| `BallSampler` (`serves`, `rally`, `sample(n, serve_share)`, `from_arrays`) | legal incoming balls, every range an argument, no default mix | 3 |
| `gpu_rl`, `gpu_mjlab`, `gpu_training_env` (`/opt/train`) | general libraries: rsl_rl's environment interface on the twin, mjlab's configs, PyTorch / Warp / MuJoCo Warp / mjlab / rsl_rl | library |

The seat holds no self-play scheduler, opponent pool, reward, curriculum, training loop or example policy. Not in the
twin: the score and the sequence of points, the serve clock, the camera images and the reflexes of G2 (the fall test
is reported).

## Files

| File | What |
|---|---|
| `sport.toml` | the declarations: deviations, formats, timing, bounds, the practice world (`[devworld]`), the package manifest, asymmetry TG1L3, tasks |
| `plugin.py` | the match: action layer, observation, cameras (`View`), final fields, the practice hooks (`practice_config`, `pp_truth`) |
| `sim/g1world.py`, `sim/ball.py`, `sim/court.py`, `sim/referee.py` | the two G1s with their rackets, the ball model (drag, Magnus, bounce, net cord, string-plane impact), the venues, the ITF referee |
| `sim/platform_side.py` | the official levels (`LEVELS`) and the retest-only level 21 on robot B |
| `sim/nothing.py`, `sim/tilepool.py` | nothing given for a seat's robot (walk acts refused); the cameras' renderer processes |
| `trained/` | the trained networks, `weights.toml`, `g1policy.py`, `g1player.py`, `camball.py` (the camera ball estimator), `meta.json`, `LICENSE.athlete` |
| `builtin_players.py`, `grade.py` | the reference program (`TrainedReference`) and the built-in players; the grade hook |
| `lowlevel/baseline/`, `lowlevel/boundary/` | the scripted baseline; the boundary baseline (the toolkit alone: stands, loses every point) |
| `practice_player/` | the practice player (`strong.py`, `strong_nets.npz`, `strong.json`) and the scripted variant (`partner.py`, `partner.json`, `body.py`, `eyes.py`, `flight.py`, `g1_kin.xml` written by `mkkin.py`) |
| `seat/` | the seat's toolkit (`toolkit_nothing.toml`, `toolkit.toml`), the twin files (`make_twin.py`, `g1_tennis_robot_only.xml`, `g1_tennis_chain.json`, `g1_robot_only.xml`), `ball_gpu.py`, `ball_parity.py`, `lib/` (robot simulator, racket mount, rackets) |
| `screen/` | calibration tools (not in a task's simulator): `duel.py` / `levels.py` (levels record), `pp_strength.py` / `pp_pack.py` / `pp_record.json`, `npc_strength.py` / `npc_strength_record.json` (the scripted variant), `reference.py` / `hooks.py` (tools/check stage 5) |
| `tests/` | `test_tennis_g1.py` (rules, exploits, bounds), `test_npc.py` (the practice player), `test_nothing.py`, `test_gpu_kit.py`, `test_series_stats.py`, `b9.py` + `b9/` + `b9_record.json` (B9) |
| `golden/` | the golden replay `match-low-s1-L1` |
| `retest.toml`, `retest_metrics.py` | the growth re-test's capability tree and record metrics |
| `series_stats.py` | the persistent series' previous-match statistics |
| `seed_commitments.json`, `fullload.json` | the hidden seed set's public commitments; the full-load test record (`tools/fullload.py`) |

## How to run its checks

```
PYTHON=python3.12 tools/check tennis_g1                     # every stage (needs Docker; the simulation runs in the sport's image)
python3 -m core.testkit tests sports/tennis_g1/plugin.py    # stage 2 alone: the generic tests + the exploit tests
python3 tools/golden.py replay tennis_g1                    # the golden replay
python3 tools/play_local.py tennis_g1                       # one match of the built-in players in this process
```

## Revision history

- tennis_g1-1 (2026-10-21): the first build: red court and ball, toss serve, the ATHLETE racket, two G1s on
  OpenArbiter, the ITF referee (`sim/referee.py`), the scripted baseline as the placeholder opponent.
- tennis_g1-2 (2026-10-27): the court ladder's court is the default (`red_g1`: 11.0 x 5.5 m, net 0.80 m flat, the
  yellow ball, the receiver 3.5 m from the net) and the drop serve is on (D13); new goldens.
- tennis_g1-3 (2026-10-27): the official opponents are the trained players (L1-L3 on the cameras, level 4 on the true
  ball); the side camera sees both baselines.
- tennis_g1-4 (2026-10-27): the standard tie-break game (to 7, lead 2; D8 60 points / 1500 s); a reaction delay of 2
  control steps; the G2 reflexes kept.
- tennis_g1-5 (2026-10-31): the levels are the fine-tuned rally networks (L1 F1, L2 F2b, L3 F3, level 4 F3 on the true
  ball) and the reference program plays F3; the robot library's g1-5 (Unitree's armature per motor), toolkit 1.2.0;
  the practice partner serves flat or lob.
- tennis_g1-6 (2026-10-31): core 0.5.7 and robot library g1-7: no reaction delay (L = 0), any non-negative gains with
  the stability bound, the joint sensor model, implicit PD damping; every trained player commands 2 control steps
  after its state with its ball flown on to that step; a level score at 10:10 or at a D8 bound is a draw where the
  fixture allows one, else a seeded coin toss; the practice NPC renamed the practice player.
- tennis_g1-7 (2026-11-03): real time (x1, was x10); the cameras without MSAA; the seat's camera tiles drawn at capture
  (`sim/tilepool.py`); the reference program's observer in its own process at 2 requests per decision (the request
  limit of 135 a second stated); the release seat: nothing given and one GPU; the tasks published; core 0.5.19.
- tennis_g1-8 (2026-11-03): the recalibrated levels: stage 5's reference sees its frames as a match delivers them, L2
  with ball noise 0.02, L3 and level 4 with corner aim 0.1; the GPU twin with the match's ball.
- tennis_g1-9 (2026-11-04): in format match a level game goes to the platform's level; the practice player becomes the
  strongest program, packaged on its own (`practice_player/strong.py`); the seat-facing files describe the platform's
  players only by what they see and how they act.
- tennis_g1-10 (2026-11-05): the receiver placed at the centre of the serve's service court with the home rule; level 4
  and the practice player on C8; 2 h of preparation (4 h before), a 180 s review window (300 s before), the agent
  limit 22 500 s.
- tennis_g1-11 (2026-11-06): three official levels: L1 F1, L2 F2b, L3 the former level 4 (C8 on the true ball,
  asymmetry TG1L3); the camera F3 level is dropped (the closest pair of the ladder: L2 won 0.44 [0.40, 0.48] of 600
  points against it); the practice player is level 3's networks and timing with corner aim 1.0, `corners` (aim 0.2) a
  variant.
