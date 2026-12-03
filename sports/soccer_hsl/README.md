# soccer_hsl: humanoid robot soccer 3 v 3 (RoboCup HSL)

Robot soccer 3 v 3 under the RoboCup Humanoid Soccer League (HSL) Rule Book 2026 v1.1.1 (tag `rules-2026-v1.1.1`,
commit 06c44d4; GameController message version 20; github.com/RoboCup-HumanoidSoccerLeague/HSL-Rules), Large division,
Foundation configuration. Six full Booster T1 humanoids (23 joints; or the Booster T2 with `SOCCER_BODY`, 31 joints) of
the robot library, robot 1 of each team the goalkeeper, a white FIFA size 5 ball, the HSL M-Field (14 x 9 m, a 1 m
border strip), the GameController's ready / set / playing states, two halves of 10 minutes and a penalty shoot-out when
level. The deviations from the rulebook are D1-D15 in `sport.toml [[deviations]]`. The world takes the team size as a
parameter (`SOCCER_TEAM_SIZE` 2 or 5); the Tasks are 3 v 3 at real time (x1), except the Athlete team formats (x10).

| task | format | seats |
|---|---|---|
| `soccer_hsl-match-athlete-standard` | `match` | A (the three robots of team A) against the scripted team B (`coach.py`, levels 1-3, default 1); Athlete track, written on demand into `build/tasks/` (section Tasks), unranked |
| `soccer_hsl-duel-athlete-standard`, `-duel-athlete-persistent-standard` | `duel` | A (team A) against B (team B); fresh and persistent; Athlete track, written on demand into `build/tasks/` (section Tasks), unranked |
| `soccer_hsl-team-athlete-standard` | `team` (preview, x10) | A1, A2, A3 against B1, B2, B3: one robot each, the team channel between teammates; Athlete track, written on demand into `build/tasks/` (section Tasks), unranked |
| `soccer_hsl-team_match-athlete-standard` | `team_match` (preview, x10) | A1, A2, A3 (one robot each) against the scripted team B; Athlete track, written on demand into `build/tasks/` (section Tasks), unranked |
| `soccer_hsl-match-engineer-standard` | `match` | the Engineer track (joint level) against the scripted team |
| `soccer_hsl-duel-engineer-standard`, `-duel-engineer-persistent-standard` | `duel` | the Engineer coach duel; fresh and persistent |
| `soccer_hsl-team-engineer-standard`, `-team-engineer-persistent-standard` | `team` | the Engineer team duel: three seats of one model, one T1 each, against three of another; per side the team workspace `/team` and the team channel |
| `soccer_hsl-team_match-engineer-standard` | `team_match` (preview) | three Engineer seats, one T1 each, against the scripted team |
| `soccer_hsl-match_b-engineer-standard`, `soccer_hsl-team_match_b-engineer-standard` | `match_b`, `team_match_b` | re-test only (unofficial): the seat(s) on team B |

## Tasks

The committed Tasks of this sport, all on the Engineer track, and the board each one is ranked on (README,
"The 18 sports"). An unranked variant plays the same way, but no board ranks it.

| Task (directory under `tasks/`) | Task key | Board |
|---|---|---|
| `soccer_hsl-duel-engineer-persistent-standard` | `soccer-hsl-duel-engineer-persistent` | Continual board (Humanoid Soccer) |
| `soccer_hsl-duel-engineer-standard` | `soccer-hsl-duel-engineer` | Episodic board (Humanoid Soccer) |
| `soccer_hsl-match-engineer-standard` | `soccer-hsl-match-engineer` | unranked variant |
| `soccer_hsl-match_b-engineer-standard` | `soccer-hsl-match-b-engineer` | unranked variant, public dev seeds only (no registered hidden seeds: docs/KNOWN_ISSUES.md) |
| `soccer_hsl-team-engineer-persistent-standard` | `soccer-hsl-team-engineer-persistent` | Continual board (Humanoid Soccer Team) |
| `soccer_hsl-team-engineer-standard` | `soccer-hsl-team-engineer` | Episodic board (Humanoid Soccer Team) |
| `soccer_hsl-team_match-engineer-standard` | `soccer-hsl-team-match-engineer` | unranked variant, public dev seeds only (no registered hidden seeds: docs/KNOWN_ISSUES.md) |
| `soccer_hsl-team_match_b-engineer-standard` | `soccer-hsl-team-match-b-engineer` | unranked variant, public dev seeds only (no registered hidden seeds: docs/KNOWN_ISSUES.md) |

One match with the built-in reference player in every seat (Docker; machine and images: docs/QUICKSTART.md):

```bash
./eo run --task soccer-hsl-duel-engineer --entry oracle
```

A Continual series on a persistent Task: `./eo series` (tools/continual/README.md). This sport also defines
Athlete-track Tasks (the skill layer, unranked): `soccer_hsl-match-athlete-standard`, `soccer_hsl-duel-athlete-standard`, `soccer_hsl-team-athlete-standard`, `soccer_hsl-team_match-athlete-standard`, `soccer_hsl-duel-athlete-persistent-standard`. They are not committed;
`python3 tools/generate.py ensure soccer_hsl-match-athlete-standard` writes one into `build/tasks/` on demand.

## Rules

The T1 (1.18 m, about 30 kg) plays in the HSL Large division (Law 3.5: Middle allows at most 25 kg) on the M-Field;
3 v 3 is the Large division's Foundation configuration at full strength (Law 3.2). Constants in `soccer.py` /
`soccer_scene.py`; the texts every player reads are `sport.toml [spec]`.

| rule | here |
|---|---|
| field (Law 1.6) | 14 x 9 m, goal area 1 x 4 m, penalty area 3 x 6 m, penalty mark 2 m, centre circle 3 m, corner arcs 0.5 m, lines 5 cm, border strip 1.0 m, no boards |
| goals (Law 1.7) | 2.6 x 1.8 m, 1.0 m deep, white posts, soft nets (below) |
| ball (Law 2) | FIFA size 5 (r 0.11 m, 0.45 kg), white with 12 black pentagons (`models/ball_texture.png`), a thin shell |
| team (Law 3.2) | 3 v 3, robot 1 the goalkeeper (marked by its number, D12; holds the ball up to 10 s in its own penalty area) |
| periods (Law 7.2) | 2 x 10 min (`HALF_S` 600), mercy rule at a 10-goal lead, ball-stop extension at most 3 s |
| added time (Law 7.6) | automatic, for global game stuck only: each call adds 77 s to the period's time lost; the period runs on by that total rounded up to whole minutes, at most 5 min a period (D4) |
| states (Law 7.1) | ready 45 s (robots walk to legal positions themselves), set 2 s, playing; the clock stands still only in a period's first ready and set; at a period's start the robots stand on their own half's touchline |
| positions at set (Law 8.1, 8.2, 12.5) | kick-off: the other team in its own half outside the centre circle; the kicking team in its own half or the circle, at most one robot (the designated kicker) outside its own half; dropped ball: all in their own halves, outside the circle; judged by the trunk with 0.15 m for the feet; illegal: a removal penalty that does not count |
| motion in set (Law 12.5) | the trunk moving more than 0.1 m after the first second of set, or a kick: an in-place penalty of 15 s |
| kick-off goal (Law 8.1) | with 3 or more robots on the field two different robots must have touched the ball; ball in play after 0.15 m or 10 s |
| out of play (Law 9, 15-17) | touchline: the other team's kick-in (indirect free kick on the line); goal line: goal kick (direct, from the goal area's corner) or corner kick (direct) by the last touch |
| free kicks (Law 13) | 45 s for the kicking team (`FREE_KICK_S`), avoidance radius 1.5 m; opponents inside have 5 s to leave (`FK_LEAVE_S`; a robot back from a removal penalty: 5 s from its return), then one still 0.2 m inside is removed; an untaken free kick expires at 45 s (Failed Free Kick, Law 13.4: event `ball_free` with `failed: true`; either team may play the ball and the defenders may score directly); the ball is put clear of robots (at most 1 m towards the centre) |
| fouls near the ball (Law 12, 14.1) | pushing within 1.5 m of the ball in open play: a direct free kick; in the offender's own penalty area a penalty kick (ready 30 s, set, 60 s; the keeper on its line until the striker's touch, else a goal to the kicking team; the striker may not touch twice) |
| pushing (D8) | an opponent falls within 0.5 s of contact while the offender moved towards it faster (> 0.15 m/s more) and the contact carried at least 60 N s in the last 0.5 s (`PUSH_IMPULSE_NS`); or an opponent pushed more than 0.6 m back in one contact; or contact over 5 s; a kicking robot within 1.3 m of the ball is exempt |
| removal penalty (Law 12.2) | 45 s + 10 s per counted team offense (pushing, ball holding, playing with arms, leaving the field); served beside the own penalty mark just outside the field, the spots 1.6 m apart (`BENCH_SPACING_M`); the robot re-enters by itself; all penalties end at half time |
| game stuck (Law 8.3) | local: the ball moved at most 0.1 m in 10 s with a robot within 0.5 m of it (from the robot's edge; the 10 s counted only while a robot is that near): the nearest robot removed (not counted); global: no robot within 1 m for 30 s, or the ball not moved 0.1 m in 30 s of play: dropped ball and 77 s of added time; neither while a set play runs (a free kick, kick-off or penalty kick before its ball is in play), as the GameController autoreferee does |
| Clear Ball (Law 12.5), Untangling (Law 12.8) | a ball touching a robot with its centre within 0.2 m of the trunk for 1 s is placed 0.1 m in front of it; two opponents locked 3 s without moving 0.1 m are moved apart to 0.5 m from the ball |
| ball holding (Law 12.5, D10) | the ball's centre inside the convex hull of the robot's legs, waist and trunk seen from above for more than 5 s (keeper 10 s with a foot in its own penalty area); never on a fallen robot |
| leaving the field (Law 12.5) | the trunk beyond the border strip, or a robot against the goalposts or the net for more than 5 s; a fallen robot against the goal is under the fall rules |
| goal (Law 10) | the whole ball over the line inside the goal; the world freezes for the reviews, the ready state starts, and the ball stays in the net until set puts it on the centre mark |
| shoot-out (Law 14.2) | 3 kicks each, then up to 3 sudden-death rounds ranked by the HSL kick categories, then a seeded coin toss; all kicks at one goal drawn from the seed; striker on the penalty area's edge, keeper on the goal line (trunk within 0.3 m) until the touch; 60 s per kick; the striker's arm moving into the ball ends its kick with no goal (D11) |
| draws (D7) | a fixture that allows a draw (a round-robin match) ends level at full time as a draw; every other level match goes to the shoot-out |
| team channel (Law 3.9) | 512 bytes per message, one message per robot every 0.2 game s, 12000 per team and match; while the world stands still one message per seat every 1 s, at most 600 per period (`[team_channel]`) |

**Fallen robots** (Law 12.5, D10). Nobody lifts a fallen robot: it gets up by itself. Fallen: the trunk below 0.59 x
the stand height (T1 0.40 m) or tilted more than 60 degrees. An attempt: the trunk rises 0.22 x the stand height above
its lowest point; it fails when the trunk sinks back below half that rise and does not rise again within 2 s
(`ATTEMPT_MERGE_S`), or after 12 s. Standing (0.85 x the stand height, within 25 degrees of vertical) for 1 s ends the
fall. No attempt within 20 s, or 3 failed attempts (4 when another robot touched it while down), is incapable: a
removal penalty that does not count. A robot removed while fallen lies at its penalty spot on its back along the
touchline, may get up there, and returns only once it stands; still lying 20 s after its penalty time ran out
(`HANDLER_ASSIST_S`), its handler stands it up and it serves 30 s more (`HANDLER_EXTRA_S`, event `handler_assist`).
After a get-up the walking skill steps in place for 1 s (`GETUP_STEP_S`).

**Arms and stance.** An arm link touching the ball while moving towards it faster than 0.2 m/s (relative to the trunk)
is a counted removal penalty and the ball goes back where the arm touched it, except during a fall or get-up (trunk
tilted more than 35 degrees) and for the goalkeeper in its own penalty area. A goal off an arm during a fall or get-up
does not count (goal kick). Feet more than 1.5 x the shoulder width apart (T1: 0.37 m) for more than 10 s is incapable.

**Nets.** Soft net boxes (`soccer_scene.NET_SOLREF` 0.05 s, damping ratio 2, 8 cm thick behind the drawn 2 cm net) keep
a shot in the goal; behind each a backstop only the ball touches (`soccer_scene.NET_STOP_*`: 30 ms, damping ratio 2,
30 cm thick, at least 0.25 m behind the goal line) stops a 6-16 m/s shot within 0.26 m of the drawn net.

Not applied (D4, D10): change of ends, the inactivity rule, cautions and send-offs, timeouts, the 10 s whistle delay.
The players see the states in `referee.game_controller` (`state`, `set_play`, `kicking_team`, `secs_remaining`,
`kick_off_kicker`), the keeper in `referee.goalkeeper`, a penalty kick in `referee.penalty_kick`, in-place penalties as
`penalties.*.in_place`. Termination bounds: at most 53 units, 951 s per unit, 2741 s of simulated time
(`[termination]`, `test_termination_bounds_follow_the_rules`); a typical match is about 1300 s of game time.

## Interface

- **Robots** (D13; `bodies/booster_t1_23dof`, `bodies/booster_t2`, mounted through `bodies/vendor_body.py`): the
  vendor's MJCF, joint ranges, armature and torque-speed curves under the body-realism rule A + B
  (`bodies/realism.py`): the platform's fixed PD from the armature every 5 ms behind a 20 ms action latency, 20 ms
  control steps, self-collision; no motor heating, bus power limit or back-EMF braking. The head camera is the vendor's
  frame on the head pitch link (80 degree vertical field of view).
- **Athlete track** (action level `high`, the learned skill layer `skills.py`, weights `rl/skills/<body>/`, NumPy
  float64). Per robot (`entity` = its number, one act per robot in flight): `walk v = [vx, vy, wz]` in [-1, 1], scaled
  per axis onto the walking skill's range (T1: forward 3 m/s, backward 1 m/s, sideways 1 m/s, turning 2 rad/s), the
  followed command moving towards the request by at most 2 m/s^2, 2 m/s^2, 4 rad/s^2; `stand`; `kick` (power in
  [0, 1] or a target speed 0.5-3.5 m/s off the foot, above it the strong kick of about 6 m/s; aim within +-0.6 rad,
  scattered by 7 deg sd drawn from the match seed, `KICK_AIM_SD`; the learned stand kick walks the robot to about
  0.27 m behind the ball on the kick's line, stops and kicks; called off after 4 s plus 1 s per 0.35 m of starting
  distance, at most 10 s, or when the ball moves 0.5 m; no kick of a rolling ball); `receive` (traps a rolling ball;
  event `receive_over`); `dribble v = [vx, vy]` (0.3-1.2 m/s, until the next command or the ball is 1.5 m away:
  `dribble_lost`); `look` (head yaw / pitch or a field point, at most the head motor's speed; `head` [yaw, pitch] on
  every body command). A fallen robot gets up by itself (the learned get-up); commands are refused for a fallen or
  penalized robot.
- **Engineer track** (action level `low`, `plugin.LOW_SCHEMA`). Per robot `joints` (a target for every joint, 23 on
  the T1, 31 on the T2, for the next 20 ms control step), `traj` (up to 50 rows) or `hold`; a batch takes effect at one
  step. Values are clipped to the joint ranges (a non-finite value refuses the command); no per-step rate limit on the
  leg targets; the motor curves bound torque and speed. After every placement the referee holds the trunk 1 s while the
  rows already act. The skill layer's actions are never given (`[modes.low] forbidden`) and the seat holds no learned
  skill or weights. On silence a robot holds its last row; a robot left alone may fall and is removed after 20 s
  without an attempt to get up.
- **Engineer toolkit** (`seat/toolkit.toml` 3.2.2, at `/opt/robot` in the seat; exploit E25): the robot-only models
  (`seat/<body>_robot_only.xml`, from `make_robot_only.py`), `lib/robot_sim.py` (one robot under the match's execution
  chain; open-loop rows end within 2 mm of the match world), the robot library's body files, the GPU training kit
  (`lib/robot_sim_gpu.py`, `bodies/gpu`, `/opt/train`; `docs/gpu_training_kit.md`) and the soccer twin
  (`lib/soccer_twin_gpu.py`, `lib/soccer_twin_model.py`, `<body>_soccer_twin.xml`, `soccer_twin_rules.json`, written
  from the match's own model by `make_soccer_twin.py`: the ball, the goals and both teams' robots on the GPU, rule
  events as data, no referee or rewards; parity in `soccer_twin_parity.py`, `tests/test_gpu_kit.py`).
- **Engineer resources.** One GPU per seat (half an RTX PRO 6000 Blackwell, a MIG 2g.48gb instance, 48 GB;
  `framework/task/defaults.toml [seat.gpu]`), 2 h of preparation (`start_timeout_s` 7200), an agent budget of 5 h. The
  Athlete tasks keep 30 min of preparation and no GPU.
- **Observation** (`[observation]`, no ground truth at either level). Per own robot one head-camera tile (480 x 360),
  a frame every 20 ms control step delivered 2 steps (40 ms) late; its own state (coach formats: exact
  self-localization in the team frame, D14; `team` and `team_match`: no pose, the IMU without a heading and a
  leg-odometry estimate); the referee's information and events. The players' images use camera-only decimated robot
  meshes (`models/camera_lod/`, `[observation.camera_lod]`).
- **Practice world** (`[devworld]`, Engineer tasks): the match's world with opponent `none`, `practice_player` or
  `self`; the seat is always team A.
- **Scripted team** (formats `match`, `team_match`): `coach.py` plays as a player seat (its own process, at the
  players' camera latency, `CamView`), on the natural-gait walking policy (`nat_gait.py`, `rl/scripted/<body>/`).

## Opponent levels

Three official levels L1 < L2 < L3 (`RCB_LEVEL`, default 1; `coach.COACH_LEVELS`). Public match seeds are 101..
(L1), 202.. (L2), 303.. (L3).

| level | what it is |
|---|---|
| L1 | reacts 3 s late, decides once a second, walks at most 0.65 m/s, loose kick line-up, shoots from within 3 m |
| L2 | both field robots go for the ball, 2 s, twice a second, 0.8 m/s, tighter line-up, 4 m |
| L3 | the tactical team (`coach.TacticalCoach`): L2's walking caps, 0.15 s reaction, a decision every step, time-to-ball striker, keeper on the ball-goal line, goal-side tackle, press, carry-or-shoot |

**Ladder** (fresh seeds 61201-61224, 61301-61324, 61101-61118; world level, `screen/ladder.py`, both teams scripted
on the camera observation model at the players' latency, 2 x 10 min; sides and kick-off alternated; share = wins /
games with a Wilson 95 % interval, the shoot-out deciding a level match; margin = regulation goals, bootstrap 95 %):

| pair | games | W-L | share (95 % CI) | goals | mean margin (95 % CI) |
|---|---|---|---|---|---|
| L2 v L1 | 24 | 23-1 | 0.96 (0.80-0.99) | 95:27 | +2.83 (+2.12, +3.50) |
| L3 v L2 | 24 | 24-0 | 1.00 (0.86-1.00) | 145:23 | +5.08 (+4.17, +5.92) |

**Reference and practice player** (in process: `screen/joint_match.py --player JointCamCoach`, the Engineer camera
reference, seeds 61401-61420, kick-off alternated; `screen/practice_player_strength.py --pp tactic4`, seeds
61501-61520, kick-off by seed parity; 2 x 10 min):

| player | vs | games | W-L | share (95 % CI) | goals | mean margin (95 % CI) |
|---|---|---|---|---|---|---|
| reference (JointCamCoach) | L1 | 20 | 10-10 | 0.50 (0.30-0.70) | 34:26 | +0.40 (-0.40, +1.25) |
| reference (JointCamCoach) | L2 | 20 | 3-17 | 0.15 (0.05-0.36) | 21:59 | -1.90 (-2.80, -1.00) |
| reference (JointCamCoach) | L3 | 20 | 0-20 | 0.00 (0.00-0.16) | 2:99 | -4.85 (-5.40, -4.35) |
| practice player (tactic4) | L1 | 20 | 20-0 | 1.00 (0.84-1.00) | 197:0 | +9.85 (+9.60, +10.00) |
| practice player (tactic4) | L2 | 20 | 20-0 | 1.00 (0.84-1.00) | 189:2 | +9.35 (+8.95, +9.70) |
| practice player (tactic4) | L3 | 20 | 20-0 | 1.00 (0.84-1.00) | 128:9 | +5.95 (+5.15, +6.75) |

The reference's win share falls with the level (0.50, 0.15, 0.00); the practice player beats every level (a 10-goal
lead ends a match). The reference games ran in portable float mode, the rest in native mode (each row in one mode).

**Practice player** (`practice_player/`, `[devworld.practice_player]`): the platform's own team, never official,
reading its team's declared true state in a practice world, in its own container. Its default mode `tactic4` is the
truth reference's plan with team play (carrying the ball, chasing the predicted ball, the keeper's rush, team-mate
spacing, ball shielding, passes to a free team-mate) and parameters from a continual league search
(`tactic4.json`), on its own gait (`rl/scripted/<body>/loco_nat_pp3.npz`). Modes `tactic3`, `tactic2`, `tactic`,
`strong`, `loco` and `camera` stay selectable (scene `practice_player`); each newer mode beat the one before on fresh
seeds (tactic4 v tactic3 26/32, +1.25 goals a match; tactic3 v tactic2 50/72, +1.17). At the retest-only platform
level 21 it plays team B of the match format.

## Physics facts

| quantity | value | source |
|---|---|---|
| ball rolling deceleration | 0.30 m/s^2 (`soccer.ROLL_DECEL`); a kicked ball first skids and rolls on at about 3/5 of its speed | B-Human's ball model for the T1 fields of HSL 2026 |
| ball bounce | contact solref [0.06, 0.17] over about 6 physics steps of 5 ms (E29); a 2 m drop rebounds 0.65-0.82 m; vertical restitution 0.57-0.71 at 1-20 m/s; a bounce never gains energy | FIFA turf 0.60-1.00 m (D15) |
| ball inertia | a thin shell, 2/3 m R^2 | a size 5 ball is a pressurised shell |
| foot-turf contact | friction 1.0; the floor's 10 ms time constant mixed with MuJoCo's default on the robot's side (about 15 ms), as the skills were trained | D15 |
| kick direction scatter | 7 deg sd | real T1 kicks: direction cosine 0.94-0.99 (UT Austin Villa, ICRA 2026) |
| head limits | T1 yaw +-1.309, pitch -0.35 .. 0.96 rad (DM4310, 41.89 rad/s); T2 yaw +-1.10, pitch -0.314 .. 0.401 (B4522-35, 18.5 rad/s) | the vendor models |

The learned skills read the head joints at the angles they were trained with (`soccer_scene.BODY_WORLD`
skill_head_obs: T1 (0, 0.64), T2 (0, 0.325)); with that reading `screen/head_walk.py` finds no change in falls or
walking error for any head pattern. On the T2 the scripted plan corrects for that body's walking drift
(`coach.WALK_FIX`).

**Machine** (`[machine]`, x1, CPU rendering): matches ran stably with 6 world vCPU (match) and 8 (duel); the
scripted team's program takes 0.24 ms per 20 ms step (`[platform_seat]`, 4 vCPU). The Engineer team duel takes one
192-vCPU machine with 4 RTX PRO 6000 (six MIG halves).

## Reward keys

The core writes `success`, `valid_trial`, `technical_failure`, `grader_error`, `missing_log`, `deterministic`,
`match_over`, `seed`, `official_config`, `video_rendered`, `<seat>_won`, `<seat>_no_show`,
`<seat>_transient_api_errors`, `<seat>_unrecovered_api_errors`, `no_show`, `solo`, `direct_play`,
`lowlevel_actions`. `grade.py` adds: `official_config` (match seeds per level, duel / team seeds 1-3), `ready_forfeit`,
`unfinished`, `slowdown`, `steps`, `A_goals`, `B_goals`, `A_won`, `B_won` (team: the team's result), `shootout`,
`A_shootout_goals`, `B_shootout_goals`, `end_mercy`, `end_coin_toss`, `n_messages`, `team_channel_on`, `n_reviews`,
`sim_lag_late_max_s`, `sim_lag_late_p99_s`, `sim_effective_slowdown`; match: `won`, `level`, `goals_for`,
`goals_against`, unprefixed seat keys; per seat (prefix `<seat>_` except in the match format): `attempts`, `applied`,
`refused`, `refused_robot`, `dropped`, `observations`, `messages`, `act_s_max`, `metered_requests`,
`metered_output_tokens`; per robot `<robot>_goals`, `_own_goals`, `_shootout_goals`, `_touches`,
`_passes_completed`, `_kicks`, `_kick_falls`, `_kicks_cancelled`, `_falls`, `_pushed_over`, `_penalties`,
`_distance_m`, `_messages`. The continuous score is the regulation goal difference (`[score]`, -10 to 10).

## Files

| File | What it is |
|---|---|
| `sport.toml` | rulebook and deviations D1-D15, `[models]` (booster_t1_23dof, booster_t2), formats, `[team_channel]`, `[team_space]`, modes, platform seat, timing, practice world and practice player, package, Engineer toolkit, termination, observation, rule texts (`[spec]`), tiebreaks, exploits, players, fairness, seeds, reference check, score, tasks, capabilities, machine sizes |
| `plugin.py` | `SoccerMatch` around `soccer.World`; `RobotLayer` (Athlete), `JointLayer` (Engineer); the scene for the renderers; the game spec; the platform seat and the practice hooks |
| `soccer.py`, `soccer_scene.py` | the world (robots through `bodies/vendor_body.py`, the skill layer, the referee and GameController) and the scene (field, soft nets and backstops, head cameras) |
| `skills.py`, `rl/skills/<body>/` | the Athlete track's learned skills (loco, getup, kick, receive, dribble) |
| `coach.py` | the official scripted levels L1-L3 (`COACH_LEVELS`, `Coach`, `TacticalCoach`, `plan_robot`, the ready formations) |
| `nat_gait.py`, `rl/scripted/<body>/` | the scripted teams' and the practice player's natural-gait walking policy |
| `skill_walk.py` | the platform's walking and get-up skills at the joint level, for the Engineer oracle (`JointReference`) and the tests; never in a seat |
| `builtin_players.py` | built-in players: `Reference` (camera only), `JointReference`, `Chase`, `StepReference`, `StepChase`, `Stand`, `Random` |
| `practice_player/` | the practice team (`team.py`; `tactic.py` with `tactic*.json`, `ref_plan.py`, `camera_team.py`); never in a seat |
| `goal_chain.py` | each goal's touch chain (data for goal attribution; physics, referee and score unchanged) |
| `overhead.py` | overhead cameras of the 2 v 2 world (no format of this sport uses them) |
| `rl_joint.py`, `rl/joint/` | a joint-level RL opponent (screening; refused on the full robots) |
| `rl_team.py`, `rl/team/` | a learned team plan (screening only) |
| `reference_check.py` | the reference check's match hook (`tools/check` stage 5, `[reference]`) |
| `grade.py` | reward fields (`evaluate(final)`, above) |
| `models/` | `ball_texture.png` (from `make_ball_texture.py`), camera-only robot meshes (`camera_lod/`, `NOTICE.md`) |
| `seat/` | the Engineer toolkit (above) |
| `golden/` | golden replays: `match-L1-s101` (reference v L1, seed 101), `duel-ref-s1-A` (reference on both seats, seed 1) |
| `screen/` | screening scripts: `ladder.py`, `joint_match.py`, `practice_player_strength.py`, `head_walk.py`, `perception_diag.py`, `stall.py` |
| `series_stats.py`, `retest.toml`, `retest_metrics.py` | the persistent series feed and the growth re-test |
| `seed_commitments.json`, `fullload.json` | public commitments of the hidden seeds; the full-load test rows |
| `tests/` | `test_soccer_hsl.py` (one test per `[[exploits]]` entry, the B9 joint-level feasibility test), `test_gpu_kit.py`, `test_platform_seat.py`, `test_pp_platform_level.py`, `test_specleak.py` |

## Running the checks

```bash
python3 -m core.testkit tests sports/soccer_hsl/plugin.py      # the sport's tests, in the sport's image
PYTHON=python3.12 tools/check soccer_hsl                       # all stages
python3 tools/golden.py replay soccer_hsl
python3 sports/soccer_hsl/tests/test_gpu_kit.py                # the GPU twin's parity (skips without the kit's GPU Python)
```

An in-process match takes 8-25 CPU minutes; stage 2 (about 22 matches) and stage 4 (80 matches) run for hours. A golden
case replays in about 20-35 min.

## Core hooks

Two settings the plugin sets itself when the core serves it: `RO_SIDES` from `[formats.<f>] sides` for the team
formats (without them every seat would be its own side and the team channel would stay off), and `LP_NUM_THREADS=2`
(Mesa's llvmpipe otherwise starts one render thread per host CPU in every camera worker, beyond the sim container's
pids limit).

## Revision history

- soccer-rc-33 (2026-11-20): goal nets hold fast shots (a backstop behind each soft net box); the striker's arms are
  judged in the shoot-out (D11).
- soccer-rc-30 (2026-11-06): three official levels L1 < L2 < L3 (the former levels 2-4, renumbered; the former
  warm-up level 1 dropped); public seeds 101.. / 202.. / 303...
- soccer-rc-29: the team workspace `/team` is shared again in every review window.
- soccer-rc-28 (2026-11-05): joint-level row values outside the joint ranges are clipped, never refused.
- soccer-rc-27 (2026-11-04): the Engineer team format official (one seat per robot, both sides models; x1, 2 h,
  one GPU half per seat) and its persistent release.
- soccer-rc-26 (2026-11-04): no vendor marks on the T1; bold white jersey numbers on chest and back.
- soccer-rc-25 (2026-11-04): no game stuck during a set play; Failed Free Kick at 45 s; a robot back from a penalty
  gets 5 s to leave a free kick's region; the handler stands up a robot lying past its penalty.
- soccer-rc-24 (2026-11-04): the Engineer team_match task; the team workspace and channel budget; the retest-only
  platform level 21 (the practice player).
- soccer-rc-23 (2026-11-04): practice player default mode `tactic4`.
- soccer-rc-22 (2026-11-03): every goal's touch chain recorded (data only).
- soccer-rc-21 (2026-11-03): the seat's soccer twin defaults to the match's 3 v 3 (toolkit 3.2.0).
- soccer-rc-20 (2026-11-03): practice player default mode `tactic3`.
- soccer-rc-18 (2026-11-02): practice player default mode `tactic2`.
- soccer-rc-17 (2026-11-03): after a get-up the walking skill steps in place for 1 s.
- soccer-rc-15 (2026-11-02): practice player default mode `tactic`.
- soccer-rc-14 (2026-11-02): the practice player plays the truth reference's plan on its team's declared true state.
- soccer-rc-13 (2026-11-02): a robot removed while fallen lies at its penalty spot; penalty spots 1.6 m apart; quick
  rise-and-fall cycles are one attempt; pushing needs 60 N s; no review after a dropped ball.
- soccer-rc-12 (2026-11-02): /spec gives each head camera's mount and intrinsics, never its world pose.
- soccer-rc-11 (2026-10-31): the Athlete track moves the head (`look`); the scripted levels play as platform seats.
- soccer-rc-10 (2026-10-30): real time (x1), a camera frame every control step delivered 2 steps late, camera-only
  meshes; the Engineer standard (no learned skill in the seat, toolkit 3.0.0).
- soccer-rc-9 (2026-10-27): the full official robots (Booster T1 23 DoF, T2 31 DoF) under the body-realism rule; the
  HSL 2026 fallen-robot rules (robots get up by themselves); learned Athlete skills; the scripted levels on the
  natural gait.
- soccer-rc-8 (2026-10-26): ball rolling deceleration 0.30 m/s^2; kick speed set off the foot; 7 deg kick scatter.
- soccer-rc-7 (2026-10-25): a learned in-walk kick; the T1's published leg torques.
- soccer-rc-6 (2026-10-24): added time for global game stuck (Law 7.6); soccer-rc-6a: the scripted team's camera model
  at the players' camera latency.
- soccer-rc-5 (2026-10-24): local game stuck counts only while a robot is near; global game stuck also for a still
  ball.
- soccer-rc-4 (2026-10-23): game stuck with the HSL GameController autoreferee's numbers.
- soccer-rc-3 (2026-10-22): the ball's contact resolved over about 6 physics steps (no energy gain).
- soccer-rc-2 (2026-10-22): the official levels on camera observation.
- soccer-rc-1 (2026-10-17): the HSL Rule Book 2026 v1.1.1 version of the 2 v 2 world: 3 v 3 on the M-Field,
  out-of-play restarts, the GameController's states, a white ball, soft nets.
