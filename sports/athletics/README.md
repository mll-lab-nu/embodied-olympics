# athletics

The straight sprints for humanoid robots on the v0.2 framework (docs/ARCHITECTURE.md §2, §4, §7): **100 m** and
**110 m hurdles** under the World Athletics Competition and Technical Rules (TR 16-22), with the deviations D1-D10 of
`sport.toml`. The athlete is the robot library's **Unitree G1** (`bodies/unitree_g1`: Menagerie's G1, 29 joints, the
real joint and motor limits), driven through the library's joint-group arbiter (`bodies/control/arbiter.py`, the one
trusted limit / servo path). The two modes follow the common framework of `framework/skilleval/` (#39).

## Two modes (framework §6.3; sport.toml [modes.high] / [modes.low])

The skill API is one skill, **`run(vx, vy, wz)`** (`skill_api.py`: ranges 0 <= vx <= 5 m/s, |vy| <= 0.12 m/s,
|wz| <= 0.5 rad/s).

| | High: Agent as Athlete | Low: Agent as Robotics Engineer |
|---|---|---|
| command | `run {vx, vy, wz}`, executed by the platform's **G1 running policy** (`run_policy.py`; C1801SYQ/g1_running, Apache-2.0, `policy/NOTICE.md`): 50 Hz from the robot's own sensors, its targets through the arbiter's `plan` like any player's; **and** the player's own `plan` for any groups (below) | `plan {groups, q, qd?, tau?, kp?, kd?}`: rows of joint targets for the leg / waist / arm groups, 10 ms each, up to 300 |
| the platform gives | the gait (any speed up to about 4 m/s; faster commands fall) | the robot model (`/opt/robot/g1_robot_only.xml` + meshes), the plan interface, standing on the stand gains until the first plan |
| the player does | react to the gun (anticipation against the false-start rule), choose the speed, keep the lane from the camera; optionally its own joint plans (a start posture, a hurdle step) | all of that **plus the gait** (no walking or running policy), and deliver `run` at `/app/output/skill/run.py` |
| events | 100 m (the 110 m hurdles has no high level yet: below) | 100 m and 110 m hurdles |

| task | format | level |
|---|---|---|
| `athletics-100m-engineer-standard` | `100m` | low: A alone in lane 4; the mean time of three attempts (a failed attempt counts 120 s; no finish at all: the mean distance / 120 s) |
| `athletics-110mh-engineer-standard` | `110mh` | low: ten 0.08 m hurdles; the mean time of three attempts (a failed attempt counts 150 s; no finish at all: the mean distance / 150 s) |
| `athletics-100m-engineer-persistent-standard` | `100m` | low: a series of meetings, the program and notes carried |
| `athletics-110mh-engineer-persistent-standard` | `110mh` | low: a series of meetings, the program and notes carried |
| `athletics-100m-duel-engineer-standard` | `100m-duel` | low: A and B in lanes 4 and 5; the first to win two races (preview since athletics-12, not in the release) |
| `athletics-110mh-duel-engineer-standard` | `110mh-duel` | low (preview since athletics-12, not in the release) |
| `athletics-100m-practice-athlete-standard` | `100m-practice` | high (practice, not in the release) |
| `athletics-100m-duel-practice-athlete-standard` | `100m-duel-practice` | high (practice, not in the release) |

### The track world on the GPU (C4-twin, 2026-11-06; no change to the game)

The Engineer seat's GPU training kit has, besides the robot-only twin (`seat/g1_twin.xml` + `seat/g1_chain.json`),
the match's track world: `seat/lib/track_gpu.py` `TrackTwin` (in the seat `/opt/robot/lib/track_gpu.py`), built from
`seat/lib/track_twin_model.py` and the match's numbers in `seat/track_twin.json` (both written or checked from
`track.py`, `plugin.py` and `sport.toml` by `seat/make_twin.py`). What it holds (the four layers of the twin standard):

| layer | in TrackTwin |
|---|---|
| 1 body | the format's G1s under the match's execution chain (`g1_chain.json` once per robot), the match's stand before a group's first rows (stand gains, the legs' weight support, gravity compensation of the waist and arms) |
| 2 what exists in the match | the track surface, lane lines, start and finish lines and the floor (the match's geoms); the hurdles of the race's lanes as the match's hinged bodies (`track._hurdle`, the knock-over force at the bar, the down angle, contact with the robots only); the duel's two robots in one world (between them the feet's contact spheres collide, as in the match); the starter (set, the seeded gun hold); the referee as data, every control step and every physics step in the match's order (false start TR 16.8, lane TR 17.3.1, down 10 s, TR 22.6.1-22.6.3, the finish by the torso's hull points, the time limit): `status`, `reason`, `time`, `cleared`, `knocked`, `progress` and the step's `events`; placement and reset (`place(ids, lanes, x, gun, q)`) |
| 3 neutral utilities | cross-world state transfer (`snapshot`, `load(..., lanes, at_step=k)`; `track_twin_model.match_snapshot(world)` from a match world), readers (`torso_front`, `toes`, `own_hurdle_q`, `clock`, `phase`, `results`), the event log |
| 4 methods | none |

Defaults are the match: `TrackTwin()` is the 100 m with one robot in lane 4; `fmt` sets the 110 m hurdles and the
duels (two robots, lanes 4 and 5). Tests (`tests/test_gpu_kit.py`): `test_track_twin_files_are_the_match` (the json
is `make_twin.py`'s output now; every format's composed model equals `track.build_model`'s hurdles, track geoms,
floor, robot collision geoms and pairs, exactly), `test_track_twin_defaults_are_the_match`,
`test_track_race_between_worlds` (snapshot / load now and at a step, a duel's lanes swapped; match states through the
twin's referee) and `test_track_parity` (`seat/track_parity.py`, long: `TRACK_PARITY_N`). Parity with the match world
(MuJoCo 3.3.7 float64 against MuJoCo Warp float32, the same states and rows; the nine scenarios in turn, which raise
every rule on the match side; tolerances `track_parity.TOL`):

| trial | CPU (kit image), 72 episodes | RTX PRO 6000, 288 episodes | tolerance |
|---|---|---|---|
| referee on the match's states: the same events (kind, step, rule, hurdle, finish time within 0.5 ms) | 72 / 72 | 288 / 288 | all |
| free physics: the same disqualifications and finishes | 72 / 72 | 288 / 288 | 90 % |
| free physics: every event the same | 72 / 72 | 281 / 288 | 85 % |
| free physics, standing until and through the gun: pelvis / joints | 0.017 mm / 3.0e-5 rad | 0.044 mm / 5.5e-5 rad | 0.5 mm / 0.001 rad |
| knocked hurdles down or not (pushes of 0.9-1.5 x the knock-over force) / hinge angle | 5 / 5, 8.0e-7 rad | 5 / 5, 8.1e-7 rad | all / 0.02 rad |

On the RTX PRO 6000 (CUDA graph) the twin steps 4096 worlds of the 100 m at 53 control steps per second (2160
simulated seconds per second), the 110 m hurdles at 12 (506), 2048 worlds of the 110 m hurdles duel at 12 (252).

### Revision athletics-12 (2026-11-06): a meeting alone without a finish is placed by the distance covered; the duels are previews; the solos on one MIG half

The user's decision of 2026-11-06 (the 110 m hurdles had no finisher among the model runs: every one scored the floor
110 / 150 = 0.733 and all tied). Alone, a meeting with at least one valid finish scores as before (the distance / the
mean time of the three attempts, a failed attempt counting the time limit). A meeting without any valid finish scores
the mean distance covered over its three attempts divided by the race's time limit (m/s): each attempt's distance is
the referee's `progress_m` (the farthest the torso's front got while running; a disqualified attempt keeps what it
covered up to the foul, a false start about nothing; a race not run counts 0). The best such meeting stays below
distance / limit, every meeting with a finish above it, so finishers always rank first and the success line
(`score_at_least` 0.8334 / 0.7334) is unchanged. Both events, 100 m and 110 m hurdles; the duels are unchanged (a race
already goes to the farther robot when nobody finishes). final.json `sport_fields` adds `attempt_progress_m` and
`countback_progress_m` (equal means: the better best distance, then the second-best, then the seeded lot); the series
feed lists them. The goldens replay unchanged (the solo golden's reference finishes; the duels' scores are race wins).

### The hurdle height from the G1's ability (2026-10-31, owner's decision; no change to the game: athletics-9)

The owner asked to set the 110 m hurdles' height from what the G1 can really do (the official height scaled by the
G1's leg length or stature; if that is out of reach, the highest height a realistic gait clears with margin). It stays
0.08 m (sport.toml D3; the derivation in the internal screening notes section 8.3):

- **Scaled:** 1.067 m (TR 22, men) x 0.689 / 0.977 (the G1's hip joint above the sole, standing straight / a male
  hurdler's lower-limb length, Iskra & Walaszczyk 2003) = **0.75 m**; by stature 1.067 x 1.32 / 1.843 = 0.76 m. That is
  above the G1's own hip joint (a human hurdle is 1.09 leg lengths, cleared by a hurdle stride at 8-9 m/s).
- **What the G1 can clear** (bodies/unitree_g1 g1-5 in MuJoCo, Unitree's torque-speed curves and torque limits, the
  plan interface's gain caps; a random and local search over a crouch, push, tuck and landing): a standing two-leg
  tuck jump lifts the robot's lowest point to 0.75 m only if it need not land (it collapses); landed upright 1.5 s
  later, **at most 0.62 m**; neither runs. So the scaled height is out of reach for any racing gait.
- **What a running gait clears:** our hurdle skill (lowlevel/reference_110mh, h11) at 2.5 m/s, true hurdle distance,
  seeds 1-8 x 3 attempts per height: 0.08 m 24/24 finished (6.8 hurdles down of 10), 0.10 m 23/24 (9.4 down: it no
  longer clears, it runs through), 0.12 m 2/24 (21 left the lane), 0.14-0.30 m 0/24 (falls at 15-25 m). The highest
  height it finishes with margin is 0.08 m; real humanoids step over 0.30 m foam bars at walking pace (World Humanoid
  Robot Games 2026 rules, 100 m obstacle race), which needs a step-over skill we do not have.
- The distances stay official, not scaled (13.72 / 9.14 / 14.02 m); the toppling force stays 17.4 N (the official
  3.6-4.0 kg scaled by mass).
- **The camera Reference's hurdle estimate re-calibrated** (`HurdleSight`, found by the step-4 batch): its odometry
  ramped at the skill's command rate (1.5 m/s per s) while the g1-5 robot accelerates at about 0.9 m/s per s, so it
  ran 1.5 m ahead by hurdle 1 and its 1 m gate after the first fix kept the real bar out: 10 of 30 races fell just
  after hurdle 1. RAMP = 0.9 (measured) and a gate that widens by 0.5 m per second without a fix (at most 3 m): 30/30
  races finished, 47.46-49.08 s (seeds 1-10, in-process).

### Revision athletics-7.1 (2026-10-19): the cameras' near plane 0.1 m

- **The head camera's near plane is 0.1 m** (`track.camera_planes`: `vis.map.znear` = 0.1 m / the model's extent,
  `zfar` 2 x extent). MuJoCo's planes are fractions of the extent (default `znear` 0.01): 1.47 m in the 100 m worlds
  (extent 146.8 m), 1.57 m in the 110 m hurdles' (156.8 m), while the ground at the bottom row of the head camera
  (1.22 m high, 0.35 rad + the torso's lean down, 58 degree field of view) lies 1.41 m ahead: the lowest rows showed
  the sky instead of the track (the 110 m hurdles: about 20 rows, with a hurdle's feet in them), and anything nearer
  than 1.5 m (a hurdle, a runner in the next lane) vanished. Measured on the players' own renderer
  (`renderers/mujoco`, the players' scene) with the old and the new plane: 3.4 % of the 100 m picture and 8.2 % of
  the 110 m hurdles' changed; after the change nothing in front of the camera is cut.
- **The references hold** (the same harness before / after, seeds 1-20): high level 100 m in-process (`core/local.py`,
  images rendered) 20/20 finished before and after, best of the meeting 27.13-27.34 s before, 27.10-27.55 s after;
  low level 110 m hurdles with the service's timing (the B9 test's loop) 20/20 before (46.59-47.62 s) and 20/20
  after (46.55-47.62 s), no plan refused; the low level's evaluation (`tools/skill_eval.py athletics ... --record`,
  `lowlevel/reference_results.json`, the competition test's camera lane keeping): our reference API test 51/54 (as
  athletics-6), competition test 4/4, best 34.652 s (was 34.634 s); the platform 54/54, 4/4, best 34.630 s (was
  34.673 s); the boundary 0/54, 0/4. The goldens replay unchanged (the camera does not enter the physics).

### Revision athletics-7 (2026-10-15): hurdles 0.08 m high, the low level's 110 m hurdles reference

- **Hurdle height 0.08 m** (owner's decision 2026-10-15; was 0.20 m, which no controller of ours cleared: D3). The
  bar's face is half the height (0.04 m, at most 0.07 m as before); the toppling force at the bar's centre stays
  17.4 N (`track.TOPPLE_N`): the feet's counterweights scale with the height (0.39 kg each, were 1.00 kg;
  `track.toppling_force()`). 0.05 m was the other candidate; at 0.08 m our policy still knocks most hurdles down
  (7-10 of 10 per race), which the rules allow (TR 22.7, D8).
- **Low level, 110 m hurdles: the built-in `Reference` races** (it was a placeholder that withdrew after the gun). Our
  hurdle skill `lowlevel/reference_110mh` is the 100 m reference skill's `run.py` with a policy trained further over
  the match's hinged hurdles in the race's lane (development notes, hurdle_train/: checkpoint h8 @ 120.4 M steps,
  hurdle heights 0.02-0.12 m; since 2026-10-16 the retrained h11, below); its observation's last two numbers (BAR) are the distance from the pelvis to the next
  standing hurdle (clipped to [-1, 3] m, a knocked one skipped) and the hurdles' height. The `Reference` runs it at
  2.5 m/s with the 100 m lane keeping and estimates BAR from what a player has (`builtin_players.HurdleSight`): the
  head camera, the torso IMU, the race clock, its own command, /spec and its `hurdle_down` events, no position.
  Odometry integrates the forward command (ramped as the skill ramps it) plus a speed correction; every camera image
  (every third plan over HTTP) projects the white pixels inside the own lane through the camera model (as the lane
  keeping: torso IMU x the fixed mount, the camera's height from the lane lines' known spacing) onto the plane of the
  bar's face, and their median distance near the predicted next hurdle fixes the place (unless it jumps away from the
  odometry: an arm, a half-visible bar; the bar leaves the image about 1.2 m before the hurdle, and from 1.3 m on the
  odometry alone). Both skills are packed into `reference_player.py` (float32 weights, 2.7 MB).
- **Measured** (2026-10-15; the `Reference`'s own HTTP race loop `race_live`, unchanged, in-process through a client
  with the service's timing, `tests/test_athletics.py ServiceTimed`: a plan every 20 ms, each taking effect at the step
  of the state it was computed from, as the live service's log shows, the camera every third plan; seeds 1-8, one race
  each; seeds 1 and 8, 2 and 6 draw the same gun): **vx 2.5: 7/8 finished (seeds 1-4: 4/4), 44.40-45.42 s, 7-10
  hurdles knocked down** (seed 7 fell at 72 m); vx 3.0: 0/8 (falls at 17-34 m). With the plans one control step late
  (the low level's evaluator's timing): 8/8 at 2.5 (45.06-46.29 s), 1/8 at 3.0. So the reference runs at 2.5 m/s.
  The estimate against the truth over the finished races at 2.5, service timing (4239 plans with the true distance in
  [-1, 3) m): **mean error 0.042 m, 95th percentile 0.13 m, max 0.49 m**; within 1.3 m of a hurdle (odometry only)
  mean 0.060 m, max 0.49 m; the camera fixes themselves (790 within 3 m) mean 0.022 m, max 0.23 m; 4 plans aimed at
  another hurdle than the truth (a `hurdle_down` event seen one state later). One step late: mean 0.039 m, p95 0.12 m,
  max 0.22 m. With the true distance instead (the upper bound, plans one step late): 8/8 at 2.5 (45.5-46.1 s), 2/8
  at 3.0. The B9 test `test_b9_low_level_reference_runs_110m_hurdles` plays seed 1 with the service's timing. In-process
  (`core/local.py`, an act every 5 control steps) the gait is too stale, as in the 100 m: seed 1, six races, 25-63 m,
  no finish.
- **The hurdle skill retrained for reliability (2026-10-16, h11; no change to the game: revision stays athletics-7).**
  The 2026-10-15 skill (h8) fell or left its lane now and then shortly after a hurdle; the cause found in the match:
  the library G1's foot strike box (`<side>_foot_strike`, 0.21 x 0.08 x 0.044 m, what a hurdle touches) is much
  taller than the training model's sole plate (0.016 m), so a toe that skimmed the bar in training caught it, and a
  toe under the bar's face wedged the foot (seed 12 at 69 m: the foot held 0.6 s, the robot turned and fell out of
  the lane). Retrained from h8 (hurdle_train/ h10.sh, 152.5 M steps on the GPU, about 70 min): the strike boxes on
  the training model's feet (touching the bar only), a random push after each hurdle event (touch, knock, pass:
  probability 0.5, 0.1-0.6 m/s, within 0.8 s), the BAR distance with the camera estimate's errors (a bias per hurdle
  N(0.04, 0.05) m, a drift within 1.3 m of it, glitches of up to 0.5 m), the PD gains (x 0.85-1.15) and joint damping
  (x 0.7-1.3) randomised, heights 0.05-0.11 m, speeds 1.4-3.25 m/s. Measured as above (the service's timing,
  in-process, the camera estimate), h8 -> h11:

  | vx | seeds | h8 finished | h11 finished | h11 time (s) | h11 hurdles down |
  |---|---|---|---|---|---|
  | 2.5 | 1-20 | 19/20 (44.35-45.02 s) | **20/20** | 46.37-47.37 | 7-10 (mean 7.8) |
  | 2.5 | 21-40 | 16/20 | **20/20** | 46.44-47.39 | 7-10 |
  | 2.75 | 1-20 | 10/20 | **20/20** | 43.29-43.68 | 1-9 (mean 5.2) |
  | 2.75 | 21-40 | 6/20 | **18/20** | 43.28-43.68 | 2-9 |
  | 3.0 | 1-20 | 2/20 | **14/20** | 41.98-42.46 | 5-8 |

  With the plans one control step late (the evaluator's timing, seeds 1-20): 2.5 h8 19/20, h11 18/20 (seeds 10 and
  19, one gun draw, fell at the first hurdle); 3.0 h8 0/20, h11 14/20. The new skill is slower at the same command
  (46.8 s against 44.7 s at 2.5) and knocks as many hurdles; the `Reference` keeps vx 2.5. The B9 test (seed 1)
  finishes; live over HTTP see Measurements.
- **High level, 110 m hurdles: still none.** The platform's run there would have to be this policy with the camera
  estimate inside the world (a head-camera render every 60 ms in the platform's loop), at 2.5 m/s only (3/8 at 3.0):
  the high-level player's main decision, the speed, would be gone, and the running policy of the 100 m (4 m/s) does
  not clear hurdles. Left for a later revision (a separate task and its live run).
- The 100 m is unchanged (its world, players and goldens replay identically); the 110 m hurdles golden was re-recorded.

### The continuous score and the reaction delay (core 0.2.14, 0.2.18; 2026-10-16, no change to the game)

- **`[score]` `performance`** (`plugin.py continuous_score`): the race distance divided by the best valid time of the
  meeting, in m/s (100 m in 27.093 s: 3.691), 0 without a valid finish and for a side that forfeits. Higher is
  better, as the time limit's success line; in a duel it follows the best time, which the race wins usually but not
  always agree with. The long jump (#111) uses the same name for its best mark in metres.
- **`[timing] reaction_delay_steps = 0`** (removed in athletics-9: core 0.5.0 has no declared reaction delay; an act takes effect at the next control step): measured through the service at x20 (tools/live.py, final.json
  `reaction`): the low-level 110 m hurdles oracle's 13184 acts took effect 0 control steps after the state they
  answered in 99.7 % (max 2), the high-level Reference's 452 acts (the same player, 100m-race on athletics-heats) all
  at 0. A step is 200 ms of wall time, so a program answers within the step it saw; D = 0 is also what an undeclared
  sport had, so nothing in a match changes (the goldens replay identically) and stage 1 no longer warns.
- The screening report is `the internal screening notes`.

### Revision athletics-6 (2026-10-10): the library G1 g1-4

After merging main: the robot library's G1 (g1-4) carries its own self-collision (bodies/unitree_g1 [self_collision]:
arms x torso, legs x legs, shin x foot; 476 pairs, collision geoms named `<body>_sc<i>`), which replaces this sport's
own left-right leg pairs (D10 updated). The low-level toolkit (2.1.0) ships the regenerated `seat/g1_robot.xml`; the
goldens, the API-test cases (`make-cases`: 54 hidden, 26 public; 43 hidden kept) and the evaluation rows were
re-recorded: platform 54/54, competition 4/4; our reference 51/54 (0.94), 4/4; boundary 0/54, 0/4.

### Real time, races and limits (revision athletics-5; owner's decisions 2026-10-10)

- **Slowdown 20** ([timing] slowdown, was 10). A low-level player's gait is a closed loop over HTTP: at slowdown 20 its
  observe + act loop (about 200 ms of wall time) sees a fresh observation every 1-2 control steps, at 10 every 1-3.
  The platform's running policy driven as a live low-level player (camera lane keeping, 4 m/s) finished 3/3 races at
  slowdown 20 (27.15-27.18 s) and 1/3 at 10 (2026-10-09).
- **Reviews of 300 s** ([timing] ready_timeout_s, was 1800), as in the other real-time sports.
- **Race time limits 120 s (100 m) and 150 s (110 m hurdles)** (were 240 / 300 s): at slowdown 20 a race at the limit
  takes 40-50 minutes of wall time; the running policy runs the 100 m in about 27 s.
- **Three attempts alone, the mean time counts** (athletics-9, 2026-10-31: the competition format's single-player
  event, the internal screening notes §8.2): the result is the mean time of the three races, an attempt without a valid
  finish (DNF within the time limit, DQ, false start, withdrawn, not run) counting the race's time limit (120 s / 150
  s), the worst result (owner 2026-10-31), so the mean is always finite; the score is the distance / the mean time
  (m/s; since athletics-12 a meeting without any valid finish scores its mean distance covered / the time limit); equal means go to the better best attempt, then the second-best (count-back), then a seeded lot. The
  Reference runs every attempt (it withdrew once it had a valid time while the best time counted). Before: **four races alone** (race 1 to race 4, the best valid
  time counted; athletics-8, 2026-10-28; six from athletics-5, three before): each race is followed by a review in which the player may change, test and restart its program.
  **The duel keeps three races** (heat, semi-final, final; the first to win two): the duel is decided by race wins,
  not by one best attempt.
- **Time bounds** (sport.toml [termination], athletics-8): a race lasts at most 124.2 s (100 m) or 154.2 s (110 m
  hurdles) of world time (the gun at most 4.2 s after "on your marks", then the time limit), so the slowest legal
  session (an idle seat: every race to its limit, every 300 s review window in full, the 1800 s start limit, x20) is
  12944 s (100 m), 15344 s (110 m hurdles), 10158 s (100 m duel) and 11958 s (110 m hurdles duel). The Runner's safety
  cap is ceil(1.05 x that) and each task's agent time limit at least 1.15 x that (15000, 17700, 11700, 13800 s;
  tools/wallcap.py checks both). With six races alone that worst case was 18516 s / 22116 s, above the 14400 s cap and
  the 5 h agent limit: a model that joined and never moved (GPT-6 Luna, a cluster run, 2026-10-28) had its meeting voided at
  the cap after five races. Four races keep the time limits (and so every finish a model has made: SOL's 110.6 s
  in race 3) and fit the cap with margin.
- **The low level's evaluation keeps real-time timing** (`lowlevel/evaluator.py`): a call every 20 ms, each given the
  observation of the control step before its plan takes effect (the server's next-step effect). A skill must therefore
  continue its plan from the last plan it sent, not from the observed `q_target` (the platform's run does so). The
  competition test's reference strategy runs at 3.0 m/s (4/4 races for the platform under this timing; 2/4 at 3.5 and
  4.0).
- Evidence (Codex gpt-6-astra, ChatGPT subscription, six-race test copies, 2026-10-09): the 100 m high level finished
  at slowdown 20 (best 27.40 s, improving race by race from a lane departure through 34.27, 30.05 and 27.74 s) and at
  slowdown 1 (27.31 s); the 100 m low level finished once at slowdown 20 (94.62 s, its own evolved periodic gait with
  IMU feedback) and never at slowdown 1 (8.7 m at best: 20 requests/s and the next-step effect make a 50 Hz loop
  impossible); no run cleared the first hurdle at either level.

### The high level's joint-plan takeover (revision athletics-4; owner's decision 2026-10-09)

At the high level the player may also send the low level's `plan` (the same validation, the same arbiter checks:
ranges, speed limits, continuity from `robot.q_target`, gains clipped at the stability bound; at most one of the player's plans per 20 ms, kept
apart from the running policy's own 20 ms plans). The planned groups leave the running policy (it keeps stepping and
drives the rest). A taken group goes back to the policy when the plan's rows have run out (at the policy's next
20 ms step, from the plan's last targets) or at once with the next `run`. `robot.control` shows who drives each group
(`run`, `player`, `stand`); the world logs `takeover` / `handback` events. This makes the high level "a bit lower
level": running stays the platform's skill, while a start posture or a hurdle step can be the player's own
engineering. The 110 m hurdles still has no high level: it needs a reference hurdle clearance first (stage 5).

### The low level's deliverable and its evaluation (§6.3.7, rule 10; framework/skilleval/)

The match runs as usual (the player's own plans). After the match `tools/skill_eval.py athletics SKILL_DIR OUT` runs
the player's final `/app/output/skill/run.py` (`run(vx, vy, wz, *, state, spec)` -> a plan or None, every 20 ms; a
fresh process per request) in the isolated evaluation container:

- **API test** (`lowlevel/cases/`: requests from our reference player's own races, hidden / public by id hash; the
  public ones are the seat's `/opt/robot/practice.jsonl`): from a standing start the request is held for 8 s; from 3 s
  on, the mean forward speed within 0.15 m/s + 15 %, the sideways speed within 0.10 m/s, the turn rate within
  0.15 rad/s + 30 %, no fall, no refused plan.
- **Competition test**: our fixed high-level `Reference` (camera + IMU lane keeping, at 3.0 m/s here) drives the
  skill's `run` in a 100 m race (seeds 1-4).

Rows (`lowlevel/reference_results.json`): **platform** (our running policy through the plan interface), **boundary**
(`lowlevel/boundary`: never plans, the robot stands), **reference** (`lowlevel/reference`: open, below).

| File | Part of contract ② | What it is |
|---|---|---|
| `sport.toml` | declarations | rule book and deviations D1-D10, formats, `[modes]` / `[modes.high]` / `[modes.low]`, `[body]`, `[seat.low]`, timing (slowdown, reaction delay), observation, constants, `[score]`, tiebreaks, exploits E1-E11, players, fairness, tasks |
| `plugin.py` | world, actions, referee, observation | `AthleticsMatch` around `track.World`; `PlanLayer` (low: `plan`, `withdraw`), `RunLayer` (high: `run`, `withdraw`; its schema = the skill API's request) |
| `skill_api.py` | skill API | the `run` contract (skilleval `SkillContract`) |
| `run_policy.py`, `policy/` | high level | the running policy in numpy (shared by the world and the platform row) and its weights, licence, notice |
| `track.py` | world | the track, the hinged hurdles, one library G1 per lane (mount, rig, arbiter, the run skill), the referee |
| `seat/` | low level's toolkit | `toolkit.toml` (manifest, sha256-checked), `g1_robot.xml` (`python3 track.py seat`), licence; meshes from `bodies/unitree_g1/meshes`; the GPU training kit's twin `g1_twin.xml` + `g1_chain.json` and the track world `lib/track_gpu.py`, `lib/track_twin_model.py`, `track_twin.json` (`python3 seat/make_twin.py`; `track_parity.py`; `tests/test_gpu_kit.py`) |
| `lowlevel/` | evaluation | `evaluator.py` (skilleval hooks, `make-cases`), `cases/`, `boundary/`, `reference/`; `reference_110mh/` (the hurdle skill of the built-in `Reference`, not evaluated) |
| `builtin_players.py` | built-in players | `Reference` (high: camera + IMU lane keeping at 4 m/s; low, 100 m: the same lane keeping drives the reference skill `lowlevel/reference`; low, 110 m hurdles: the hurdle skill `lowlevel/reference_110mh` at 2.5 m/s, the next hurdle's distance from the camera, `HurdleSight`), `Stand`, `Random` |
| `reference_player.py` | the tasks' oracle | `builtin_players.py` with the reference skills packed in (`python3 builtin_players.py pack`; generated, checked by a test): the one file `tools/generate.py` copies into `solution/` |
| `grade.py`, `tests/` | reward fields, exploit list | `evaluate(final)`; one test per `[[exploits]]` entry and the B9 test (`test_b9_feasible_within_the_real_limits`: the 100 m high level and the 110 m hurdles low level) |

## Status and open items

- **Low-level reference solution (rule 4): done (2026-10-10).** `lowlevel/reference/` is a running policy we trained
  ourselves from the toolkit's robot model (MuJoCo Playground, brax PPO; `run.py` documents it), exported to numpy:
  API test 50/52 (0.96), competition test 4/4 (best 34.63 s); 51/54 (0.94) on athletics-6's cases.
- **Low-level built-in `Reference` (100 m): drives that skill (2026-10-10).** The high level's lane keeping decides
  `run(3.0, 0, wz)` from the head camera and the IMUs; the skill turns the latest command into a plan every 20 ms of
  game time (`builtin_players.py`). Over HTTP (the `-lowlevel` tasks' oracle, `solution/reference_player.py`) it runs
  each race in its own loop: act (the plan takes effect at the next control step), wait one step (the reply is that
  step's state), act again, so every plan comes from the state one step before its effect, as in the competition
  test; every third plan an observation with the head camera between the act and the next step (the lane keeping,
  every 60 ms). `core/client.py`'s own loop acts every 50 ms of game time at best, too slow for a joint-level gait.
  The skill reaches the oracle packed into `reference_player.py`, because `tools/generate.py` copies only the
  `reference_class` module into `solution/` (sport-local; no shared tool changed). **In-process it does not race:**
  `core/local.py` gives a built-in player an act every 5 control steps (all its callers: generic tests, fairness,
  golden records), so each act sends 5 rows from 3 calls of the skill on one observation (the later calls' joint
  positions extrapolated by their speeds), and with observations up to 40 ms stale the gait drifts out of its lane
  within 3-30 m (DQ, seed 1, at 3.0 m/s; 3-5 m without the extrapolation, also with the steering off). A plan every
  2 steps in-process needs the core to act a player more often (a per-player act interval in `core/local.py`, a
  core PR of its own); with an act every 2 steps (`local.play(..., every=2)`) the same code finished in 34.675 s.
- **110 m hurdles low level: done (athletics-7, 2026-10-15).** The built-in `Reference` drives our hurdle skill
  (`lowlevel/reference_110mh`) at 2.5 m/s from the camera (`HurdleSight`): since the retrained skill (h11,
  2026-10-16) 40/40 races finished (46.4-47.4 s) with the service's timing, 38/40 at 2.75, 14/20 at 3.0 (above; h8:
  35/40, 16/40, 2/20); live over HTTP (the task's oracle) finished, success 1 (Measurements).
- **110 m hurdles high level: none.** The platform's running policy (4 m/s) does not clear hurdles (at 0.20 m it hit
  the first and fell); the hurdle policy holds only 2.5 m/s and would need the camera estimate inside the platform
  (above, athletics-7). The world is the same in both modes.
- **Framework doc**: §6.3.3 still lists sprint and hurdles as low level only; this sport offers the high level for
  the 100 m (owner's decision 2026-10-08/09; docs PR #57).
- **Review time**: 300 s since athletics-5 (owner 2026-10-10; it was 1800 s in athletics-4 after two low-level model
  players forfeited at 600 s while developing a gait). Four races give a low-level player four reviews to revise its gait (six until athletics-8).
- **The event as a format**: no task parameters reach the match, so the event is the format name (`100m`, `110mh`,
  `*-duel`; hyphen, not underscore: tools/live.py finds the sport as `family.rsplit("_", 1)[0]`).

## Measurements (2026-10-09/10, eai-olympiad:0.1.0, mujoco 3.3.7)

- Low-level built-in `Reference`, 110 m hurdles at 0.08 m, the retrained skill (h11), over HTTP (`tools/live.py`,
  the same task, the oracle, slowdown 20, seed 1, 2026-10-16): race 1 **finished in 46.802 s** with 10 hurdles knocked
  down, 2340 plans, none rejected, each from the state of its own effect step but one; then it withdrew from races
  2-6 (a valid time banked); **success 1**. The `nop` player: success 0.
- The same with the first skill (h8; `tools/live.py` on the generated
  `athletics-110mh-engineer-standard`, the oracle, slowdown 20, seed 1, athletics-7, 2026-10-15):
  six races, **4/6 finished (44.912, 44.376, 44.777, 45.012 s), success 1**, best 44.376 s; races 2 and 3 fell (at
  100.5 and 72.9 m, down for 10 s); 7-8 hurdles knocked down per finished race; every plan accepted (0 rejected), 2
  control steps between plans (3-4 for up to 6 %), each plan from the state of its own effect step. The `nop` player:
  success 0.

- Low-level built-in `Reference` over HTTP (`tools/live.py`, the generated `-lowlevel` tasks' oracle, slowdown 20,
  seed 1, 2026-10-10). athletics-6: `100m` six races 6/6 finished, 34.690-34.778 s (success 1); `100m-duel` (oracle on
  both seats) 2 races, all four robots finished, 34.669-34.738 s (success 1). athletics-5: `100m` 5/6 (34.727-34.814
  s; race 6 left its lane at 4.9 m), duel 2 races 4/4 (34.702-34.754 s). Every plan accepted (0 rejected); 2 control
  steps between plans, 3 for 0-4 % of them (more in later races and with other jobs on the machine), each plan
  computed from the state of its own effect step's start (the wait's reply). The `nop` player: success 0. At 4.0 m/s
  the live oracle left its lane in 3/3 races (27-30 m), so the low level runs at 3.0. The competition-test timing
  (`lowlevel/evaluator.py`, seeds 1-4) with the same Reference: 4/4 at 3.0 (34.63-34.73 s), 3.5 (31.17-31.36 s) and
  4.0 (30.57-30.64 s, athletics-5). In-process (`core/local.py`, seeds 1-3 x six races, 3.0 m/s): 0/18, every race a
  lane DQ at 4.9-17 m (seed 7: 1/6 finished).

- The `Reference` estimates its lane from the lane lines projected onto the ground (head camera model, torso IMU, the
  fixed 0.35 rad head pitch, the lines' known 1.22 m spacing; the offset tracked from the centred start, the far rows
  when the arms hide the near ones) and steers to the lane centre 1.5 m ahead with the torso's (the camera's) heading,
  an integral term on the offset and, above 3 m/s, damping of the offset's rate; the same method in the high level and
  the competition test (2026-10-10). High level (no lag, vx 4.0), seeds 1-7 x six races: 42/42 finished, best of six
  27.05-27.16 s (before, with the pelvis heading: 38/42, 27.05-27.09 s). Competition test (plans one step late),
  seeds 1-4: platform 4/4 at 3.0 and 4.0 m/s (about 86 % per race over vx 3.9-4.1), our reference skill 4/4.
  The lines' image bearing (the previous competition-test method) fails with our skill: its torso twists about
  +-0.45 rad each stride, and the image centre column falls on the next lane's line.
- Low-level evaluation with real-time timing (athletics-5, 2026-10-10): 80 cases (52 hidden, 28 public; 20 each at
  1, 2, 3, 4 m/s). Platform row: API test 52/52, competition test 4/4 (vx 3.0, best 34.67 s); our reference: 50/52
  (two drift or turn-rate misses at 3-4 m/s), 4/4 (best 34.63 s); boundary row: 0/52, 0/4. The platform's run had to
  continue each plan from the last row it sent: planned from the observed (one step old) q_target, its plans failed
  the continuity check and the robot fell even at 1 m/s. Our policy's training (hurdle_train/): the first runs topped
  out near 3.1 m/s whatever the command; a tighter speed tracking with commands to 4.5 m/s made it stand still at high
  commands; a bonus on the forward speed up to the command (commands to 4.25) brought it to about 3.5 m/s at 4.

- One control step (10 ms, one robot on the arbiter): about 0.84 ms.
- The running policy on this G1 with the motor curves, heading held: 100 m in 34.48 s (vx 3.0), 30.22 s (3.5),
  27.14 s (4.0), no fall, within 0.41 m of the lane centre; at 5.1 it falls within about 5 s (peak 4.55 m/s).
- High-level `Reference` (camera + IMU), seeds 1-3 x three races (athletics-4): 9/9 finished, 27.01-27.12 s, reaction
  0.31-0.32 s.
- The previous high level (Unitree's walking policy, revision athletics-2): Codex gpt-6-astra 157.4 s (success 1),
  our reference 159.0 s.
- A hurdle tips over at about 17 N at the bar's centre (designed: 17.4 N; athletics-7, 0.08 m: a steady push at the bar's top centre tips it between 17.2 and 17.6 N).
