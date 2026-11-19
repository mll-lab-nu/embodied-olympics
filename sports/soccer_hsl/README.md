# soccer_hsl

The sport of its own since 2026-10-18 (sports/soccer stays the 2 v 2 sport soccer-2v2-11 with the overhead and
joint-level tasks). Robot soccer **3 v 3 under the RoboCup Humanoid Soccer League (HSL) Rule Book 2026 v1.1.1** (tag `rules-2026-v1.1.1`,
commit 06c44d4, 2026-06-29; GameController message version 20) on the v0.2 framework (CONTRIBUTING.md "Legacy sports", docs/ARCHITECTURE.md §2
stage 4). Revision **soccer-rc-1** (2026-10-17, user decision "the next version follows RoboCup completely"; spec and
HSL quotes: internal design notes, reader doc `socrc`). Since world soccer-rc-9 (sport
revision soccer-rc-9, below) six full Booster T1 robots (23 joints; or the T2) on our learned skill layer, robot 1 of
each team the goalkeeper, one white FIFA size 5 ball, the HSL M-Field (14 x 9 m,
a 1 m border strip, no boards), the GameController's ready / set / playing states, two halves of 10 game minutes and
a penalty shoot-out when level, with the deviations D1-D15 of `sport.toml`. Up to soccer-rc-8 the robot, its limits,
the walking policy, the kicks, the motor model and the near-rigid foot-turf contact were those of **soccer-2v2-11**,
the frozen 2 v 2 predecessor (the sections from "Real-robot ball and kick" on describe that history; their numbers are
of those worlds). `SOCCER_TEAM_SIZE` still selects 2 (short-handed; HSL Law 3.2 sets a maximum) or 5 (Advanced) on the
same field; the tasks are 3 v 3. Four tasks:

| task | format | seats |
|---|---|---|
| `soccer_hsl-match-athlete-standard` | `match` | A (the three robots of team A) against the scripted team B of `coach.py` (levels 1-3, all official, default 1; L3 the strongest; soccer-rc-30, "Opponent levels" below) |
| `soccer_hsl-duel-athlete-standard` | `duel` (format A) | A (team A) against B (team B) |
| `soccer_hsl-team-athlete-standard` | `team` (format B, preview) | A1, A2, A3 (side A) against B1, B2, B3 (side B): one robot each, the team channel between teammates |
| `soccer_hsl-team_match-athlete-standard` | `team_match` (preview) | A1, A2, A3 (one robot each, side A) against the scripted team B |

`match_overhead` and `duel_overhead` are not in this revision (they stay on soccer-2v2-11, user decision 2026-10-17).

| File | Part of contract ② | What it is |
|---|---|---|
| `sport.toml` | declarations | rule book and deviations D1-D15, `[models]` (booster_t1_23dof, booster_t2), formats (`team` with `sides`; `team_match`, preview), `[team_channel]`, modes, timing, observation whitelist, rule constants, tiebreaks, exploits E1-E22, players, fairness, official configurations, tasks, capabilities |
| `plugin.py` | world, actions, referee, observation | `SoccerMatch` (MatchBase) around `soccer.World`; `RobotLayer` (Athlete: walk / stand / kick), `JointLayer` (Engineer: rows of every joint); `Soccer.scene()` (soccer_scene's MJCF + the body's meshes + the ball texture for the renderers); the game spec (`/spec`: pitch, states, restarts, penalties, the robot) |
| `soccer.py`, `soccer_scene.py`, `models/` | world (shared physics) | the world (the robots of the robot library through `bodies/vendor_body.py`: mount, JointPD), the skill layer, the referee and GameController; the scene, the soft nets and the head cameras; `models/ball_texture.png` (made by `models/make_ball_texture.py`) |
| `skills.py`, `rl/skills/<body>/` | world (shared physics) | the Athlete track's learned skills in NumPy float64 (loco, getup; the ball skills kick / receive / dribble plug into the kick slot), trained in mjlab on the same body entries (the trainers are kept outside the repository) |
| `coach.py` | the official fixed opponent (private_official) | the scripted coach split from soccer.py on 2026-10-21: the levels L1-L3 (`COACH_LEVELS`), `Coach`, `plan_robot`, the ready formations, the truth reference; the world imports it only for a scripted team, so the practice sandbox and the practice service build the world without it |
| `nat_gait.py`, `rl/scripted/<body>/` | the scripted teams' gait (shared_physics + learned / skill_code since soccer-rc-14; private_official before) | `NatGait` (the natural-gait walking policy, `loco_nat.npz`, T1 only) under `NatSwitch` (the kick and the first 2 s after a get-up on the body's Loco): the walking skill of L1-L3 and of the strong practice player's team in the practice service's world; the world imports it only for those teams; never in an Engineer seat's sandbox (weights isolation) |
| `practice_player/` | the practice player (its own container) | `team.py` `Practice`: the black-box practice team (high level), declared non-official in `[devworld.practice_player]`; mode tactic2 (default, soccer-rc-16: `tactic.py` with the league search's parameters `tactic2.json` on the gait `rl/scripted/<body>/loco_nat_pp2.npz`, PPTRAIN-HSL2 11-02), mode tactic (soccer-rc-15: `tactic.py` with the learned parameters `tactic.json`, PPTRAIN 11-02), mode strong (soccer-rc-14: `ref_plan.py`, the truth reference's plan as the camera references play it, a copy for the practice player, on its team's declared true state) or camera (`camera_team.py`, the camera-only team of before; scene `practice_player`); never in the sim, a seat or the practice sandbox |
| `../../bodies/booster_t1_23dof/`, `../../bodies/booster_t2/` | world (robot library) | the full vendor model entries (`bodies/__init__.py` MODELS, `sport.toml [models] bodies`): the official MJCF, limits, armature and motor curves with their sources; mounted and driven through `bodies/vendor_body.py` (the generator copies them into the sim) |
| `rl_joint.py`, `rl/joint/` | (disabled) | the joint-level RL opponent of soccer-rc-8 (a 12-joint lower-body gait; screening key `rlj`, was level 4 before the scripted L4): it cannot drive the full robots and is refused (10-27); level 4 was then the scripted L4 (coach.py), the official L3 since soccer-rc-30 |
| `skill_walk.py` | the Engineer oracle's (private_official) | `SkillWalk` / `SkillGetup`: the platform's walking and get-up skills as joint rows of every joint; the Engineer oracle (`JointReference`, its files through `[modes.low] oracle_files` into `solution/`) and the tests use it; no seat holds it or its weights (soccer-rc-9a) |
| `builtin_players.py` | built-in players | `Reference` (camera only), `Chase`, `StepReference`, `StepChase`, `Stand`, `Random` (the overhead players stay for soccer-2v2-11) |
| `grade.py` | reward fields | `evaluate(final)` -> the legacy reward keys (below) |
| `tests/test_soccer.py` | exploit list | one test per `[[exploits]]` entry |
| `golden/` | golden replays | recordings with the built-in players + `convert.py`; to be re-recorded on soccer-rc-9 once the learned kick lands |

Run: `PYTHON=python3.12 RO_GOLDEN_DATA=<store> tools/check soccer` (all stages; stage 5 needs `--harbor` at x10, see
below). Generate: `python3 tools/generate.py soccer_hsl` (publish = true: `tasks/soccer_hsl-*`).

## Opponent levels (soccer-rc-30, LEVELS-A 11-06: the unified level rule)

Every sport with a platform opponent has exactly three official levels L1 < L2 < L3, no warm-up level; a sport with
more drops one and keeps the hardest; L3 is never the practice player. soccer_hsl had four playable scripted levels
(1 a warm-up, 2 and 3 official, 4 the strongest), so the warm-up level 1 is dropped and the other three are renumbered.
The programs and parameters are unchanged (`coach.py` renumbers at the end of its level definitions; a renumbered level
plays bit for bit the match its former number played):

| level | was | what it is |
|---|---|---|
| L1 | L2 | reacts 3 s late, decides once a second, walks at most 0.65 m/s, loose kick line-up, shoots from within 3 m |
| L2 | L3 | both field robots go for the ball, 2 s, twice a second, 0.8 m/s, tighter line-up, 4 m |
| L3 | L4 | the tactical team (`coach.TacticalCoach`, screening key `4d`): L2's walking caps, 0.15 s reaction, a decision every step, time-to-ball striker, keeper on the ball-goal line, goal-side tackle, press, carry-or-shoot |
| (dropped) | L1 | the warm-up: 3 s, once a second, 0.45 m/s, the loosest line-up, 2.5 m |

The practice player (`[devworld.practice_player]`, mode tactic4) stays a separate, non-official tier (retest-only
platform level 21). The public match seeds are 101.. (L1), 202.. (L2), 303.. (L3). The hidden match cells the level
set needs are match/L1, match/L2, match/L3 (20 each); the registered match/L2 and match/L3 were drawn for the former
levels 2 and 3.

**Ladder** (fresh seeds never used before: 61201-61224, 61301-61324, 61101-61118; world level, `screen/ladder.py`,
both teams scripted on the camera observation model at the players' latency, 2 x 10 min, a cloud CPU VM / a lab
workstation; sides and kick-off alternated: the lower level is team A in every other game, kick-off A / B in pairs; share = wins / games with a Wilson 95 % interval, the
shoot-out deciding a level match; margin = regulation goals, bootstrap 95 % interval):

| pair (higher level first) | games | W-L | share (95 % CI) | goals | mean margin (95 % CI) |
|---|---|---|---|---|---|
| L2 v L1 (former 3 v 2) | 24 | 23-1 | 0.96 (0.80-0.99) | 95:27 | +2.83 (+2.12, +3.50) |
| L3 v L2 (former 4 v 3) | 24 | 24-0 | 1.00 (0.86-1.00) | 145:23 | +5.08 (+4.17, +5.92) |
| former 2 v former 1 (the dropped warm-up) | 18 | 9-9 | 0.50 (0.29-0.71) | 32:24 | +0.44 (-0.28, +1.22) |

The dropped warm-up level is indistinguishable from the former L2 (now L1), as the release step 1 found at x1, so dropping
it costs no step of the ladder.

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
lead ends a match), so it stays a separate, stronger tier. The reference games ran on an HPC cluster in portable float
mode, the rest on lab / cloud CPUs in native mode (each table row in one mode).

Earlier evidence (former numbering in the sources): at x1 through the platform seat the Engineer reference won 14/20
against the former L1, 28/40 against the former L2 (now L1), 6/20 against the former L3 (now L2) (release step 1,
11-01) and 0/20 (7:135) against the former L4 (now L3) (HSLL4 11-01). Model programs, frozen, replayed offline: the
prep-time Opus 2 h program won 3/4 against the former L3 (now L2) and 0/4 against the former L4 (now L3); 11-01 duel
programs against the former L4 (now L3) at kick-off: Opus 1 h -6.2 goals per match (5 seeds), Opus 2 h +5.2 (4),
Opus 4 h +3.6 (5), Astra 1 h -8.0 (1).

## Set plays nobody takes, returning robots, the handler's help (soccer-rc-25, HSLSTALL 11-04: "by the real rules")

The 11-03 model test (HT1103 M1) needed 240 s of added time: all four of its global game stucks were set plays nobody
took (two corner kicks, two kick-ins), and so were 11 of the 15 of the 11-02 / 11-03 model matches: the kicking team's
program did not go to the ball on the touchline or in the corner, the defenders kept out of the 1.5 m region, and 30 s
in the referee called global game stuck and dropped the ball on the centre mark.

- **No game stuck during a set play** (`World.in_set_play`): the HSL GameController autoreferee (a6cc98b,
  `check_game_stuck`) returns while `set_play` is not none and restarts both clocks; so here (a free kick before its
  ball is in play, a kick-off before its ball is in play, a penalty kick before the striker's touch).
- **Failed Free Kick** (HSL 2026 Law 13.4, game.tex 721-730): "If the attacking team fails to execute the free kick
  within the allotted 45 s, the free kick expires and play resumes normally. The defending team may play the ball
  immediately after the free kick expires. If the defending team plays the ball first ..., they may score a direct
  goal". At 45 s the world sends `ball_free` with `failed: true` and drops the free kick (`World.fk = None`: no
  indirect or own-goal restriction; the autoreferee: "A failed free kick lifts all restrictions"); the global count
  starts then. Exploit E36, `test_exploit_untaken_set_play_expires_ball_free`.
- **A robot back from a removal penalty during a free kick** (HT1103 M2 08:01: A1's penalty ended at its spot 0.55 m
  from the opponents' kick-in ball and it was removed again at once): it has `FK_LEAVE_S` (5 s) from its return to
  leave the avoidance region, as a robot inside it at the award has from the award (Law 12.5 Illegal Positioning: "A
  robot making a reasonable effort to return to the field of play following a standard penalty shall not be
  penalized for illegal position"; Law 13.3: robots in violation "must immediately make an effort to move away").
  `test_robot_back_from_a_penalty_gets_time_to_leave_the_free_kick_region`.
- **The handler's help** (11-04, option B; D10): a robot still lying at its penalty spot `HANDLER_ASSIST_S` (20 s)
  after its penalty time ran out is stood up there by its handler and serves `HANDLER_EXTRA_S` (30 s) more off the
  field, then re-enters (event `handler_assist`: `lying_s`, `overdue_s`, `extra_s`). The rulebook has the handlers
  remove and place penalized robots (Law 12.2) and expects robots to recover by themselves; it has no help for one
  that cannot, so this is our rule (up to soccer-rc-22 such a robot lay there until the half's end). A robot that
  gets up by itself returns at its time. `test_handler_stands_up_a_robot_lying_past_its_penalty`.
- Goldens re-recorded on this world (`expected.json` keeps the old values under `re_recorded`): `match-L1-s101` 5:0 k 70745 -> 1:2 (L1 wins) k 64850; `duel-ref-s1-A` 1:1 (A on the shoot-out) k 87057 -> 0:1 k 88700.

## The practice player from the continual league search (soccer-rc-16, PPTRAIN-HSL2 11-02, review doc pptrainhsl2)

The practice player's default mode is `tactic4` (soccer-rc-23, PPTRAIN-HSL3 11-04): `tactic3`'s plan and gait with line B's
champion of the continual league search (`practice_player/tactic4.json`: ball shielding, passes to a free team-mate,
the second robot goal-side, stepping back in contact; `tactic.py` parameters, all off by default); on 32 fresh seeds it
beats `tactic3` 26/32, +1.25 goals per match. Before it, the default mode was `tactic3` (soccer-rc-20, PPTRAIN-HSL3): `tactic2`'s plan and parameters without the
calm walk after a get-up (`practice_player/tactic3.json`) on its own GPU-trained gait `rl/scripted/<body>/loco_nat_pp3.npz`
(the nat gait's trainer, warm-started from tactic2's gait, mild shoves and fine tracking); on 72 fresh seeds it beats
`tactic2` 50/72, +1.17 goals per match. Mode `tactic2` (soccer-rc-18): `tactic`'s plan (below) with the parameters of a continual league
search (`practice_player/tactic2.json`) on its own practice-world gait (`rl/scripted/<body>/loco_nat_pp2.npz`,
`plugin.PRACTICE_GAIT`; the world gives it, `World.use_nat_gait(team, "own@pp2")`). The gait is the nat gait's PPO
trainer (the naturalness terms kept) warm-started from `loco_nat.npz` and trained against large random
pushes; in matches its team falls about a third as often (5-7 vs 12-18 per match). New plan parameters (all off in
`tactic`): repulsion from team-mates (`mate_rep`; a third of the falls were two team-mates running into each other),
yielding the ball to the team-mate nearer it (`yield_m`), a calm walk for a few seconds after a get-up (`calm_s`), no
charging into opponents (`no_charge`), and the kick line-up tolerances. The search (kit `pptrain_soccer_hsl_1103_data/kit/loop`)
is a cross-entropy search over the plan's parameters and the gait, each member playing a league (strong, L4, the
current champion, earlier champions) in the official world; a challenger replaces the champion only when it wins head
to head on fresh seeds (95 % interval of the goal difference above 0). On 20 fresh seeds (a Xeon cluster node, 2 x 300 s) tactic2
beats tactic 12 / 20 (+0.50 a match, not significant) and 9 / 10 at full length (+2.80), strong 19 / 20, L4 19 / 20,
L1-L3 and the truth reference 20 / 20. `scene practice_player` keeps tactic, strong, loco and camera selectable.

## The practice player learned in the official world (soccer-rc-15, PPTRAIN 11-02, review doc pptrainsoccerhsl)

The practice player's default mode is `tactic` (`practice_player/tactic.py`, parameters `tactic.json`). It is the
strong mode's plan (soccer-rc-14: the truth reference's plan on the declared true state, the nat gait) with team play
added, each part a switch or a number: carrying the ball (walking it toward the goal while no opponent stands in the
lane ahead and the goal is farther than about 2.7 m; the in-walk kick near the goal or when blocked), chasing where the
ball will be in about 0.5 s (the true ball velocity), the goalkeeper's rush on a carrier near its goal, a slight
repulsion from opponents, and the walking caps of the nat gait (forward 0.97 m/s, sideways 0.45 m/s). The switches
and numbers were learned from matches in the official world (in process, 2 x 300 s): a first round of 12 hand-made
variants against the strong mode, L4 and L3 (360 matches), then two generations of a cross-entropy search over 23
parameters (24 members x 36-40 matches each, a league of the strong mode, L4 and earlier tactic candidates);
`tactic.json` is the mean of the six best members of the second generation. Evaluated on 20 fresh seeds (a Xeon cluster node):
tactic beats strong 17 / 20 (54:12), L4 17 / 20 (58:15; strong vs L4 6 / 20, 14:39), L1-L3 and the truth reference in
every match; full length vs strong 10 / 10 (63:6). Carrying is the largest single gain; faster walking alone loses (more falls). `scene practice_player`
keeps strong, loco and camera selectable. It reads no official module (test_practice_player_tactic_mode).

## Get-up, pushing and reviews (soccer-rc-13, 2026-11-02, review docs exploitsoccerhsl, hslview, hslfix)

The exploit hunt (internal design notes) found that not getting up cost little (a
removed robot was stood up: at most 20 s + one removal per fall, 0.55 goals vs L2) and that going limp when an opponent
walked into you got the opponent removed for pushing (+1.65 goals vs L2). World soccer-rc-13:

- **A robot removed while fallen lies at its penalty spot** (`soccer.LYING_BENCH`, `World._lay_at_bench`,
  `_lying_step`): any removal while the robot is down (incapable, or another removal) puts it at its penalty spot in
  one standard pose, on its back with its body along the touchline (trunk on the spot, the whole robot outside the
  field), nobody holding it. It may get up there (the rulebook lets a penalized robot stand up or sit down): the
  Athlete's skill layer runs its get-up; the Engineer's rows act on it (`why_not` accepts them; the state shows
  `penalized.lying`). Once it has stood 1 s it is held standing at the spot; its penalty ends only once it stands
  (lying, the penalty runs on past its time; the fall rules' timers do not run there). A half's end and the
  shoot-out's set-up clear it like every penalty. Robots removed standing are stood up as before.
- **Penalty spots 1.6 m apart** (`BENCH_SPACING_M`; 0.8 m before): a lying T1 is about 1.2 m long and a prone
  get-up moves sideways into a neighbour (9/40 next to a lying one at 0.8 m, 39/39 at 1.6 m). Three spots at
  x = -5.0, -3.4, -1.8 (team frame), still in the own half.
- **One get-up attempt across quick rise-and-fall cycles** (`ATTEMPT_MERGE_S` = 2 s): a sink-back fails the attempt
  only when the trunk has not risen again within 2 s (up to soccer-rc-12 a thrashing robot logged an attempt about
  every second; failing three times quickly got a robot removed, and stood up, sooner).
- **A fallen robot against the goal is not leaving the field** (game.tex 563: robots that walk into the goal); the fall
  rules apply to it. Off the carpet stays a removal.
- **A pushed-over call needs force** (`PUSH_IMPULSE_NS` = 60 N s, `World.contact_impulse`): the contact between the
  two robots must have carried at least 60 N s (normal force at each control step's end x 20 ms) in the last 0.5 s.
  It removes the dive's gain and also about two thirds of the genuine pushed-over calls (whose contact is often small).
- **No review after a dropped ball** (`plugin.NO_REVIEW_STOPS`): a global game stuck (or a ball over the boards in
  2 v 2) restarts at once, like the shoot-out's kicks; goals, half time and full time keep their reviews, the review
  lengths are unchanged. One side alone could produce a dropped ball (keep off the ball 30 s) and get 120 s of frozen
  development time each.
- **Core 0.5.18**: an act batch's act that the action layer refuses (a joint target out of the schema's +-3.3 rad:
  400; a penalized robot: 409) is refused alone, the batch's other robots' acts take effect (model match H4: one
  out-of-range value refused the whole batch, 1435 refused acts, the team without new commands for 64.5 s). The
  documented interface keeps refusing values beyond +-3.3 rad (`/spec` schema; within it, rows are clipped to the
  joint ranges), so refusing that robot's act is what the interface says; clipping would have changed it.
- Not changed: simulation (diving) has no caution yet (decision: measure first; the detection study is in review doc
  hslfix).

## The head moves (soccer-rc-11, 2026-10-31, review doc headlook)

Real HSL robots move their heads all the time; up to soccer-rc-10 the Athlete track's skill layer held the head at
(yaw 0, pitch 0.30 rad) and the camera could not see a ball near the feet.

- **Command** (`plugin.SCHEMA`): `look` {yaw, pitch (rad; one alone keeps the other), or at [x, y] (m, the robot's
  frame now; then a fixed field point at the ball centre's height that the head keeps at the image centre), speed
  (rad/s)}; `{"type": "look"}` alone returns to the hold. Only the head moves; the body's command goes on. Every body
  command (walk, stand, kick, receive, dribble) takes `head` [yaw, pitch] too, since a batch carries one act per robot.
- **Limits**: the model's joint ranges (T1 yaw +-1.309, pitch -0.35 .. 0.96; T2 yaw +-1.10, pitch -0.314 .. 0.401),
  the head motor's speed limit as the top speed (T1 DM4310 41.89 rad/s, T2 B4522-35 18.5 rad/s), its torque limit and
  curve in the motor model.
- **Holding the head** (`soccer.World._head_targets`): the PD target is the goal plus the head's gravity and bias
  torque over kp. The platform PD's soft head gains (T1 kp 1.14 N m/rad from the armature) let the T1's head sag from
  the 0.30 target to about 0.64 rad up to soccer-rc-10, so cam_to_trunk was 19 degrees off the real camera.
- **The learned skills** (walking, kick, receive, dribble) read the head joints at the angles they were trained with
  (`soccer_scene.BODY_WORLD` skill_head_obs: T1 (0, 0.64), T2 (0, 0.325); zero speed): the policy saw the sagging head
  in training; read at 0.30 the T1's walking falls within seconds, read as it moves 19-20 of 20 two-minute runs fall.
  With the trained reading, `screen/head_walk.py` finds no measurable change in falls or walking error for any head
  pattern (review doc headlook).
- **Observation**: every robot's state has `head` {yaw, pitch, goal, look, cam_to_trunk at those angles}; game spec
  `camera.head_chain` gives cam_to_trunk for any angles; the Engineer spec's cam_to_trunk is at (0, 0).
- **Scripted levels** L1-L3 (nat gait) keep their own head (their camera model needs none).
- **Camera references** (`builtin_players.Reference`, `JointReference`, so CamCoach / JointCamCoach and the oracles):
  track the team's ball estimate with the head (down at it near the feet), scan without one; per-frame cam_to_trunk
  from the frame step's state. Screening switches: REF_HEAD=hold, REF_CAM=hold, REF_DIAG_LOG, REF_TRUE_BALL with the
  world's SOCCER_DIAG_TRUE_BALL=1 (`screen/perception_diag.py`), SOCCER_HEAD_FF=off, SOCCER_HEAD_OBS=actual.

## The full robots and HSL 2026's fallen-robot rules (soccer-rc-9, 2026-10-27)

the decision "match real HSL completely". World soccer-rc-9:
- **The robots** are the robot library's full official entries, one body for every robot of a match (`SOCCER_BODY`):
  `bodies/booster_t1_23dof` (the Booster T1, 23 joints: head 2, arms 2 x 4, waist 1, legs 2 x 6; the default) or
  `bodies/booster_t2` (31 joints). They follow the body-realism rule A + B (`bodies/realism.py`):
  - the vendor's MJCF, joint ranges, armature and torque-speed curves, and self-collision through the entry's pairs;
  - the platform's fixed PD from the armature (`bodies/vendor_body.py` JointPD) every 5 ms, behind a 20 ms action
    latency, on a 20 ms control step;
  - no motor heating and no bus cap.

  Each robot's collision geoms have a contact bit of their own (`soccer_scene.robot_bit`): they collide with the
  floor, the ball, the goals and the other robots. The head camera is the vendor's frame on the head pitch link, so
  the head joints aim it.
- **The Athlete track's skill layer** (`skills.py`, weights in `rl/skills/<body>/`) is learned and runs in NumPy float64:
  - `loco` turns the walk command into joint targets for every joint. The command `v` in [-1, 1] is scaled per axis
    onto the skill's trained range: a positive component times `cmd_hi`, a negative one times `-cmd_lo`. On the T1
    that is forward 3 m/s, backward 1 m/s, sideways 1 m/s and turning 2 rad/s (`soccer.walk_physical`, `walk_api`,
    game spec `robot.walk`). The skill holds the head at (0, 0.30) rad, so the camera looks 25 degrees below the
    horizon.
  - `getup` gets a fallen robot up by itself: limp 0.6 s, then runs of at most 10 s with 1 s limp between them.
  - **The kick slot**: when `rl/skills/<body>/kick.npz` exists (trained over the same `loco.npz`), the learned `Kick`
    of `skills.BALL_KINDS` plays every kick command. The world calls `kick.command(world aim, target ball speed,
    preferred foot)` and then, every control step, `kick.step(quat, w_b, q, qd, trunk xy, ball pos, ball vel, foot
    geoms' positions)` until `kick.done`, after which the walking skill takes over. Until then every kick is the
    **interim kick** (`soccer.INTERIM`): the walking skill walks the robot through the ball along its heading turned
    by `aim` (plus the 7 degree scatter), at half the target ball speed (0.5-2 m/s), until a foot is past the ball.
    A ball not ahead within 3 m, or more than 0.35 m off the line, is `kick_cancelled`. The command keeps its shape
    (power, speed, aim, at, foot, v, style).
  - **receive** and **dribble** (Athlete commands added on 10-27; every earlier command is unchanged) run the
    learned `Receive` / `Dribble` of `skills.BALL_KINDS` when `rl/skills/<body>/receive.npz` / `dribble.npz` exist
    (trained over the same `loco.npz`). Without them the command is refused (409, the reason names the missing skill;
    game spec `robot.ball_skills.available`).
    - `receive {}` traps a rolling ball at the skill's control point and hands back to the walking skill on ok,
      failed or timeout (event `receive_over`, stats `receives_ok` / `_failed` / `_timeout`).
    - `dribble {v: [vx, vy]}`: the ball's requested velocity in m/s, in the robot's frame when the command arrives
      (then a fixed field direction), the speed clipped to 0.3-1.2 m/s. It runs until the next command or until the
      ball is more than 1.5 m away (event `dribble_lost`, stats `dribble_s`, `dribble_losses`). A new dribble while
      one runs only changes the velocity.
    - Like every command they are refused for a fallen or penalized robot.
  - **The stand kick** (a `kick.npz` with `kick_stand = 1`, the trainer `train_ball.py`'s KICK_STAND): trained from a
    standstill with a still ball 0.15-0.35 m ahead of a foot. A kick command first walks the robot there with the
    walking skill (`soccer.STAND_KICK`: the kicking foot 0.25 m behind the ball along the aim, facing it; at most
    0.6 m/s, 1 rad/s), stops, waits until the trunk is still (under 0.1 m/s over 0.3 s), then runs the kick. It is
    called off after 4 s, when the ball moves 0.5 m, or on a fall. Stats `kick_t_approach` (command to set),
    `kick_t_release` (set to strike), `kick_t_command` (command to strike). Limitation: no kick of a rolling ball (the
    approach waits for it to be still).
  - A body without loco weights stands on its rest pose's targets. A body without get-up weights lies still when
    fallen and is removed after 20 s.
- **Fallen robots** (HSL 2026 Law 12.5 incapable robot; `soccer.FALL_Z` ... `GETUP_ATTEMPTS_DISTURBED`):
  - Nobody lifts a fallen robot (up to soccer-rc-8 the referee stood it up after 3 s).
  - Fallen: the trunk below 0.59 x the stand height, or tilted more than 60 degrees.
  - Attempt: the referee counts an attempt when the trunk rises 0.22 x the stand height above its lowest point since
    the fall. The attempt fails when the trunk sinks back below half that rise and does not rise again within 2 s
    (soccer-rc-13), or after 12 s.
  - Getting up: standing (0.85 x the stand height, within 25 degrees of vertical) for 1 s ends the fall.
  - Incapable: no attempt within 20 s, or 3 failed attempts (4 when another robot touched it while it was down), is
    a removal penalty that does not count towards the increments.
  - Getting up is allowed in ready, set, playing and during any penalty (soccer-rc-13: a robot removed while fallen
    lies at its penalty spot until it gets up there).
  - The Athlete's commands are refused while its robot is down. The Engineer's rows keep acting: the program must get
    the robot up.
- **Playing with arms or hands**: an arm link touching the ball while moving towards it, relative to the trunk, faster
  than 0.2 m/s is a counted removal penalty, and the ball goes back where the arm touched it. Exceptions:
  - an arm touch during a fall or get-up (a trunk tilted more than 35 degrees counts as falling);
  - the goalkeeper in its own penalty area.

  A goal whose last touch was an arm during a fall or get-up does not count: the defenders get a goal kick (an own
  goal counts).
- **Player stance**: feet (outer edges) more than 1.5 x the shoulder width apart (T1: 0.37 m) for more than 10 s is
  incapable.
- **Ball holding**: the hull is the legs, waist and trunk; the arms and head are left out.
- **The ball**: its contact is [0.06, 0.17], about 6 physics steps of 5 ms (E29).
- **The feet**: the robots keep MuJoCo's default contact parameters on their side, so a foot-turf contact mixes them
  with the floor's (about a 15 ms time constant), exactly as the skills were trained. With the floor's stiffer
  parameters on the feet too, the trained walking skill fell after 2-4 s standing and after 7 s walking.
- **The Engineer's rows** are clipped to the joint ranges only. The soccer-rc-8 rate limit (the joint speed x 20 ms
  per row) clipped the learned walking skill's own targets on 94 % of control steps: the skill run through the joint
  interface fell where the skill layer walked. The realism rule A + B leaves rate limits out on legged bodies, and
  the motor curves bound the speeds. This was confirmed on 10-27 for the leg joints; arm joints keep vendor
  controller limits where a body declares them (none for the T1 / T2).
- **Engineer toolkit 3.0.0** (`seat/toolkit.toml`; soccer-rc-9a, the Engineer standard task: nothing given, one GPU
  per seat, 2 h of preparation):
  - the robot-only models (`seat/<body>_robot_only.xml`, from `seat/make_robot_only.py`);
  - `seat/lib/robot_sim.py` (RobotSim: the match's execution chain with the library's JointPD);
  - `seat/lib/robot_sim_gpu.py` and the GPU training kit (`/opt/train`, `bodies/gpu`);
  - since toolkit 3.1.0 (HSLTWIN, 11-03) the soccer twin `seat/lib/soccer_twin_gpu.py` (SoccerTwin on the kit's
    GpuTwin) with `seat/lib/soccer_twin_model.py`, `seat/<body>_soccer_twin.xml` and `seat/soccer_twin_rules.json`
    (from `seat/make_soccer_twin.py`: the match's own model and numbers): the ball, the goals and 1-3 robots per
    team, every robot under the seat's rows, rule events as data; no referee, no rewards. Parity with soccer.World:
    `seat/soccer_twin_parity.py`, `tests/test_gpu_kit.py`;
  - the robot library's files.

  No learned skill is in the toolkit: no walking or get-up skill, no skill runtime, no weights (up to 2.1.0 the
  walking skill `skill_walk.py`, `skills.py` and the T1 / T2 loco and T1 get-up weights were optional tools).
- **Opponents** (10-27): each event gets one qualified reference opponent (a Go-style anchor) and the Arena uses
  Elo; the per-sport L1-L3 fine calibration has stopped. On soccer-rc-9 L1-L3 keep their plans and walking caps
  (on the natural gait, below) and L4 (`rl_joint.py`) is refused. Once the skills are frozen, the next step is a qualified reference program for
  soccer-rc-9: it must beat the simple baselines and must not lose to model programs (soccer-rc-8's v2 did).
  On the T2 the scripted plan corrects for that body's walking skill (`coach.WALK_FIX`, HSLBUGS 10-29). The T2 steps
  about 0.13 m/s further forward than asked and hardly turns while a sideways command runs. So L1-L3 robots that faced
  their own goal walked into the posts and were removed for leaning on the goal (HSL Law 12.5). The plan now subtracts
  the drift, turns on the spot, and steps away from the goal frame (within 0.6 m) while it turns. In 12 L2 v L2 matches
  of 2 x 10 min, those removals fell from 73 to 21 on the T2, against 9 on the T1. The T1's plan is unchanged.
- **L1-L3 walk on a natural gait** : `nat_gait.NatGait`, the
  natural-gait walking policy (written by an Opus 5.5 agent in the gait-only experiment; `loco_nat.npz` "source"), on
  the T1. Against the Athlete track's Loco in the same execution chain: tracking error 0.04 vs 0.18 m/s, standing drift
  0.005 vs 0.37 m in 10 s, foot slip 4.6 vs 46 mm per step, trunk roll 1.9 vs 5.3 deg, arm swing 42 deg in anti-phase,
  7 / 12 human-range gait items vs 5; slightly weaker under pushes (0.75 vs 0.63 falls/min in a push-heavy drill). The
  kick stays the learned kick over Loco, which takes the joints for the kick itself (walk-up stand kicks: 48 / 60, launch
  median 1.84 m/s, against 14 / 60 and 0.26 m/s on Loco), and for the first 2 s after a get-up. L1-L3 keep their own
  head pose (CamView needs only the trunk). Their walking caps are unchanged (10-30): on the nat gait L1 / L2 / L3
  beat the truth reference 7-5 / 12-0 / 12-0 (on Loco 0-12 / 2-10 / 3-9); their strength is brought back by weaker
  decisions in the next recalibration. The practice player, the T2 (no nat gait yet), the truth reference and the
  screening levels keep Loco; `SOCCER_SCRIPTED_GAIT=v1` restores Loco for screening; `screen/ladder.py --gait-a /
  --gait-b` sets a team's gait.
- **L4, the strongest scripted level** (the official **L3** since soccer-rc-30, `RCB_LEVEL=3`; the level names in this
  item are those of soccer-rc-11 to -29) : `RCB_LEVEL=4`, a fair, declared
  practice / evaluation opponent above L3 for the Engineer prep-time ladder's long cells (an Opus 2 h program beat L3
  7:0). It is a scripted level like L1-L3 in everything but its decisions: the same bodies, the scripted
  teams' nat gait and learned kick, L3's walking caps (0.8 / 0.4 m/s, 1.0 rad/s), the same commands (walk / stand /
  kick), the same camera model (CamView at the players' camera latency L = 2), the same platform seat. Its decisions
  (`coach.COACH_LEVELS[4]` = screening key `4d`, `coach.TacticalCoach`): L3's decisions before the nat-gait
  recalibration (reaction delay 0.15 s instead of 2 s, a decision every control step instead of every 25th, kick
  line-up 0.05 m / 0.08 rad, shots from 7.5 m) and RoboCup-style team play: the field robot that reaches the ball
  first is the striker (time to the ball at the walking and turning caps, going round a ball it is in front of; switch
  only for 0.5 s gained), the goalkeeper stands on the line from its goal's centre to the ball, the goal-side "wait"
  tackle on a carrier, a press that holds while the carrier moves (timed on the camera ball), the keeper's rush on a
  carried ball near its goal, and the striker carries the ball while the lane ahead is free and the goal far, shooting
  when near or blocked. World-level screen (screen/ladder.py, 2 x 10 min, seeds 4101-4116, L4 as team B): 4d beats L3
  16 / 16 (goals 99:8), the truth reference on Loco 16 / 16 (88:5), the dribbling truth reference 15 / 15 (73:13), and
  the truth reference on the nat gait (the strongest scripted play known, which beats L3 15 / 15, 98:9) 14 / 16 (52:23);
  at x1 (the platform seat, world 16 + seat 8 vCPU, L = 2, a Xeon cluster node) the Engineer reference JointCamCoach wins 0 / 20
  against L4 (goals 7:135; the same setup against L3: 5 / 13) and the Athlete camera reference 0 / 6
  (2:31); the prep-time Opus 2 h program, frozen, wins 3 / 4 against L3 (20:7) and 0 / 4 against L4 (5:22);
  the candidates 4a-4h stay as screening keys (`coach.L4_VARIANTS`; the review doc compares them). L4 was not an official
  calibration level up to soccer-rc-29 (`[official] levels` 2 and 3); since soccer-rc-30 it is the official L3.
- **Penalty kick goal for a keeper off its line** (HSL Law 14.1, HSLBUGS 10-29): when the keeper leaves its line or
  dives before the striker's touch, the goal goes to the kicking team with no scorer (`robot` null, `own_goal` false,
  `penalty_kick` true, `why`). A touch from open play before the award no longer counts. Before, such a goal was
  booked as an own goal of the defender who last touched the ball before the foul (match hslgait-gpu-t2-noctl-766dc8).
- **The scripted keeper holds its line at a penalty kick** (`coach.keep_line`, 10-29; the rules unchanged): L1-L3's
  keeper now aims its trunk 0.05 m in front of the line, from its last 0.6 m in the ready state until the striker's
  touch, and in the shoot-out. It corrects with small steps, back onto the line first, and does not dive. Before, it
  stood 0.15 m out through the general walking plan and drifted off. Over an untaken kick of 60 s (6 start spots x
  3 seeds x L1-L3) it left its line T1 39 / 54 -> 3 / 54 and T2 51 / 54 -> 18 / 54. 15 of the T2's 18 come after an
  in-place penalty for motion in set: the T2's stand drifts about 0.1 m/s, so the world's 0.1 m limit catches it. The
  world then holds it standing for 15 s, and it drifts off its line. Only a change to the T2's stand or to the
  in-place penalty would remove these.
- **Not yet**: The goldens are re-recorded once the kick skill lands. The early loco checkpoint does
  not walk yet, so the gait-dependent tests pass vacuously meanwhile (`tests/test_soccer_hsl.py gait_ok`: E4, E5, b9).

## Real-robot ball and kick (soccer-rc-8, 2026-10-26)

World soccer-rc-7 (review doc `t1kickreal`: the real T1 and its peers against our skills):
- **The ball rolls at 0.30 m/s^2** (`soccer.ROLL_DECEL`, a world parameter; `SOCCER_ROLL_DECEL` for screening):
  B-Human's ball model for the T1 / K1 fields of HSL 2026 (`Config/Locations/Default/T1/ballSpecification.cfg`,
  coderelease2026). Before: 0.52, the low end of the FIFA turf roll test. A kicked ball still first skids (the turf's
  friction spins it up in about 0.1 s; it rolls on at about 0.55 of its speed off the foot), then this deceleration:
  off the foot at 3.5 m/s it rolls about 6.5 m, the strong kick (5.5 m/s) about 15 m.
- **The in-walk kick sets the ball's speed off the foot**: `speed` 0.5-3.5 m/s for passes, above that the strong
  kick (about 5.5 m/s); from `power`: 0.5 + 3 power m/s, power 1 = the strong kick. B-Human's T1 kick network takes
  0.5-3.4 m/s, its strong kick 5.4 m/s. The learned kick v3 (`rl/kick/v3`) takes the target speed as its input; a
  strike is any foot touch that changes the ball's velocity by 0.3 m/s (so soft passes count).
- **The kick's direction scatters by 7 deg** (sd; `soccer.KICK_AIM_SD`): the kick's internal aim is the commanded aim
  plus a Gaussian error drawn from the match seed, the robot and its kick count, so a replay is identical. Real T1
  kicks: direction cosine 0.94-0.99 (UT Austin Villa, ICRA 2026), off by 10 deg misses (Tsinghua, Science Robotics
  2026). The scripted fallback kick gets the same error. A body limit, listed in the game spec.
- Tests: `test_ball_rolls_at_the_turf_deceleration`, `test_kick_speed_and_scatter`; E35 for v3.

## The learned in-walk kick and the published torques (soccer-rc-7, 2026-10-25)

World soccer-rc-6 (review doc `rlkick`):
- **The in-walk kick (style `step`) is learned.** `rl_kick.py` with `rl/kick/v2/kick.npz` keeps the command and the
  interface of `step_kick.py` (`kick` style `step`: power, aim relative to the heading, an optional foot):
  - The robot walks on with the command's `v` until the ball is inside the kick's capture zone: its centre at most
    1 m ahead of the trunk and at most 0.35 m off the kicking foot's line. A ball outside the zone is not chased: walk
    there yourself. No ball in the zone within 2 s: `kick_cancelled`.
  - Inside the zone the skill aligns itself and kicks. Every 20 ms a 256-256-128 MLP gives the walking command
    (through the world's command rate limit) and 12 joint-target offsets (at most 0.5 rad) on top of the released
    walking policy's targets, with the same PD gains, motor model and limits.
  - 0.4 s after the strike the kick hands back. The walking policy steps to a stop (0.6 s, `STEP` `recover_s`); v2's
    residual still drives the legs through those steps.
  - Trained with PPO on the joint level's GPU world (`tools/pilots/soccer_joint/train_mjlab`, mjlab / MuJoCo Warp)
    with the released walking policy running there too. A joint over its URDF speed at any physics step of the kick
    or of the 1 s after it ends the training episode as a failure. The last stages add the match's disturbances
    (pushes on the trunk, the player's next command cutting the kick short); the script is
    `tools/pilots/soccer_joint/train_mjlab/train_kick.py`.
- `SOCCER_KICK_RL=off` gives the scripted kick of `step_kick.py` as the fallback, with the tactics study's
  self-aligning approach (`SOCCER_KICK_PROTO=track,auto`; its kicking-leg targets at 0.7 x the URDF speeds on the
  published torques). `SOCCER_KICK_PROTO=off` gives the soccer-rc-6a kick.
- **The T1's leg torques are Booster's published values**, 98.8 / 68 / 68 / 130.5 / 73.1 / 17.2 N m (hip pitch /
  roll / yaw, knee, ankle pitch / roll):
  - Sources: `bodies/booster_t1` t1-3 `[limits.leg_published]`, `[motors_published]`; booster_assets T1_23dof,
    booster_train's motor models; the HSL 2026 team specifications agree.
  - Before: booster_gym's URDF, 45 / 30 / 30 / 60 / 24 / 15. `SOCCER_T1_TORQUE=booster_gym` gives the old table
    for comparisons. The Engineer seat's `robot_sim` (toolkit 1.1.0) uses the same torques.
  - The released walking policy walks as before under them: 0 falls, 0.80 m/s at the full command, 0.45 m in the
    first second from standing, the torque at most 0.87 x the new limit.
- Exploit E35 (`test_exploit_rl_kick_joint_speeds_within_limits`) scans every physics step of learned kicks from
  standing and walking, balls on and off the line and rolling, straight and aimed, either foot.

Drill (60 trials, published torques, every 2 ms): v2 kicks 58 / 60 out, 0 falls, 1.20 s to contact, 4.6 m/s, 0.8 deg,
no joint over the URDF speed from the command to 1 s after the hand-back (scripted 35 / 60 trials over, the fallback
44 / 60, from the walking policy's approach and stopping steps). Matches against L1-L3: the reference's call-off rate
16-18 % (fallback 20-22 %, main's kick 49-51 %), falls 3.3 / 3.4 / 2.9 a match (fallback 2.5 / 3.4 / 2.5). Numbers and
the comparisons: the internal screening notes, soccer-rc-7.

## Engineer track (joint level, 2026-10-21)

the decision of 2026-10-21 ("ENGINEER MODE FIRST"): the Engineer seat gets the joint interface of each T1 (the real
limits of bodies/booster_t1, self-collision on), no platform skill; the released walking policy is offered as a tool
and the player is free to train its own gaits; the observation is the cameras, the own robots' state and the referee,
**no ground truth** (sports/soccer's pilot switch `RCB_SOCCER_FULLSTATE` does not exist here; exploit E23).

| task | format | seats |
|---|---|---|
| `soccer_hsl-match-engineer-standard` | `match` (coach format, fixed opponent) | A (the three robots of team A) against the scripted team B |
| `soccer_hsl-duel-engineer-standard` | `duel` (coach format) | A against B |
| `soccer_hsl-team-engineer-standard` | `team` (decentralized 3 v 3, PREVIEW) | A1-A3 against B1-B3, one robot each, the team channel (HSL Law 3.9: 512 bytes, one message per robot every 0.2 s) |

- **Interface** (`plugin.LOW_SCHEMA`, `soccer.World` joint level; soccer-rc-9): per robot `joints` (a target for
  every joint, 23 on the T1, 31 on the T2, for the next 20 ms control step), `traj` (up to 50 rows), `hold`; a batch
  takes effect at one step. Each row is clipped to the joint ranges. There is no per-step rate limit on the leg joints'
  targets (10-27: no mainstream framework has one; smoothness comes from training's action-rate penalties; the
  motor curves' torque and speed limits and the vendor's safety stops stay). Arm joints would keep their vendor
  controller's limits (Franka / KUKA style) where a body declares them; the Booster T1 and T2 publish none for their
  arms, so none apply. Up to soccer-rc-8 a row moved at most the joint speed x 20 ms, which clipped the learned
  walking skill's own targets.
  The platform's PD then acts every 5 ms on the row of 20 ms before, through the vendor's motor curves. After every
  placement the referee holds the trunk 1 s while the rows already act. A fallen robot is never held or lifted.
- **Toolkit** (`seat/toolkit.toml` 3.0.0, at `/opt/robot` in the seat; exploit E25):
  - `<body>_robot_only.xml`: the match robot without visual meshes (`seat/make_robot_only.py`);
  - `lib/robot_sim.py`: one robot under the match's execution chain; rows run open loop here and in the match world
    end within 2 mm;
  - `lib/bodies`: the robot library's own vendor_body.py, realism.py, selfcollision.py, servo.py, limits.py,
    sources.py and the two entries' body.toml and model.xml;
  - `lib/robot_sim_gpu.py`, `lib/bodies/gpu`, `/opt/train`: the GPU training kit (one GPU per seat);
  - `lib/soccer_twin_gpu.py`, `lib/soccer_twin_model.py`, `<body>_soccer_twin.xml`, `soccer_twin_rules.json`: the
    match's soccer world on the GPU (both teams' robots, the ball, the goals).

  No walk / stand / get-up / kick skill runs in the simulator for the Engineer's robots, and the seat holds no learned
  skill or weights.
- **Engineer tasks** (`[[tasks]]` `match`, `duel`): one GPU per seat (`pool.gpus = 1`, the platform's class
  `framework/task/defaults.toml [seat.gpu]`: half an RTX PRO 6000 Blackwell, one MIG 2g.48gb+gfx instance with
  48 GB, about 1.1 × an RTX 4090; a duel uses two), 2 h of preparation (the entry's
  `timing.start_timeout_s = 7200`; the Athlete tasks keep `[timing]`'s 30 min), an agent budget of 6.5 h. The
  `team` preview keeps no GPU and 30 min.
- **Reference program** (`builtin_players.JointReference`, the oracle of the low tasks, `[modes.low] oracle_class`):
  the camera reference's decisions executed at the joint level with the platform's own walking skill
  (`skill_walk.py`, `skills.py`, the loco weights and the T1's get-up weights: `[modes.low] oracle_files`, copied into
  the task's `solution/` only, never the seat). The walking skill runs every control step; a kick walks the robot through the ball (`JointPush`); a fallen robot gets up with `SkillGetup` when the
  platform has get-up weights. Over HTTP it runs its own loop (`play`: `status` every control step, `observe` in a
  second thread; core/client.py calls a player's `play` when it has one).
- **Evidence**: `tests/test_soccer_hsl.py` `test_b9_joint_level_feasibility` (a T1 at the joint level drives the ball
  from midfield into the attacking third without a fall), `screen/joint_match.py` (in-process joint-level matches with
  the live timing modelled in steps: the state every step, the cameras every 5 steps delivered 5 steps late); results
  in the internal screening notes.
- **Termination and safe action** (`[termination]`, `[safe_action.*]`): at most 53 units, 951 s per unit, 2741 s of
  simulated time (derived from the rules: `test_termination_bounds_follow_the_rules`; soccer-rc-6: up to 5 min of added
  time a period, before 41 / 651 / 2141); wall bound 35 570 s (before 28 130 s) at x10 with
  30 min of preparation and 120 s reviews (the Engineer match and duel with 2 h of preparation: 40 970 s, cap 43 019 s) (2026-10-22; the shoot-out's kicks have no review). On silence a robot holds its last row (a robot left alone may fall and is then removed after 20 s without an attempt to get up).

## The rules of soccer-rc-1 (HSL Rule Book 2026 v1.1.1)

The T1 (1.18 m, about 30 kg) is in the HSL **Large** division (Law 3.5: Middle allows at most 25 kg), which plays on
the M-Field or the L-Field; 3 v 3 is the Large division's Foundation configuration at full strength (Law 3.2), with a
goalkeeper (robot 1, marked by its number: D12). Constants in `soccer.py` / `soccer_scene.py`:

| rule | soccer-rc-1 | HSL | soccer-2v2-11 |
|---|---|---|---|
| field (Law 1.6) | 14 x 9 m, goal area 1 x 4 m, penalty area 3 x 6 m, penalty mark 2 m, centre circle 3 m, corner arcs 0.5 m, lines 5 cm, border strip 1.0 m, no boards | M-Field; border strip >= 1 m | 10 x 7 m, 0.3 m boards, no border strip |
| goals (Law 1.7) | 2.6 x 1.8 m, 1.0 m deep, white posts, **soft nets** (below) | Large: 2.6-3.1 x 1.8-2.0 m, 1.0-2.0 m deep | 0.6 m deep, rigid nets |
| ball (Law 2) | FIFA size 5 (r 0.11 m, 0.452 kg), **white with 12 black pentagons** (`models/ball_texture.png`, a cube texture) | FIFA size 5 (colour not specified; HSL games use mostly white commercial balls) | orange |
| team (Law 3.2) | 3 v 3, robot 1 goalkeeper (holds the ball up to 10 s in its own penalty area) | Foundation 3, Advanced 5 | 2 v 2, no goalkeeper |
| periods (Law 7.2) | 2 x 10 min (`HALF_S` 600, `SOCCER_HALF_S`), mercy rule at 10 goals, ball-stop extension at most 3 s | 2 x 10 min | 2 x 5 min |
| allowance for time lost (Law 7.6) | automatic, for global game stuck only (either kind): the period runs on by its time lost (77 s a call) rounded up to whole minutes, at most 5 minutes a period, from the call (`referee.added_s`; soccer-rc-6; before: none, so a leading team could run the clock down by keeping off a still ball) | the head referee's, in whole minutes, for wasting time and any other cause | none |
| states (Law 7.1) | ready 45 s (robots walk to legal positions themselves), set 2 s (`SET_S`), playing; the clock stands still only in a period's first ready and set (Law 7.5); at a period's start the robots stand on the own half's touchline | ready 45 s, set until the whistle, playing 10 s after it for robots that do not hear it | the referee placed the robots |
| positions at set (Law 8.1, 8.2, 12.5) | kick-off: the other team in its own half outside the centre circle; the kicking team in its own half or the circle, at most one robot outside its own half (the designated kicker, which must kick off, else a retake); dropped ball: all in their own halves, outside the circle; outside the field = illegal (except 20 s after a removal penalty); judged by the trunk with 0.15 m for the feet; illegal: removal penalty, not counted | the same | - |
| motion in set (Law 12.5) | the trunk moving more than 0.1 m after the first second of set, or a kick: an in-place penalty of 15 s (the robot stands where it is; not counted) | in-place 15 s | - |
| kick-off goal (Law 8.1) | with 3 or more robots on the field: two different robots must have touched the ball; with 2 or fewer: the kicking team's touch outside the circle; ball in play after 0.15 m or 10 s | the same | the circle rule only |
| out of play (Law 9, 15-17) | over a touchline: the other team's **kick-in** (indirect free kick on the line); over the goal line: **goal kick** (direct, from the goal area's corner; the opponents outside the penalty area) or **corner kick** (direct, from the corner) by the last touch | the same (no throw-in with hands: no arms) | boards; a ball resting at a board moved 1 m inwards |
| free kicks (Law 13) | 45 s for the kicking team (`FREE_KICK_S`), avoidance radius 1.5 m (the centre circle's); opponents inside have 5 s to leave (`FK_LEAVE_S`; a robot back from a removal penalty: 5 s from its return, soccer-rc-25), then one still 0.2 m inside is removed for illegal positioning; an untaken free kick expires at 45 s (Ball Free, soccer-rc-25); the ball is put clear of robots (at most 1 m towards the field's centre); a failed free kick lets the defenders score directly | 45 s; avoidance radius = centre circle radius; brief stop | 15 s; the referee moved the opponents |
| fouls near the ball (Law 12, 14.1) | pushing within 1.5 m of the ball in open play: a direct free kick where the ball is; in the offender's own penalty area a **penalty kick** (ready 30 s, set, 60 s; the keeper on its line until the striker's touch, else a goal; the striker may not touch twice; the others outside the penalty area, 1.5 m from the mark and behind it) | any offense near the ball | the offender removed only |
| fallen robots, stance, arms (Law 12.5; soccer-rc-9) | no referee lifting: the robot gets up by itself; incapable (removal, not counted) after 20 s without an attempt or 3 failed attempts (4 when disturbed; rise-and-fall cycles within 2 s are one attempt, soccer-rc-13); a robot removed while fallen lies at its penalty spot on its back along the touchline and returns only after it got up there (soccer-rc-13), or, still lying 20 s past its penalty time, after its handler stood it up and 30 s more (soccer-rc-25); stance wider than 1.5 x the shoulder width for 10 s: incapable; an arm moving into the ball outside a fall / get-up: removal (counted), goalkeeper in its area exempt; a goal off an arm during a fall / get-up: goal kick | the same (the referee's judgement) | stood up after 3 s (up to soccer-rc-8) |
| removal penalty (Law 12.2) | 45 s + 10 s per counted team offense (pushing, ball holding, playing with arms, leaving the field); served on the touchline beside the own penalty mark, just outside the field (y = -(4.5 + 0.35) m in the team frame; the spots 1.6 m apart, soccer-rc-13); the robot re-enters by itself when it ends; timers stand still in set; all penalties end at half time | the same | 15 s + 5 s; teleported back |
| game stuck (Law 8.3) | the GameController autoreferee's numbers, distances from the robot's edge (trunk centre minus 0.2 m, the T1's ground-level radius): local: the ball moved at most 0.1 m in 10 s with a robot within 0.5 m, the 10 s counted only while a robot is that near (Law 8.3.1; soccer-rc-5): the nearest robot removed (not counted), the ball stays; global: no robot within 1 m for 30 s, or the ball not moved 0.1 m in 30 s of play whoever is near (soccer-rc-5): dropped ball, and 77 s (the 30 s, the ready and set) added to the period's time lost (Law 7.6, below; soccer-rc-6); neither during a set play (soccer-rc-25, the autoreferee) (soccer-rc-4; before: 0.3 m, 1 m from the trunk centre) | 10 s / 30 s, the referee's judgement | local 15 s |
| Clear Ball (Law 12.5), Untangling (Law 12.8) | a ball touching a robot with its centre within 0.2 m of its trunk for 1 s is placed 0.1 m in front of the robot (the autoreferee's clear_ball); two opponents touching each other or both touching the ball for 3 s, nothing moving 0.1 m, are moved straight away from the ball to 0.5 m from it (from their edges), headings kept; no penalty (soccer-rc-4) | the referee calls Clear Ball; robot handlers untangle | none |
| ball holding (Law 12.5) | the ball's centre inside the convex hull of the robot's legs, waist and trunk seen from above for more than 5 s (keeper 10 s with a foot in its own penalty area, soccer-rc-5; never on a fallen robot) | the convex hull covers more than half of the ball | ball centre within 0.16 m of the trunk |
| leaving the field (Law 12.5) | the trunk beyond the border strip, or a robot against the goalposts or the net for more than 5 s (contact gaps up to 0.5 s) | the same | inside a goal for more than 5 s |
| goal and reset (Law 10, 8.1) | a goal when the whole ball is over the line inside the goal; then the world freezes for the reviews and the ready state starts, **the ball staying in the net** (it rolls out of the soft net by physics) until set puts it on the centre mark: the delayed reset | the referee fetches the ball | the ball and robots placed at once |
| shoot-out (Law 14.2) | 3 kicks each, then up to 3 sudden-death rounds ranked by the HSL kick categories, then a seeded coin toss; **all kicks at one goal drawn from the seed** (`referee.shootout.goal_x`); striker on the penalty area's edge facing the ball, keeper on the goal line (trunk within 0.3 m of it, no fall) until the touch; 60 s per kick; strikers the field robots in turn, the keeper the goalkeeper | each team picks its robots | each team at the goal it attacks, 20 s |
| team channel (Law 3.9) | 512 bytes, one message per robot every 0.2 game s, 4000 per robot and match (3 x 4000 = HSL's 12000 per team) | 12000 per team, no rate | 4000 per robot |

The players see the states in `referee.game_controller` (`state` ready / set / playing / finished, `set_play` none /
throw_in / goal_kick / corner_kick / direct_free_kick / penalty_kick, `kicking_team` us / them, `secs_remaining`,
`kick_off_kicker`), the keeper in `referee.goalkeeper`, a penalty kick in `referee.penalty_kick`, in-place penalties
as `penalties.*.in_place`. Not applied (deviations D4, D10): change of ends, the inactivity rule, cautions and
send-offs, timeouts, the 10 s whistle delay.

**Soft nets** (`soccer_scene.NET_SOLREF` 0.05 s, damping ratio 2, a soft impedance, contact priority 2 over the ball's
1, 8 cm thick invisible collision boxes behind the drawn 2 cm net): a shot driven into the net keeps little speed (test
E22: an 8 m/s shot comes back at well under a quarter of it) and stays in the goal (the rigid boxes of soccer-2v2-11
sent most of it back). Behind each soft box a backstop that only the ball touches (soccer-rc-31,
`soccer_scene.NET_STOP_*`: 30 ms, damping ratio 2, 30 cm thick, at least 0.25 m behind the goal line and no higher
than the roof) stops what the soft box does not: a 6-16 m/s shot stops within 0.26 m of the drawn net (up to
soccer-rc-30 shots from about 8 m/s went through the net; test `test_exploit_fast_shot_stays_in_the_net`).

**Scripted team** (`soccer.Coach`, `ready_spots()`): in ready it walks to the kick-off / dropped-ball formation of
`World.KICKOFF_SPOTS[3]` (kicking: keeper (-6.55, 0), kicker (-0.32, 0.06), (-3.2, -1.6); other: keeper, (-2.1, 0.5),
(-3.6, -1.6), team frame) or the penalty-kick spots and stands still in set; robot 1 keeps goal on its line between the
ball and the goal centre and clears a ball in its penalty area when it is the nearest; every level kicks with the
in-walk kick (soccer-2v2-9 did so at 2 v 2 only); level 3 sends both field robots to the ball. The calibration of the
levels on soccer-rc-1 (screening step 4, World-level batches on an HPC cluster) is under way: the numbers are pending.

## What humanoid soccer tests (owner's decision, 2026-10-12)

(Decided on soccer-2v2; whether passing or coordination pays at 3 v 3 with a goalkeeper on the larger field is part of
the soccer-rc-1 screening.)

Humanoid soccer (2 v 2) tests **embodied execution and the contest for position**: perception from the head cameras,
walking and kicking a real T1 within its limits, timing, being first at the ball and covering. Team play is declared
only as **coordination** (B3: who plays the ball, who covers), not passing or a division of labour; team tactics are
the wheeled 5 v 5's (soccer_ssl, where a passing reference gains about 1.1 goals per match). Why: after the ball and
kick artefacts were fixed (below), a pass could still reach its receiving spot before every opponent at only about 1 %
of on-ball moments (7-12 % even with a kick that takes no time), because the robots walk 0.65-0.8 m/s, the ball rolls
at most about 2.6 m/s on turf and slows down, and every spot has an opponent within 1-3 m; passing itself added
-0.11..+0.04 goals per match in every world and format tested, and all-chase stayed the strongest plan
(internal design notes, the internal screening notes). Humanoid 5 v 5 is
parked; the counter-attacking team plan is a screening candidate, not a level.

## Ball physics and the in-walk kick (soccer-2v2-8 / soccer-5v5-3, 2026-10-12)

Why a team that passes did not beat one that does not (internal design notes, evidence
and sources in `soccer_phys_data/`): every touch cost about 2.7 s of kick preparation plus 2-5 s of lining up, while an
opponent was 1.3 m (about 2 s) away; the real T1 kicks out of its walk in about 1 s. Three simulation artefacts fixed,
no limit loosened (all torques through `bodies/servo.py` as before):

| change | before -> after | evidence | where |
|---|---|---|---|
| the ball bounces (priority-1 contact solref [0.03, 0.14], world soccer-rc-2; [0.01, 0.15] before) | 2 m drop rebounds 0.80-0.98 m (depending on where the contact starts within the 2 ms step; before 0.56-1.89 m); vertical restitution 0.63-0.73 at every impact speed 0.5-20 m/s, at most 0.79 at 15 degrees (before 0.52-1.20: a bounce could gain energy); 50 km/h at 15 degrees keeps 75 % of the horizontal speed; off a post 0.63-0.70 of its speed (before 0.51-0.97) | FIFA turf 0.60-1.00 m, angled ball 45-80 % (Quality Pro 45-70 %); a FIFA ball on a hard surface about 0.82-0.88 | `soccer_scene.BALL_SOLREF`; exploit E29 |
| the ball is a shell (inertia 2/3 m R^2) | a centre-struck ball rolls on at 3/5 of its speed (5/7) | a size 5 ball is a pressurised shell | `soccer_scene.BALL_SHELL` |
| rolling deceleration | 0.15 -> 0.52 m/s^2 (the FIFA roll test from a 1 m ramp: 9.8 m) | FIFA Quality 4-10 m = 0.51-1.28 m/s^2; B-Human's ball model 0.30; grass 0.45-1.5 | `soccer.ROLL_DECEL` |
| **in-walk kick** `kick style step`: the walking policy walks on and keeps the support leg; the first lift-off of the kicking foot with the ball within a step's reach replaces that foot's swing by a kick (wind-up 0.08 s, minimum-jerk swing, 0.08 s back, the policy puts the foot down; the policy's gait clock waits meanwhile) | contact 0.5-1.5 s after the command (swing kick 2.4-2.9 s); ball off at 2.4-4.2 m/s (world soccer-rc-2; 2.7-3.9 before) | the real T1's learned kick "integrated into the final step of the approach gait" (about 1.5 s from 1.5 m away), B-Human's T1 in-walk kicks; drill (720 commands, 4 walking speeds, both feet, aims 0 / +-0.3): 300 kicks, 3 falls (all at power 0), 420 called off (no step reached the ball: safe) | `step_kick.py`, `soccer.World` (`_set_prog`, `_cmd_now`, `_physics_tick`, `_step_over`), `plugin.py` schema `style step`, `v`, `/spec robot.kick.step`, `strike_zone.step`; exploit E19 |
| the scripted coach can use it (`lv["step"]`, off for levels 1-2 and ref by default); the power tables are the ball's rolling speed after its skid (`KICK_V`, `KICK_V_STEP`); scripted shots only from where a full kick still arrives (`shoot_m()`) | | the drills | `soccer.py` |

## Passing skills (soccer-2v2-7 / soccer-5v5-2, 2026-10-11)

The skill set lacked passing and receiving (screening of soccer-2v2-5: B3 weak, the two robots rush the ball together;
5 v 5 deferred until passing works). The pass-and-receive study (internal design notes,
evidence in `soccer_pass_data/`) measured what the real T1 can do (upper bound under the real limits, the controller
knowing the true ball) and changed the kick, nothing else:

| change | evidence (step 2, real limits) | where |
|---|---|---|
| **timed kick** `kick at = [t, x, y]` (swing): the player says where the ball's centre will be (team frame) and when; the kick does not wait for a still ball and never reads the ball (it reads only the robot's own state: P2); the foot waits wound up until the swing must start; the same kick sent again before the swing moves t and (x, y); a strike time shorter than the preparation (~2.6 s) strikes at once and is announced (`kick_late`, own robots) | rolling balls 0.5-2 m/s from the front, +-45 deg and +-90 deg, power 0.3-1, oracle timing: 57/60 struck (>= 0.8 m/s), 0 falls in 112 strikes (also with timing errors of +-0.1 s and point errors of +-3-6 cm); the ball leaves at 1.2-3.6 m/s; a ball crossing the swing turns the shot by about 0.3-0.6 rad per m/s of its sideways speed (the player has to allow for it) | `swing_kick.py` (`t_strike`, phase `wait`, `retime`), `soccer.py` `_set_prog`, `_swing_ready`, `_start_swing`, `_timed_target`, `self_state`, event `kick_late`; `plugin.py` schema `at` |
| **wider aim**: up to 0.6 rad away from the support foot's side, 0.3 rad across it (0.2 rad both ways before); the ball's place for each aim in `/spec robot.strike_zone.swing_by_aim` | placement error +-4 / +-3 cm, random heading, 10 kicks per cell: outward 0.4 rad 8-10/10 clean, 0.6 rad 5-8/10, 0.8 rad 2-5/10 (falls at low power); across 0.4 rad 4-7/10 with 3-5 falls (the foot lands on the support foot) | `SWING aim_max`, `aim_in_max`, `SWING_ZONE_AIM`, `swing_zone()` |
| no `receive` skill | a rolling ball that runs into the standing robot's legs stops at its feet (0.5-2 m/s, path within +-0.05 m of the centre: 8/8 stopped within 0.12 m; +-0.10 m: within 0.18 m); a timed foot block (prototype, oracle timing) did worse (the ball glances off the 3 cm thin foot box sideways, 0.4-1.3 m); walking backwards as a cushion did worse (0.3-1.1 m). Receiving = walking into the ball's path (`walk`, `stand`): the player predicts where and when | evidence only |
| the scripted coach can pass (`lv["pass"]`: `block` = the receiver stands in the path, `onetouch` = the receiver arms a timed kick at the goal; `lv["wide"]`: line up with the wider aim) | the reference variants of the screening; levels 1-2 unchanged | `Coach._passing`, `_pass_choice`, `_onetouch_choice`, `_get_open`, `plan_robot` roles `receive` |

## Screening changes (soccer-2v2-5, 2026-10-10; soccer-2v2-6, 2026-10-11)

From the construction and screening process (the internal screening notes, evidence in its data directory). soccer-2v2-5
also had a shot-speed goal rule (D16: a goal only from a shot of >= 2.3 m/s); the user decided against it (2026-10-11:
dribbling the ball in is legitimate soccer), so soccer-2v2-6 removed it and the screening checks instead that the kick
is worth using (the reference against the same decisions without kicks):

| change | why | where |
|---|---|---|
| `kick foot: right \| left` (swing; the strike zone mirrored) | the kick could only be taken from one side of the ball; with an opponent close by the robot rarely got there in time (skill audit: "kicking in a contest"). Drill: left foot 29/30 clean, median 3.19 m/s, no fall (right 30/30, 3.25 m/s) | `soccer.py` `_set_prog`, `_start_swing`; `plugin.py` schema; the coach and the reference choose the foot from their side of the ball |
| 2 x 5 min (D4) | fewer level matches between equal teams | `HALF_S` |
| event `kick_cancelled` (own robots only) with the reason; the kick's control authority in the contract | skill audit P6 (feedback, control authority) | `_swing_ready`, `plugin.PRIVATE_EVENTS`, `[spec] actions` |
| exact self-localization declared (D14); the ball's rolling deceleration declared (D15) | undeclared deviations | `sport.toml` |
| the world takes the team size as a parameter (`SOCCER_TEAM_SIZE`, 2 or 5; 5 = the HSL M-Field, a goalkeeper, kick-ins, goal kicks, corner kicks) from the legacy 5 v 5 (`olympiad-soccer5v5` 7dc17e301), on the real T1 and the swing kick; with it three fairness fixes of that branch also in 2 v 2 (the referee's placement spirals in the team frame, opponent contacts in sorted order, both teams' shoot-out aim on the same side per round) and HSL leaving the field | the 5 v 5 port (no 5 v 5 task yet: plugin, tactical camera, ten-seat team task and its camera reference remain) | `soccer.py`, `soccer_scene.py` |
| built-in player `chase` (every robot a striker) | the simple baseline of the screening | `builtin_players.Chase` |

## Robot limits and the kick (soccer-2v2-4, 2026-10-09)

The robots are held to the real Booster T1 and kick with a real swing of the leg (user decision 2026-10-09, after the
B9 internal study and the real-limits audit §3.3; research code on the local
branch `b9-dynamic`, `prototypes/b9_soccer/` and `prototypes/soccer_t1_check/`).

**Limits** (`bodies/booster_t1/body.toml`, enforced through the robot library's `bodies/servo.py` `Actuators` and
`WalkCommand`, checked by `tools/ci/check-robot-limits.py`; `/spec` `robot.leg_limits`):

| | soccer-2v2-3 | soccer-2v2-4 | source |
|---|---|---|---|
| leg motor torques (hip pitch / roll / yaw, knee, ankle pitch / roll) | 45 / 45 / 30 / 65 / 24 / 15 N m (sai-mujoco ctrlrange) | 45 / **30** / 30 / **60** / 24 / 15 N m | Booster URDF (ankle pitch: the locomotion URDF) |
| joint speeds | none | 12.5 / 10.9 / 10.9 / 11.7 / 18.8 / 12.4 rad/s as a torque-speed envelope: full torque up to 64 % of the limit, then linearly to 0; braking keeps full torque | URDF; the envelope's shape is an ESTIMATE (no Booster motor curves) |
| motor heat and power (soccer-2v2-10) | none | rated torque 60 % of the URDF torque, an I^2 t foldback to it after about 5 s at the peak; 1 kW bus per robot | ESTIMATES (bodies/booster_t1 [motors.thermal], [motors.bus]) |
| foot-turf contact (soccer-2v2-11) | soft: solref 0.02, floor solimp dmin 0, pyramidal cone, impratio 1 (a loaded foot creeps inside its friction cone; feet sink 2.5-5 mm) | near-rigid: floor and feet solref 0.004, solimp 0.95 0.99, elliptic cone, impratio 10 (no creep below mu N; 0.1 mm); mu 1.0 unchanged | internal design notes; `soccer_scene.FLOOR_SOLREF` |
| walking command | [-1, 1], any jump | [-1, 1], moving toward the request by at most 2 m/s^2, 2 m/s^2, 4 rad/s^2 (`command.walk_now`) | training range: booster_gym T1.yaml; the rate is an ESTIMATE (the G1 joystick's) |

**Kick** (`kick {power, aim, style}`; `/spec` `robot.kick`, `robot.strike_zone`):

- `style: "swing"` (default): `swing_kick.py`, the G1 pilot's model-based kick ported to the T1 (B9 prototype) with a
  new start and end. The walking controller first stops the robot and the kick waits for the ball to roll slower than
  0.15 m/s (else called off after 1 s: `kicks_cancelled`); stance (0.4 s), weight onto the left foot (1.1 s),
  balance (0.3 s), wind-up (0.3 s), swing through the ball as it lies when the kick starts (minimum jerk; the right
  foot turned to the kick direction `aim`, |aim| <= 0.2 rad), follow-through, retract, lower until the foot is down;
  then, instead of the prototype's one-step return, a 0.4 s joint-space blend to the walking policy's own standing
  targets, a stability check (up to 0.4 s) and 0.6 s of recovery steps in place under the policy. Contact 2.4-2.9 s
  after the command, 4.7-5.6 s in all (soccer-2v2-3's push: about 1.9 s). Strike zone: the ball's centre 0.26-0.38 m
  ahead of the trunk and 0.02-0.10 m to its right. A clean hit sends the ball off at about 0.7 / 1.4 / 2.5 / 3.3 / 3.5
  m/s at power 0 / 0.25 / 0.5 / 0.75 / 1, within about 0.1 rad of the aimed direction. The kick reads the ball's
  position when it starts (the robot's own close-range view; the player never gets these coordinates).
- `style: "push"`: soccer-2v2-3's toe-poke with the B9 study's distance-based run-up (it walks until a foot is past
  the ball's centre, at most twice the nominal 1.32 m, instead of a fixed number of steps, which under the command
  rate limit stopped short of the ball: 1/30 -> 18/30 goals in B9 §4.3). Kept because it is quick (2.6 s), never
  fell in the checks and moves the ball at about 1.3 m/s: a pass or a poke in traffic, never a shot past a keeper
  (B9 (a): 0/30).

**Checks of the kick** (`prototypes/soccer_t1_check/`, real limits, one robot, the B9 study's 30 fixed starts):

| check | B9 prototype (`b9_soccer`, 840 shots) | soccer-2v2-4 skill (840 shots) |
|---|---|---|
| shots past the nominal keeper (0.30 s reaction, 0.74 m/s), upper bound over 28 shots per start (7 aim points x 2 x 2 approach offsets) | 28/30 = 93.3 % | **29/30 = 96.7 %** (>= 90 %: passes) |
| the same with the keeper as a physical box the ball bounces off (best shot per start) | 28/30 | **29/30**, no fall |
| keeper reaction 0.15 s / speed x 1.25 (sensitivity, offline) | 80.0 % / 73.3 % | 90.0 % / 83.3 % |
| falls (in the B9 study: before the ball crossed; here also 2 s after the kick) | 77/840 = 9.2 % before the line | **10/840 = 1.2 %** (6 before the line) |
| ball speed off the foot, median / max | 3.02 / 4.11 m/s | 3.30 / 3.83 m/s |
| contact after the command / whole kick (median) | about 2.9 s / - | 2.58 s / 4.88 s (p90 5.34 s) |

The prototype's end (one 10 ms step back between the feet, then the policy at once) let 42 % of the robots fall in
the 2 s after the kick when that time is watched (`soccer_t1_check` variant C, 89/210); the joint-space return, the
recovery steps and the start conditions (`soccer_t1_check` variants V0-K3) bring the falls down to the 1.2 % above.
The stability check rarely sees the robot settled within its 0.4 s (the CoM still moves ~0.5 m/s after the return),
so the hand-back mostly happens at that limit and the policy's recovery steps do the settling. In 2 v 2 games the
falls are more frequent: scripted team against scripted team (no cameras, 12 matches, 187 swing kicks) 13 = 7.0 %, 7 of
them after contact with another robot (no contact, ball in the zone and still: 4 of 115 = 3.5 %); in the 57 in-process
matches of the checks below (camera reference and scripted teams) 231 kick falls in 2320 kicks of both styles
(10.0 %; the push never falls): more contact and less exact lineups than in the drill (not broken down further).

**Scripted teams and timings.** The coach (`soccer.Coach`, levels 1-2) and the reference player use the same skill and
limits: they line up 0.3 m behind the swing spot and walk straight in slowly, shoot with the swing (the coach at the
goal corner farther from the opponents, y = +-0.8), push when an opponent is within 1.5 m of the ball, and the
shoot-out striker aims at +-0.9. The kick-off robot starts with the ball in its swing zone (-0.32, 0.06). Local game
stuck 10 -> 15 s (a kick now takes about 5 s). Kick tolerances of the coach: level 1 0.10 m / 0.15 rad, level 2
0.07 m / 0.10 rad.

## How the legacy service maps onto the core

| legacy `server.py` / `replay.py` | v0.2 |
|---|---|
| `World.advance()` per control step; `World.command(robot, cmd)` at the step boundary | `step()`; `apply(seat, cmd)` with `cmd["entity"]` = the robot's number |
| one act per robot in flight (429); a penalized / fallen robot: 409 at the request, dropped at the boundary | `entities(seat)` (the core's per-entity lock); `RobotLayer.parse` refuses 409; `apply()` returns `rejected` (the logged command does nothing, also in the replay) |
| a stoppage (`World.stopped`): review by every seat, then `World.resume()` | `phase()` = UNIT_OVER with `review` = every seat; `resume()`; `unit()` = the number of stoppages |
| `World.winner` / `end_reason` | `tiebreaks()`: `goals` (regulation, mercy) -> `shootout` -> `sudden_death` -> `coin_toss` |
| review timeout / start timeout of the duel | core forfeits (`ready_timeout`, `no_show`); `forfeit()` records them outside the world (the hash stays the legacy one) |
| `state_sha()` (qpos, qvel, time, step, score) | `state_digest()` (unchanged, so the legacy records replay to the legacy hashes) |
| per-seat render workers drawing `<robot>:egocentric` from qpos snapshots | `cameras()`: the head camera's world pose from the robot's trunk (our own MjData + `mj_kinematics`/`mj_camlight`; `game spec` shows its `mount` only, soccer-rc-12), drawn by the core's render workers with the task's renderer from `scene()` and `render_state()` (the same pinhole: the legacy and core images agree to the pixel except the legacy caption) |
| `/say`, `/inbox`, 5 messages per game second + 20 per frozen phase, `TEAM_CHANNEL=off` | the core's team channel (`[team_channel]`: 512 bytes, one message per seat every 0.2 game s, 4000 per match: 3 x 4000 = HSL's 12000 per team and game), delivered in every reply's `team_messages` |

## What changed from the legacy tasks

- **Start**: core 0.2.2 rule 5. Duel/team: a side with a seat that never starts loses (`no_show`, valid); legacy:
  "incomplete" (no result). Match: the window opens when the service starts; a player who never starts is a valid
  loss (`no_show`) when it closes or, since core 0.2.7, at the collect if the session ends first; legacy: the
  session's end ("collected") was the valid loss.
- **A single player's session that ends mid-match**: legacy F6 counted a valid loss; so does the core since 0.2.6
  (`abandoned`, a forfeit without a winner side, success 0; cores 0.2.2-0.2.5: `collected`, an unfinished match). Reviews of the match format now have the core's limit
  (`READY_TIMEOUT_S` = 300 s; legacy: none in the single format).
- **Observation**: one tile per own robot (its head camera now; during a review the last frame before the stoppage)
  instead of two frames 0.2 s apart (the core draws one world state per observation: see Core hooks); `events` are
  the referee's events of the current unit (pure) instead of "since your previous call"; new `stoppages` (the number of
  stoppages so far) and `your_robots`; no `pending_acts`. Images come from the task's renderer (no caption).
- **Actions**: `{"type": "walk", "v": [...], "entity": "2"}` (`"robot": 2` still accepted); the core validates the
  schema (numbers rounded to 4 digits as before); one act per robot in flight.
- **Parameters**: the seed and first kick-off are `RCB_SEED` (match, default 1; legacy 101) / `DUEL_SEED` and
  `FIRST_PLAYER` (duel/team; legacy `FIRST_KICKOFF`: `tools/olympiad/run_duel.sh` exports both, `run_team.sh` only
  `FIRST_KICKOFF` and needs a one-line fix in a legacy-part PR);
  the slowdown is `RCB_SLOWDOWN` with the legacy default x10 (`[timing] slowdown`); `TEAM_CHANNEL=off` (the control condition) is gone.
- **Records**: no `trajectory.json` / `.npz` (the episode holds every command); the replay video is the core's
  spectator video (25 fps of the `[broadcast]` camera).

## Reward keys

The core writes `success`, `valid_trial`, `technical_failure`, `grader_error`, `missing_log`, `deterministic`,
`match_over`, `seed`, `official_config` (overridden by the sport), `video_rendered`, `<seat>_won`, `<seat>_no_show`,
`<seat>_transient_api_errors`, `<seat>_unrecovered_api_errors`, `no_show`, `solo`, `direct_play`,
`lowlevel_actions`. `grade.py` adds the legacy keys: `official_config` (the legacy rule: match seeds per level x
slowdowns 1-10, duel/team seeds 1-3 at x10), `ready_forfeit`, `unfinished`, `slowdown`, `steps`, `A_goals`,
`B_goals`, `A_won`, `B_won` (team: the team's result), `shootout`, `A_shootout_goals`, `B_shootout_goals`,
`end_mercy`, `end_coin_toss`, `n_messages`, `team_channel_on`, `n_reviews`, `sim_lag_late_max_s`,
`sim_lag_late_p99_s`, `sim_effective_slowdown`; match: `won`, `level`, `goals_for`, `goals_against`, unprefixed
seat keys; per seat (prefix `<seat>_` except in the match format): `attempts`, `applied`, `refused`, `refused_robot`,
`dropped`, `observations`, `messages`, `act_s_max`, `metered_requests`, `metered_output_tokens`; per robot
`<robot>_goals`, `_own_goals`, `_shootout_goals`, `_touches`, `_passes_completed`, `_kicks`, `_kick_falls` (falls during
a swing kick, soccer-2v2-4), `_kicks_cancelled` (swing kicks called off: robot or ball not still within 1 s), `_falls`,
`_pushed_over`, `_penalties`, `_distance_m`, `_messages`. Differences:

| legacy key | v0.2 | why |
|---|---|---|
| `refused_busy` | dropped | the core's per-entity lock answers 429 before counting |
| `messages_refused` | dropped | the core's team channel does not count refusals |
| `sim_lag_frac_late_over_1_period`, `sim_step_ms_p99` | dropped | the core's `sim_lag` has `late_max_s`, `late_p99_s`, run steps and wall time only |
| `transient_api_errors`, `unrecovered_api_errors` (duel/team, prefixed) | from the core (same names) | |
| `team_channel_on` | 1 in the team format | no channel-off control condition in the core |
| `unfinished` | `reason` = collected and the match not over | the duel and team formats (a single session that ends mid-match is `abandoned` since core 0.2.6) |

## Golden replays

soccer-rc-30: `match-L1-s101` is recorded again at the new L1 (the former L2), because its recorded opponent was the
dropped warm-up level 1 (same seed 101, reference player, kick-off A; the reference wins 2:1, k 64789; `expected.json`
keeps the old values under `re_recorded`). `duel-ref-s1-A` is unchanged. The history below is older.

soccer-rc-1 changes the world (field, team size, rules): the match and duel cases are to be re-recorded on it; the
history below is of the 2 v 2 world. soccer-2v2-8 (the ball's physics) changed the world again: the two match records were re-recorded with the built-in
camera reference on the new code (`expected.json` keeps the soccer-2v2-7 values under `re_recorded`); the two legacy
no-show records replay unchanged. The table below is of soccer-2v2-5; soccer-2v2-8: `match-L1-s101` 0:1 (the level-1
team wins, 30000 steps), `duel-ref-s1-A` 2:2 (A wins the shoot-out, 31445 steps).

soccer-2v2-5 changed the world again (both feet, D16, 2 x 5 min, the 5 v 5 world merge), so the two match records were
re-recorded from the screening's camera-level batches (the internal screening notes); soccer-2v2-6 (D16 removed) replays
the same commands to the same final step with another score, so their expectations were re-set; `expected.json` keeps
the earlier values under `re_recorded`. `tools/check soccer --stages 3`: 5/5 (2026-10-11).

| case | what | result |
|---|---|---|
| `match-L1-s101` | the reference (seat A) against the level-1 team, seed 101 (screening batch c8) | 2:7, the level-1 team wins, 30115 steps |
| `duel-ref-s1-A` | the reference on both seats, seed 1, A first (screening batch c11) | 4:3, A, 30270 steps |
| `legacy-duel-nop-B`, `legacy-match-nop` | the legacy no-show records (no step) | A wins by no_show; no winner (match) |

Intended rule changes of the core (no_show, abandoned) as before:

| record | legacy | v0.2 |
|---|---|---|
| duel `nop-B`, team `nop-B2` | incomplete, no winner | `no_show`: A wins |
| match `nop` | collected, a valid loss | `no_show`: a valid loss (no winner in a single format) |

## Checks (2026-10-11, soccer-2v2-6)

The construction and screening process (the internal screening notes): stage 1 53/53; the 15 exploit tests 15/15 in
the image; stage 3 (golden) 5/5; B9 (shooting drill) 29/30; World-level gates and camera-level confirmation; model
trials (coach-mode duels Opus 5.5 vs GPT-6 Astra both seat orders, GPT-6.1 SOL vs Astra). Official match levels 2 and 3
(level 3 = the all-forward coach at the reference's speed, a challenge level), level 1 a warm-up. Stage 2 and stages
4-5 at the contract's counts were not run (tens of CPU hours); see the report's §6.5.

## Checks (2026-10-09, soccer-2v2-4, core 0.2; a host with load 25-30 on 32 CPUs)

The match-based checks below (stage 2's matches, the levels, fairness, the B9 numbers above) ran on the branch before
its rebase onto the robot library (#26), where soccer had its own copy of the same limits (a linear torque-speed
envelope and a command rate limiter in bodies/limits.py). The rebased code drives the legs through the library's
`servo.Actuators` / `servo.WalkCommand` with the same numbers: the same model, but not bit-identical in the
envelope's last digits, so the golden cases were re-recorded and the determinism and B9 checks re-run on the final
code: determinism in process and in a fresh-process replay (match, seed 7: 2:1), golden 5/5, the exploit tests 15/15,
the B9 check (840 shots: the same 29/30, 10/840 falls, the same sensitivity table) and the physical keeper (29/30, no
fall). Match outcomes are chaotic in these last digits (the golden match-L1-s101 was 3:2 before the rebase, 0:3
after), so single results, and the levels' 4/9 and 2/5 below, carry a large uncertainty.

- Stage 1: 53/53. Stage 3: 5/5 (the 4 cases above). The 15 exploit tests pass in the sim image (E15 new).
- Stage 2 ran as a sharded queue of the same `core.testkit` code (2-3 worker containers; about 25 minutes per match
  with cameras): observe_is_pure, refuses_bad, fuzz, frame_budget (291 ms of 1000), whitelist declared / enforced /
  no leak, tiebreaks_declared, the 15 exploit tests, solo_quit, prestart_no_show (3 formats), determinism in process
  and in a fresh-process replay (match, seed 7: 0:1), no_draw (all 20 matches of seeds 1-4 of every format and first
  order decided: 18 in regulation, 2 by the shoot-out's coin toss): 50/50 rows pass.
- The reference against the scripted team (match format): level 1 won 4 of 9 (seeds 1-4, 101-141; goals 19:16),
  level 2 won 2 of 5 (seeds 202-242; goals 7:13). soccer-2v2-3's reference won the default configuration; under the
  real limits and the 5 s kick the camera reference is about as strong as the scripted levels (follow-up: retune the
  levels or the reference).
- Fairness (stage 4, duel, the reference on both seats; the same `local.play` as `core.testkit.fairness`): N = 27
  (seeds 1-11, 15, 16 with A first, 1-14 with B first; the contract's 20 per order did not fit the night), first side
  -9.3 pp (95% CI +-18.5), seat A -16.7 pp (+-17.8): no advantage shown, the intervals too wide to rule one out (WARN,
  realtime); 24 decided in regulation, 2 by the shoot-out, 1 by its coin toss; 3.9 goals per match. Seat B's team
  kicked more often (653 against 535 kicks): the world is mirror-symmetric (E12), so a residual seat effect would come
  from the camera images (the sun's direction 0.15, 0.1, -1 is not mirror-symmetric) and the reference's colour
  thresholds; soccer-2v2-3 showed seat A -5.0 pp (+-21.8) with N = 20. Worth a longer run.
- Stage 5 (live through the generated tasks at x10, about an hour per format) was not run for soccer-2v2-4; the match
  format's default configuration (seed 1, level 1) ends 1:1 and goes to the shoot-out's coin toss in process, so the
  oracle's success there is not guaranteed any more.

## Checks of soccer-2v2-3 (2026-10-06, core 0.2.2, a host with load 60-110 on 32 CPUs)

- Stage 1: 48/48. Stage 3: 15/15 (5 cases in `golden/` + the 10 legacy records of the store).
- Stages 2 and 4 ran as a sharded queue of the same code (`core.testkit` functions and `core.local.play`, 2 worker
  containers; the serial check would take about 20 hours, see Core hooks 8): observe_is_pure, refuses_bad,
  frame_budget (277 ms of 1000), whitelist declared / enforced / no leak, tiebreaks_declared, the 14 exploit tests,
  determinism in process and in a fresh-process replay (match, seed 7: 4:2), no_draw (all 20 matches of seeds 1-4 of
  every format and first order decided): all pass.
- Fairness (reference on every seat, team format with its sides A/B, which the core's check does not pass): duel N = 20 (seeds 1-10, both orders), first side -15.0 pp (95% CI +-20.9), seat A -5.0 pp (+-21.8); team N = 20, first side -15.0 pp (+-20.9), seat A1 -5.0 pp (+-21.8): no advantage shown, the intervals too wide to rule one out (WARN); 2 of 40 matches went to the coin toss
  Realtime: an interval wider than 5 pp only warns.
- Stage 5 through Harbor at x10 (the default): match oracle success 1 (won, 3098 s), nop 0; duel oracle success 1
  (B won, 6108 s), nop 0; team oracle success 1 (B won 5:4, valid, deterministic, 15150 steps), nop 0.

## Core hooks soccer needs (not changed here; worked around inside the sport)

1. **Sides in the generated task** (tools/generate.py `sim_env`): the compose file passes no `RO_SIDES`, so the team
   format would be four sides and the team channel would stay off. Workaround: `plugin.py` sets `RO_SIDES` from
   `[formats.team] sides` when core.serve imports it (before it reads the environment). The generator should pass
   `[formats.F] sides`.
2. (done in main a75144ce: the generator passes `RCB_SLOWDOWN`, default `[timing] slowdown` = 10.)
3. **Fairness and sides** (core/testkit.py `fairness`): its MatchConfig has no `sides` and the fair share is
   1 / (number of seats): the team format is judged as four sides (25 % each). It should pass `[formats.F] sides` and
   count sides. `plugin.py` ranks the winning team's seats first when it gets no sides, so the check runs, but its
   team-format verdict is wrong.
4. **Several acts per tick of a built-in player** (core/local.py `play`, core/client.py `play_realtime`): one body per
   call, so a two-robot seat commands one robot per tick (the reference alternates); a list of bodies (one per entity)
   would match what a model's program can do over HTTP.
5. **Team channel for built-in players**: neither the in-process loop nor the HTTP client loop lets a built-in player
   `say`; the reference in the team format plays without its teammate's ball estimates (the legacy reference sent
   one every 0.25 game s). A `say` return (or a `messages()` hook) is needed.
6. **Team channel limits**: the core has one message per `min_interval_s` and a per-match cap; HSL Law 3 / the legacy
   service had a rate per game second plus a separate budget while the world is frozen (20 per review), and a
   channel-off control condition (`TEAM_CHANNEL=off`). Frozen phases now allow one message per seat.
7. **Earlier frames in an observation**: `render_state()` gives one world state per observation, so the legacy pair
   of frames 0.2 s apart cannot be drawn; a per-camera state (or a time offset per camera) would bring it back.
8. **The generic suite's cost** (core/testkit.py): the in-process matches render every seat's cameras every 5
   control steps (about 3000 views per match), so one soccer match takes 12-25 minutes of CPU and `no_draw` plays 20
   of them (seeds 1-4 of every format and first order) plus the fairness matches. A per-sport budget (seeds, a shorter
   test configuration, a render interval) is needed; until then stages 2 and 4 were run as a sharded queue of the
   same testkit / local.play code (below).
9. **Single-format session end**: settled by core 0.2.6 (core rule 6): a session that ends mid-match is a valid loss
   (`abandoned`), the legacy F6 outcome.
10. **Render threads vs pids_limit** (tools/generate.py compose: `pids_limit: 256` for the sim): Mesa's llvmpipe
    starts one thread per host CPU in each render worker, so the team format's four camera workers on a 32-CPU host
    hit the limit ("Cannot fork"). Workaround: `plugin.py` sets `LP_NUM_THREADS=2` (the images are the same). The
    generator (or the core's camera worker) should set it.
11. **Instruction text** (tools/generate.py `instruction`): written for one action per player and turn-based reviews
    ("after each of your actions ... game ready", `wait {"timeout_s"}`, "seat A or B"); a realtime / multi-entity /
    team-channel variant is needed (the rules section, from `[spec]`, is right).

## Overhead formats (2026-10-13; soccer-2v2-11 only)

`match_overhead` and `duel_overhead` (match and duel with two fixed overhead cameras, 6.0 m up, 40 ms late, instead of
the head cameras; `overhead.py`, the internal screening notes) belong to soccer-2v2-11 and are not declared in
soccer-rc-1 (user decision 2026-10-17); `overhead.py` and the plugin's overhead path stay, unused, for a later revision
(their camera layout is for the 10 x 7 m pitch).

## RL opponent (level 4 / built-in seat, 2026-10-16; not an official level; soccer-2v2-11 only: at 3 v 3 soccer.RL_LEVELS is empty)

A stronger opponent than the scripted levels, trained with reinforcement learning (`rl_opponent.py`, weights
`rl/v2/actor.npz`, 0.4 MB). Levels 1-3, the official configurations and the golden replays are unchanged.

- **What it controls.** Every 0.2 s (10 control steps) a fixed-weight MLP (87 inputs, 2 x 256 tanh, NumPy float64,
  greedy) picks one of twelve skills for each of its two robots, ordered by role: the lead (the robot that plays the
  ball: lower distance to the ball, + 0.7 m when ahead of it; switched when the other is 1 m better and the lead has
  held 5 s, or at once when the lead is down) and the other one. Skills: `rush` (a fast striker: behind the ball on
  the line to the goal at up to the walking command's full range, the full-power in-walk kick while walking in,
  yielding to opponents) and `cover` (on the line ball -> own goal near the goal line, clearing a ball that comes
  close), after the controller GPT-6 Astra wrote in the 2026-10-16 precheck; and the scripted planner's skills
  (`soccer.plan_robot` with the level-3 parameters): `strike`, `strike_left` / `strike_right`, `strike_fast`,
  `dribble`, `support`, `defend`, `block`, `mark`, `press`. So the RL opponent sends only `walk` / `stand` / `kick`
  commands within the same limits as every player. Kick-offs before the ball is in play and the shoot-out follow the
  scripted team's rules.
- **What it reads.** The true state (`World.truth`: ball, robots; plus the robots' velocities), like the scripted levels.
- **Where it plays.** `match` / `team_match` with `RCB_LEVEL=4` (`soccer.make_coach`), or as a built-in seat of the
  duel (`rl_seat.RLOpponent`, `uses_truth`: the core gives it `SoccerMatch.builtin_truth(seat)`, never served
  over HTTP; one command per call: a kick first, else the lead robot's; it imports the simulator, so it is not an
  oracle).
- **Training** (scripts not in this repository): PPO in the real `soccer.World` (the same physics, limits, referee and
  match length), through the built-in seat's own path (a call every 3-5 control steps, one command per call, applied
  at the next step), learner team A or B at random; opponents: the truth-state port of Astra's controller (55 %),
  level 3 and two level-3 variants (positional, a goal keeper), level 2, and snapshots of itself (league); reward =
  goals +-1, ball progress toward the opponents' goal (0.3 x dx / 5 m), -0.02 per own fall, -0.1 per own penalty;
  114 CPU workers, 2.3 h.
- **History.** v1 (2026-10-16 morning, ten planner skills only, trained against levels 2-3) beat level 3 by 70 % but
  lost 2:12 to GPT-6 Astra on the exported duel: the planner it schedules is far weaker than a fast striker with
  in-walk kicks (Astra's controller, ported to the true state, beats level 3 by about 8 goals). v2 adds those skills.
- **Checks**: report `rlopp` in the review reader; same-seed matches replay to the same `state_sha` in fresh processes;
  `tests/test_soccer.py test_rl_opponent`.

### Level 5: the joint-level RL opponent (2026-10-17; not an official level)

The opponent of the joint-level match (Agent as Robotics Engineer) that is itself trained at the joint level
(`rl_joint.py`, `RCB_LEVEL=5`; level 4 = the skill-level RL opponent above, unchanged). Its two robots are under
joint control like the agent's (12 joint targets per robot every control step through the world's row limiter, PD
and motor model; no walking policy, no kick skills).

- **Low level, trained by us**: an omnidirectional walking policy (`rl/joint/v1/gait.npz`, 0.8 MB; 47 inputs:
  projected gravity, body angular velocity, the velocity command, joint positions and velocities, the last action, a
  gait clock; 12 outputs, row = Booster's stance + 0.6 a) trained with rsl_rl PPO on the joint level's GPU world
  (`tools/pilots/soccer_joint/train_mjlab/hum_mjlab.py`: the row limiter, PD, real T1 motors, soccer-2v2-11 contact, the v4
  hidden dynamics and latency, pushes) for 5000 iterations x 8192 environments x 24 steps (about 1 billion steps, about
  12 times what an agent's 2 h GPU session used); command ranges vx -0.8..1.6 m/s, vy +-0.7 m/s, wz +-1.6 rad/s. On the
  CPU match world it walks 0.97 m/s at a 1.0 command and 1.31 at 1.4 without a fall.
- **Team plan** (tuned against the frozen v5 GPU-tier programs on CPU): the lead robot (Astra's cost, with hysteresis)
  gets behind the ball and walks through it toward the goal (the dribble); the other stands 1.0 m goal side of the ball
  on its line to the own goal; both yield to opponents and keep off the boards; kick-off and shoot-out roles.
- **Strategy layer, trained by us (v2, `rl/joint/v2/plan.npz`)**: every 0.2 s a tanh MLP (70 inputs: the ball, own
  robots in role order with their current skills, the opponents, score / clock / kick-off) picks one of eight skills
  for each robot (rush, rush left / right, mid, mid far, cover, press, forward); trained with PPO on the CPU match
  world (league: the three frozen v5 GPU-tier programs as team A through the joint level's action layer, level 3, the
  plain plan and snapshots of itself), starting from the tuned plan (lead rush, other mid). v1 (`rl/joint/v1`, the
  plan without the layer): the programs win 36-43 %; v2 on the same seeds: 30 % (mid-training check, 90 matches).
- Inference: NumPy float64 on the CPU inside the sim service, deterministic (same seed, same `state_sha`).
- `RLJ_VARIANT` (environment) changes plan parameters for tuning experiments only; tasks never set it.
