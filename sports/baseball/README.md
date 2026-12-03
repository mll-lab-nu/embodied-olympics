# baseball: robot baseball by Unitree G1 humanoids

Five a side of the robot library's Unitree G1 (`bodies/unitree_g1`: real joint, speed and motor limits through the
library's servo, self-collision on) play baseball on Little League's diamond: bases 18.29 m apart, the fence at 61 m,
the pitcher 6.5 m from the plate (set by the pitch's flight time). The fielding side's pitcher, catcher, first baseman,
shortstop and centre fielder (youth gloves, a Dex3-1 throwing hand) play against the batting side's lineup b1-b5 (the
batter with a youth bat; the runners on the bases are robots). The rules are Little League Majors over MLB's Official
Baseball Rules 2026 (`rules.py`), with the deviations D1-D21 of `sport.toml`. The released tasks are Engineer tasks
(open robot control at the joint level): format `match` (one side against the official opponent, levels 1-3) and
format `duel` (two players), each fresh and persistent.

## Tasks

The committed Tasks of this sport, all on the Engineer track, and the board each one is ranked on (README,
"The 18 sports"). An unranked variant plays the same way, but no board ranks it.

| Task (directory under `tasks/`) | Task key | Board |
|---|---|---|
| `baseball-duel-engineer-persistent-standard` | `baseball-duel-engineer-persistent` | Continual board |
| `baseball-duel-engineer-standard` | `baseball-duel-engineer` | Episodic board |
| `baseball-match-engineer-persistent-standard` | `baseball-match-engineer-persistent` | unranked variant |
| `baseball-match-engineer-standard` | `baseball-match-engineer` | unranked variant |

One match with the built-in reference player in every seat (Docker; machine and images: docs/QUICKSTART.md):

```bash
./eo run --task baseball-duel-engineer --entry oracle
```

A Continual series on a persistent Task: `./eo series` (tools/continual/README.md). Athlete-track Tasks
(the skill layer, unranked) are not committed; `python3 tools/generate.py ensure <task key>` writes one into
`build/tasks/` on demand.

## Rules and formats

- Two innings. A half-inning ends at 3 outs, the 5th run, its 32nd pitch or 745 s of match time.
- Level after two innings: up to 2 extra innings, each half begun with a runner on second (Little League's
  tournament tie-breaker); still level: more hits, then fewer walks, then a drawing of lots.
- A robot over the power cap commits a foul (`[spec] power`). Delay of game, a hit batter, a ball slipping from the
  pitcher's hand and the other deviations are D1-D21.
- Real time (`[timing] slowdown = 1`), 2 h of preparation, a review of up to 120 s between half-innings; at most
  8 half-innings (`[termination]`).
- Score (`[score]`): the run margin, from -10 to 10; a forfeit counts -10.

## Interface

- Observation (`[observation]`): the referee's information, the side's own robots and the stations. Cameras: the head
  camera of each of the side's G1s (the real G1's RealSense D435i colour camera, fixed on the trunk) and the
  broadcast's two fixed cameras (behind the backstop and behind the pitcher); every frame is 2 control steps old.
- Engineer (`[modes.low]`): open robot control. The program drives every joint of its robots (its own gains and
  feed-forward torques through the open-control arbiter, 20 ms control steps); there is no walking policy, so the
  program walks and runs the legs too. The seat toolkit (`seat/toolkit.toml`) holds the robot models, a robot-only
  simulator (`seat/lib/robot_sim.py`) and the GPU training kit (`[seat.low.train_kit]`).
- Athlete (`[modes.high]`, no task in this release): the platform's skills move, glove, scoop, crouch, stand, align,
  throw, pitch, swing and bail (`skill_api.py`).

## Files

| File | Part | What it is |
|---|---|---|
| `sport.toml` | declarations | rules and deviations, formats, modes, timing, observation, spec, tiebreaks, exploits, players |
| `plugin.py` | contract | `SPORT`: the action layers (high: `skills.py`; low: `lowcmd.py`, open robot control), the scene, the players |
| `match.py` | world, referee | the stages of a pitch, the robots' slots and placing, the rules engine's decisions acted on, the reviews between half-innings, observation, cameras, `apply` |
| `field.py` | world | the field's geometry (diamond, plate, zone, boxes, fence, backstop, the infield, the play area; where fielders may stand: D11) |
| `robots.py`, `scene.py`, `scenery.py`, `robot_model.py` | world | the nine G1 slots with the bat, gloves and hands; the MJCF and its contact bits; the park's looks (visual only); the players' model builder |
| `world.py`, `g1team.py`, `simplify.py` | world | MuJoCo stepping (2 ms physics, 20 ms control), the arbiters (a low-level player's: OpenArbiter), parked slots, the bat's slot, falls; the physics-step setting |
| `ball.py`, `hands.py` | world | the ball's flight and the bat's impulse; the gloves' catches and holds, the transfer to the throwing hand, its releases |
| `walkplan.py`, `navigate.py`, `waiting.py` | world | walk_plan, goal navigation and k0 queueing (the same in every G1 sport) |
| `referee.py`, `rules.py` | referee | the umpire: the world's physics as the rules engine's events (the pitch, the batted ball, the runners' bases, force, tag, contact, out of play, time); the rules engine (pure Python): counts, outs, runners, runs, the game |
| `skills.py`, `lowcmd.py`, `avoid.py` | actions | the high level's skills and their lowering; the low level's commands; walking around the other robots |
| `batting.py`, `throwing.py`, `fielding.py`, `catching.py`, `receiving.py` | actions | the platform's swing, throws (the pitcher's and a fielder's; the quick throw after fielding, `throwing.quick_throw`: a glove sling aimed closed-loop, in the air or on one hop), fielding moves (reach, crouch and scoop), the scripted catcher's catch and the receiver's catch at a base |
| `calibrate.py`, `poses.py` | developer tools | the CMA-ES calibrations in the world and the ready, set and crouch poses |
| `swings*.json`, `throws*.json`, `bail*.json`, `catcher*.npz`, `receiver.npz` | data | the calibrated tables (per physics / control step where suffixed) |
| `scripted.py`, `tactics.py` | official opponent | `scripted.make`: levels 1-2 peers (`PeerTeam`, D13), level 3 the privileged top level (D14); their tactics |
| `runner/` | official opponent | the platform's legs-only walking-and-running policy for the G1 (the scripted team's legs and the oracle's) |
| `b9.py` | B9 | the upper-bound pitcher and batter (robot and mode rule 2); the match's pitch scatter (D9) |
| `skill_api.py` | contracts | the skills' contracts (`[modes.high]`; the low level implements `pitch` and `swing`) |
| `builtin_players.py`, `reference_check.py` | players | the camera-only reference (and the low level's oracle, `OpenReference`) and a random check player; stage 5's reference check |
| `practice_player/` | practice player | the black-box practice partner (`partner.py`), its fitted motions and leg policy (`fit.py`, `motions*.json`, `legs_v1.npz`) |
| `devworld.py` | practice | the practice world: the match's world with two sides and no scripted team |
| `lowlevel/`, `seat/` | low level | the skill evaluator (an optional diagnostic) and its world, the reference and boundary skills, the public cases; the seat's toolkit: robot models, robot-only physics, GPU twins and parity checks, the manifest |
| `screen/` | screening | model-free screening: the variants (`hooks.py`), the opponents' strength (`opponents.py`), the levels' ladder (`ladder.py`), the sight fit (`fit_sight.py`), skill necessity |
| `grade.py` | reward fields | `evaluate(final)` |
| `series_stats.py`, `retest.toml`, `retest_metrics.py` | persistent series | the previous-match feed; the Checkpoint Evaluation's metrics |
| `models/`, `scene/` | looks | camera-only simplified G1 meshes (`models/NOTICE.md`); the venue's textures |
| `golden/`, `fullload.json`, `seed_commitments.json` | records | the golden replay; the full-load measurement; the hidden seed commitments |
| `tests/` | tests | the exploits, B9, the scatter, the glove (D7), stations and contact (D11, D12), the umpire's events, the slots, `rules.py`, the opponents' parameters |

## Running its checks

```
PYTHON=python3.11 tools/check baseball            # every stage
python3 tools/golden.py replay baseball            # the golden replay (up to 2700 s a case)
python3 tools/play_local.py baseball --format match --seed 1
```

## Known limitations

Fielding does not pass the skill-necessity gate (fielders at their stations catch line drives passively), and the
capabilities a2, a4 and b2 are not kept (0/3, 1/3, 0/3 levels). Stage 5's camera evidence is a model's registered win
at level 1 (3:1, `sport.toml` `[[reference.camera_wins]]`); the camera reference itself wins level 1 in 2 of 5.

## The official levels and their ladder

Three official levels, L1 < L2 < L3 (`scripted.py`); the practice player is a separate, non-official tier.

| Level | Program |
|---|---|
| L1 | PeerTeam (sight 3.0, 5 looks, 1.0 m/s) |
| L2 | PeerTeam (sight 1.8, 4 looks, 1.5 m/s) |
| L3 | Privileged: the true state and your commands (D14) |

The ladder (`screen/ladder.py`, portable float mode): the official opponent as the platform seat, a level on seat A at
the low level; fresh seeds 9001-9024 (the practice player 9101-9120), seats and batting order alternated; Wilson 95 %
on the wins, a match bootstrap on the share of runs.

| Pairing | Matches | Wins of the first | Wilson 95 % | Run share of the first | Bootstrap 95 % |
|---|---|---|---|---|---|
| L2 vs L1 | 24 | 22 | [0.74, 0.98] | 0.66 | [0.61, 0.73] |
| L3 vs L2 | 24 | 24 | [0.86, 1.00] | 0.56 | [0.54, 0.58] |
| practice player vs L1 | 20 | 20 | [0.84, 1.00] | 0.92 | [0.86, 0.97] |
| practice player vs L2 | 20 | 20 | [0.84, 1.00] | 0.65 | [0.60, 0.72] |
| practice player vs L3 | 80 | 76 | [0.88, 0.98] | — | — |

The last row: seeds 1-40, both batting orders. The truth reference against the levels (seeds 1-40, the reference bats
first): L1 24/40 (Wilson [0.45, 0.74], run share 0.57), L2 0/40 ([0, 0.09], 0.42), L3 0/40 ([0, 0.09], 0.00). The
practice player (mode strong) beats every level.

## The official opponent and the practice player (not in the seats' files)

`sport.toml` is in every seat's practice tree, so it says only what the platform's players see, how they act and their
level (D13, D14, `[spec] opponent`). How they decide is here: this README is never in the simulator, the seat image or
the practice tree (`tools/sportlib.py` NOT_IN_SIM).

### The levels' parameters

`scripted.py` SIGHT, NEED, LEVELS and RUNNER; `tests/test_opponents.py` checks them. `run_speed_m_s` is the runner's
forward speed; every level's legs are the same runner.

```toml
[formats.match.level_params]
L1 = { sight_noise_px = 1.8, pitch_looks = 5, pitch_delay_s = 2.0, pitch_speeds_m_s = [8.0, 9.0], spots = "quadrants", chase = 0.0, aim_spread_m = 0.12, release_scatter = "D9", swing_time_err_s = 0.06, swing_height_err_m = 0.06, swings_at = [0.6, 0.4], learns = false, extra_bases = false, run_speed_m_s = 1.0, throw = "table" }
L2 = { sight_noise_px = 1.08, pitch_looks = 4, pitch_delay_s = 1.5, pitch_speeds_m_s = [8.0, 9.5], spots = "quadrants", chase = 0.0, aim_spread_m = 0.06, release_scatter = "D9", swing_time_err_s = 0.005, swing_height_err_m = 0.01, swings_at = [0.95, 0.1], learns = true, extra_bases = true, run_speed_m_s = 1.5, throw = "quick" }
L3 = { sight = "truth", pitch_delay_s = 1.0, pitch_speeds_m_s = [8.5, 9.5, 10.5], spots = "edges", chase = 0.6, aim_spread_m = 0.0, release_scatter = "cancelled", swing_time_err_s = 0.0, swing_height_err_m = 0.0, swings_at = [1.0, 0.0], learns = true, extra_bases = true, run_speed_m_s = 2.5, reads_commands = true , throw = "quick" }
```

### Levels 1 and 2: peers (D13)

- Played as a platform seat (`[platform_seat]`: a program in a process of its own, sent the world after every step).
- Sight: no image is drawn. A look every 50 ms at the ball as it was 20 ms before (2 control steps, the camera
  latency): the ball's centre projected into the broadcast and centre-field cameras, each image point moved by Gaussian
  noise of s x 0.6 px (s = 3.0 for L1, 1.8 for L2), lost outside the image, when the ball is under 1.6 px across, or by
  chance (12 % per camera), then triangulated as the camera reference does (two rays that pass within 5 cm of each
  other in a pitch's flight, 15 cm after it; else, after the pitch, the broadcast ray's point on the ground), 1.3 cm
  high, 1 % of the looks off by N(0, 0.5 m) per axis. Fitted to the camera reference's looks at pitches (6 matches,
  1655 looks: seen 77 %, median error 1.0 / 0.3 / 1.5 cm; the model 78 %, 1.1 / 0.5 / 1.3 cm; `screen/fit_sight.py`).
  Each level fits the ball's flight from its own looks.
- It reads the referee's information and its own robots' state, never yours: a runner is where the referee's bases put
  it, the batter-runner assumed at 0.8 m/s along the line from the contact.
- Interface: every command through the players' low-level interface (the same schema and checks, in effect at the next
  control step), its robots on the players' open-control arbiter. Its glove's reach comes from its own inverse
  kinematics, sent as plans; its pitches, swings, catches and throws are the platform's calibrated motions computed in
  its own program. Its legs go to its walker once the robot is steady: pelvis tilt under 0.30 rad and turning slower
  than 1.0 rad/s for 3 control steps running (at most 1 s after it asked); measured over 12 matches' 40 000 steps:
  tilt 0.21 rad median, 0.27 p95; turning 0.04 rad/s median, 0.79 p99; hand-offs waited 0.15 s median, 0.4 s p90
  (`screen/handoff.py`).
- Exceptions: its legs walk on the platform's runner (D6, the same at every level); the runner's pelvis is lowered to
  0.55 m before a scoop's crouch; its batter, pitcher and catcher are placed with their legs held at their angles at
  the caps (the stance its motions were calibrated in).
- The levels differ in sight, in the looks of a pitch they wait for before a swing or a catch, in pitching (speeds,
  spots, aim spread), batting (timing and height errors, the share of strikes and of balls they swing at), base
  running, the fielders' throw (L1 the calibrated side-arm throw; L2 the quick throw) and speed (the table above).

### Level 3: privileged (D14)

- Played as a platform seat as the peers are. It knows the ball's true state (position, velocity, spin) and every
  robot's, yours too, 2 control steps old.
- It reads your commands 2 control steps after they take effect: when your batter's latest joint rows, sent before its
  pitch, run on past it and turn the waist by 0.5 rad or more (a committed swing), it throws its chase pitch (low and
  away, under the zone), except at three balls; after 2 such reads that your batter did not swing at, it no longer
  believes the read (exploit E6).
- Its release scatter (D9) is cancelled, so its pitches and throws leave as aimed. Its batter has no timing or height
  error and swings at every strike it reads and at no ball. It throws the quick throw.
- Its legs walk on the platform's runner at 2.5 m/s forwards, 1.0 m/s sideways and 1.57 rad/s turning. It uses the
  platform's skills (its reach by the platform's inverse kinematics, the pelvis lowered before a scoop) unchecked by
  your interface, on the same open-control arbiter as yours.
- Its physics are the peers': the same G1 model, limits and servo, the same power audit; no GPU-trained part.

### The practice player

What it reads: mode strong reads its own side's ground truth of the ball (`game.practice_truth`: position, velocity,
holder; truth_state) and the whitelisted state, no camera images: the pitch's flight from the true states (their
fitted lift too) for its swings, its catcher's glove and its pitcher's aim correction, the batted ball for its runners.
Mode l1 reads the cameras (the two fixed ones for the pitch, the head cameras for a batted ball) and the whitelisted
state.

How it plays: pitches from a fitted table (strong: four spots along the zone's away edge, 51 % strikes to the
reference, 49 % to level 3; l1: the zone's middle); swings from a recorded table (strong: refitted at 20 ms control
steps from the ready pose, 41 of its 74 with the arms down early for low pitches, a contact of at least 8 m/s, at
pitches up to 0.15 m outside the zone); its runners on its own leg policy at 50 Hz (strong: a runner advances only
when forced and keeps off the free batted ball's way; l1: also when the batted ball is 0.6 base paths from the next
base). It never fields a batted ball (its fielders keep off the base paths). Mode strong's act takes 1.7 ms on
average, at most 68 ms of one core (against level 3); 0 refused in 80 matches, 0 faults.

## Revision history

- `baseball-g1-1`: the kinematic swing rig replaced.
- `baseball-g1-2`: the low level (Engineer track) is open robot control.
- `baseball-g1-3` (2026-10-21): the 5-a-side game (nine robot slots: five defence, four offence, the slots not in the
  game parked), Little League Majors rules, two innings.
- `baseball-g1-4` (2026-10-22): gains within the caps and feed-forward torques; FALCON the players' walker, the runner
  the scripted team's; batter, pitcher and catcher placed with their legs held, the catcher crouched and forward; the
  support-based fall; the half-inning's time limit; slowdown 5; a power meter.
- `baseball-g1-5` (2026-10-23): the official opponent's peer levels (D13) and a privileged level (D14), on runner v2;
  D9 the release's timing (1.5 ms); the released ball clear of its robot's glove and hands for 0.1 s; the quick throw;
  a fallen robot's motors in the damping state (D15).
- `baseball-g1-6` (2026-10-29): the players' cameras as the real G1's (the D435i colour camera on the trunk).
- `baseball-g1-7` (2026-10-30): the centre-field camera back as the broadcast's second camera; a pitch touching the
  batter by OBR 5.05(b)(2) (D12).
- `baseball-g1-8` (2026-10-30): delay of game (D10, OBR 7.03(a)(2)); a ball slipping from the pitcher's hand (D17); the
  top level's read of a committed swing not at three balls nor after 2 false reads (D14); the hit batter (D18).
- `baseball-g1-9` (2026-10-31): delay of game from the 4th in a row awards the batter first base; the match is played
  to its end.
- `baseball-g1-10` (2026-10-31): the platform's batters bail from a pitch out of the zone that would meet their body.
- `baseball-g1-11` (2026-11-01): real time, stream cameras, no walking policy at the low level, joint sensing, the
  implicit PD; 2 ms physics with the elliptic friction cone; the power-cap fouls; a tie goes to fewer walks.
- `baseball-g1-12` (2026-11-03): Little League's five-run rule and tournament tie-breaker (5 runs, 32 pitches, up to 2
  extra innings with a runner on second).
- `baseball-g1-13` (2026-11-03): Little League's field size: bases 18.29 m, the fence 61 m, the backstop 7.62 m (D1).
- `baseball-g1-14` (2026-11-06): the match plays as in g1-13 (the golden cases replay unchanged); the persistent duel
  task; the toolkit's control step 20 ms; the field twin's falls follow the match's support rule.
- `baseball-g1-15` (2026-11-06): three official levels. g1-14's L1 and L2 are unchanged; g1-14's L3 (a peer with the
  camera reference's sight 1.0, 3 looks, 2.0 m/s) is dropped; g1-14's privileged L4 is now L3. No program changed;
  the golden case is re-recorded against L2.
