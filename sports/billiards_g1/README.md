# billiards_g1: 8-ball played by a Unitree G1

One rack of American 8-ball on a 7-ft pool table, with the cue in the hands of the robot library's Unitree G1. The
game, set out below and in `sport.toml`, comes from an earlier billiards sport of the project (revision billiards-3,
not part of this release): the WPA Rules of Play (section 4, 8-Ball, with the general rules of
section 1 and the fouls of section 3), the 60-shot limit, the scores, the clocks and the fairness configuration; what
this sport adds is the stroke and the camera. Engineer track only: the player controls the robot's joints and sees the
table only through the robot's head camera. Released Tasks: `billiards_g1-eightball-engineer-standard` (against the
scripted opponent, levels 1-3), `billiards_g1-duel-engineer-standard` and `billiards_g1-duel-engineer-persistent-standard`.
The deviations D1-D22 are in `sport.toml` `[[deviations]]`, the declared asymmetries of level 3 in BP1-BP3. Physics:
MuJoCo 3.3.7 for the stroke and the camera, pooltool 0.6.0 for the table; image
`ghcr.io/mll-lab-nu/eai-olympiad-billiards-g1` (`tools/images/olympiad-billiards-g1`). Revision `billiards_g1-12`.

## Tasks

The committed Tasks of this sport, all on the Engineer track, and the board each one is ranked on (README,
"The 18 sports"). An unranked variant plays the same way, but no board ranks it.

| Task (directory under `tasks/`) | Task key | Board |
|---|---|---|
| `billiards_g1-duel-engineer-persistent-standard` | `billiards-g1-duel-engineer-persistent` | Continual board |
| `billiards_g1-duel-engineer-standard` | `billiards-g1-duel-engineer` | Episodic board |
| `billiards_g1-eightball-engineer-standard` | `billiards-g1-eightball-engineer` | unranked variant |

One match with the built-in reference player in every seat (Docker; machine and images: docs/QUICKSTART.md):

```bash
./eo run --task billiards-g1-duel-engineer --entry oracle
```

A Continual series on a persistent Task: `./eo series` (tools/continual/README.md). Athlete-track Tasks
(the skill layer, unranked) are not committed; `python3 tools/generate.py ensure <task key>` writes one into
`build/tasks/` on demand.

## Rules and formats

| | |
|---|---|
| The game | break, then call every shot (a ball and a pocket, or safety; D5), clear your group (solids or stripes) and pot the 8 into the called pocket. Break deviations: D1-D4; who breaks is a coin toss drawn from the seed (D9), at every level and in the duel |
| Shot limit (D8) | 60 shots each; a player who has used all 60 passes; when both have, the player with fewer balls left in its group wins (an open table counts as 7), then the player with more chess-clock time left |
| Clocks (D22) | each shot within 120 s of the shooter's own chess clock (the review inside), else a foul and the other player has ball in hand; the chess clock is 7200 s (60 shots x 120 s); running out of it loses the match. The scripted opponent's clock never runs, so a tie at the shot limit goes to it |
| Stroke fouls (D15, D16, D21) | a ball the robot, its cue or its bridge touches before the tip meets the cue ball is a foul (WPA 3.6); a stroke that has not reached the cue ball 15 s after the robot starts, or a fall, is a foul (the shot clock, WPA 3.14); every stroke is two-handed: at contact the cue must lie in the bridge's V and the bridge on the table |
| The strike (D6, D13, D14, D17, D18) | the cue's elevation is the robot's, measured at contact; a contact farther than 0.5 ball radii from the centre is played with the offset clipped to 0.5 (no miscue); the strike is instantaneous; the table clips the cue's speed at contact at 7 m/s; billiards' execution scatter (aim 0.06 deg, speed 2 %, tip offset 0.01 radii, 1 sigma; the n-th shot of the game gets the same draw) is drawn on the measured state |
| Void shots (D10) | a shot pooltool cannot resolve is simulated again with the aim nudged by 0.001 degree steps; at most 20 void shots a player a game, the next one a counted foul |
| Robot (D11, D12, D19, D20) | the G1 (1.32 m, no fingers) with the cue in its right grip; no walking: it is teleported to a legal stance on the floor outside the table; no hands: bridge and grip are tool mounts |
| Formats | `eightball`: seat A against the scripted opponent (levels 1-3); `duel`: seat A against seat B |
| Score | success = winning the rack; the continuous score is `ball_share` (your group's balls down, plus 1 for the winner, over the same for both players) |
| Seat | a CPU sport (`[pool] gpus = 0`; the training kit runs on the CPU); 2 h of preparation; agent limits 20 700 s (eightball), 26 400 s (duel), 26 800 s (persistent duel) |

## The stroke and the camera

**Two physics.** Each shot the robot is teleported to a legal stance, bends and strokes in MuJoCo (`stage.py`). Where
the cue tip meets the cue ball the cue's state is measured (speed, direction, elevation, tip offset: pooltool's V0,
phi, theta, a, b) and pooltool plays the table from it (`eightball.Game.shoot` through `Game.execute`).

**The player's stroke (open joint control).** One act per turn, `stroke`: the stance (teleported), the bridge, and the
stroke as joint commands for the arbiter, at most 1500 rows at 10 ms (15 s) (q targets, and optionally qd, tau, kp,
kd), in compact columns (`stroke_codec.py`, at most 60 KiB per request). It is played whole, open loop, in the same
stroke stage the seat's toolkit has (`/opt/robot/stage.py`, bit for bit); the platform's stroke skill (`skill.py`, the
reach models, the calibration) is private. The toolkit's table batch (`seat/table_batch.py`) plays shots by the match's
own table and rules in a pool of CPU processes (60 shots in about 4.5 s on 8 processes).

**The camera.** A player's only image is its G1's head camera (`head_left`): the real G1's RealSense D435i colour
stream, 1280 x 720, 69.4 x 42.5 deg, fixed on the trunk where Unitree's URDF has it, tilted 47.6 deg down; drawn by
MuJoCo in the stroke stage's world dressed as a light arena (`headcam.py`: the table as in the match, a carpet, a light
canopy, a dark hall). An observation without a query shows the view from where the robot stands. A look,
`{"x", "y", "yaw"[, "q"][, "bridge"]}`, places the robot kinematically where a stroke may stand, optionally posed at its
29 joint angles (feet kept); at most 12 per seat and shot; it changes nothing in the match. Each image carries its
camera's pose and intrinsics. `render.py` (billiards' top view) draws only for spectators.

| Part | What |
|---|---|
| robot | the library's G1 (29 DOF, no fingers), driven only through its joint arbiter (`bodies/control/arbiter.py`) |
| cue | pooltool's (1.47 m, 0.567 kg), in the right hand: welded while carried, a pivot at the grip point (MuJoCo connect, `stage.PIVOT`) once it lies in the bridge's V; the bridge aims it |
| bridges (the player's choice) | `cloth`: a closed bridge on the cloth (a V-guide on a taller block); `hand`: the same V-guide on the rail top; both played in a player's stance (the left foot 22 cm ahead of the right, knees bent, the trunk leaning at most 55 deg from vertical) with a pendulum stroke; `rest`: a mechanical bridge (WPA 1.4(c); 1.2 m, 0.25 kg, head friction 0.35 on the cloth) with an arm-push stroke; all held by a cradle on the left wrist (D19) |
| reach | share of (cue-ball position, direction) pairs (5 cm cells x 5 deg) a bridge plays on the empty table: the cloth 15.6 %, the hand 12.5 %, the rest 54.1 %; `/spec robot.bridges.reach` is the table |
| speed | the platform skill's reliable range is 0.3-1.75 m/s; a seat's own plan is limited only by the robot's limits (the table clips at 7 m/s). A bridge's cap in the skill (its fastest stroke with >= 90 % of planned strokes landing): cloth 1.5, hand 1.5 (1.3: 23/23, 1.5: 16/16, 1.75: 16/18), rest 1.3 (20/23 at 1.3 and 1.5) |
| break | the skill's cloth strokes up to 1.75 m/s on a full rack; from (W/2, 0.35) at 1.75: 19/40 racks break legally, 0/40 pot a ball; the hand from (W/2, 0.15) at 1.48 m/s: 6/40 legal |
| accuracy | of 156 planned random shots (3 seeds x 60, 24 more refused) 138 land within 0.5 deg, 5 % speed, 0.15 tip offset (88 %; cloth 31/35, hand 32/35, rest 75/86) |
| feasibility | of 8267 turns in play, 7826 (94.7 %, CI 94.2-95.1 %) have a geometrically playable legal first hit; the whole-body planner confirms 6487 of those (82.9 %), so 78.5 % of all turns (`screen/b9.py`, `tests/b9_record.json`) |

**Known limits.** The platform's skill rarely pots on the break (0/40) and strokes slower than a human (1.5 m/s, the
break 1.75); many of the table's (position, direction) pairs cannot be played by any bridge (the rest, the widest,
plays 54.1 % on the empty table), so players must choose other shots; each stroke costs about 1.5 s of computation
(not on the players' clocks); a cue ball in a corner no bridge reaches; from the head camera a tight rack hides about
half its balls. MuJoCo's default friction 1.0 made the rest's head stick and jump; real values are used.

## The platform's opponent (not given to seats)

Seats see the opponent as a black box: `[spec] eightball_format` says only what it observes, how it acts and its
level. The code: `eightball_opponent.py` (`LEVELS`, `opponent_decision`, `trial_decision`, `read_error`; private) and
`eightball.py` (`Match.decide`); neither the seat's copy (`seat/eightball.py`, made by `seat/make_twin.py`) nor the
practice sandbox holds `eightball_opponent.py`.

- **Levels 1 and 2 are peers**: each turn four looks with the same head camera (the middle of each side and each end,
  facing the table's centre), the balls found by the platform's detector (`lowlevel/reference/perceive.py`: each
  ball's centre fitted to its outline against the cloth, back-projected; per ball the look where it is nearest and not
  occluded; a ball no look shows is not on the table they plan on), and the robot strokes for them at the table they
  perceive. A stroke the platform cannot stroke is decided again, at most 3 times, then it is a shot-clock foul.
- **Level 3 is privileged** (BP1-BP3): the true positions, the platform's stroke planning on the true table, a finer
  aim, and before each shot its best candidates (at most 6) stroked for real on the true table; each trial scores the
  measured stroke at five fixed scatter points (none, and one sigma either way in aim and in speed). It reads the
  player's strokes: after each shot the call and the cue direction the joint command produced give the player's aim
  error (`read_error`), with which it judges the table its trials leave.
- **Every level** looks ahead with the physics: it plays real safeties (the legal hit that leaves the hardest best
  pot), places the cue ball for a run with ball in hand, and when the other player is on the 8 pots only near-certain
  balls. Every stroke is judged by the rules first, also at its own aiming error and the execution scatter; with no
  pot or safety on a clear path it searches every direction for a legal kick. On the 8 it calls the pocket the 8 is
  likeliest to reach. Level 1 (aiming error 0.6 deg) plays no position and plans no safety (with no pot it hits its
  nearest ball firmly); level 2 (0.15 deg) plays position and searches its safeties widely (each kept only if it works
  with the aim 0.3 deg off); level 3 (0.05 deg) searches as level 2 and strokes its candidates first.
- **Luring it into fouls** (exploit E8) does not pay: against a program that only plays snookers it loses 6-7 % of the
  racks by itself (against the reference 0-2 %).
- **As a platform seat**: the scripted opponent plays as a player seat (`core/platform_seat.py` TurnSeat), its decision
  in a process of its own on the platform seat's 16 CPUs, asked on its turn (the world waits).
- **Its time** (`[termination.eightball] max_platform_s`): at most 80 shots x 45 s (level 3's up to 6 trial strokes: 13 s
  mean, 24 s at most; a peer's four looks and up to 3 re-decisions: 11-20 s mean, 44 s at most per shot on one cluster
  core, `screen/opp_refusals.py`) and 80 player strokes x 5 s = 4000 s, plus the player's images (80 x 13 x 0.6 s =
  624 s) and level 3's reading of the player's shots (80 x at most 17 pooltool runs x 0.2 s = 272 s). The fresh-process
  replay (`[timing] replay_timeout_s`) took 532 s for an L1 match of 15 shots and 1720 s for a level-3 match of 18.

## Levels

Three official levels, L1 < L2 < L3. The ladder (`screen/level_ladder.py` and `screen/practice_player_strength.py`; an
HPC cluster's CPU cores in portable float mode, one core a rack, fresh seeds 9001+ outside the public and hidden sets).
Level against level: both players decide exactly as the scripted opponent decides its turns in a match, each seed
played twice with the other player breaking. Wins with Wilson 95 % intervals; ball share with a bootstrap over racks.

| Pair | Racks | Higher level wins | Wilson 95 % | Higher level's ball share (95 %) |
|---|---|---|---|---|
| L2 v L1 | 50 | 34 | [0.54, 0.79] | 0.582 [0.557, 0.607] |
| L3 v L2 | 20 | 16 | [0.58, 0.92] | 0.587 [0.541, 0.637] |

| Opponent | Truth reference wins (seeds 9001-9020) | Practice player (mode strong, 60 s a turn) wins |
|---|---|---|
| L1 | 15/20 [0.53, 0.89] | 15/19 [0.57, 0.92] |
| L2 | 5/20 [0.11, 0.47] | 10/17 [0.36, 0.78] |
| L3 | 1/20 [0.01, 0.24] | 4/19 [0.09, 0.43] |

Every pair of adjacent levels separates by wins and by ball share, and the reference's wins fall with every level. The
camera-only reference won 9/20 against level 1.

## The practice player (not given to seats)

The black-box practice player (`core/practice_player.py`) is a player program of its own, never an official level
(`framework/task/practice.py` refuses a practice player that is official, holds an official file or imports an
official module). It reads nothing of its opponent's. Its code (`practice_player/`): `pp_eyes.py` its eyes,
`pp_stroke.py` its strokes (whole strokes of joint rows, as a low-level seat; with the rest or, the cue ball near a
cushion behind it, the hand's V on the rail top), `pp_plan.py` its shot choice with its own look-ahead on pooltool
(`pp_sim.py`), `pp_player.py` its turns, `pp_pool.py` its rehearsal workers; it uses the low-level seat's toolkit
(`stage.py`, `stroke_codec.py`). Its modes (/new scene `{"practice_player": MODE}`):

- `strong` (default): the strongest program: the true table and its own coming shot's scatter at contact
  (`truth_state`: `state.practice_player.truth {balls, scatter}`, its own seat only, never yours).
- `l1`: about level 1: the head camera's looks (it takes 6, both long sides), its own shot choice, plain strokes.

One call is its looks' perception, its look-ahead, then its candidates rehearsed in the toolkit's stroke stage within a
work budget (`pp_player.MODES` work: strong 100, l1 60 inverse-kinematics builds and stage runs, then a rescue's 40)
and a thinking cap (`MODES` wall: strong 60 s, l1 180 s; the seat's /new scene `think_s` 20-600 s). Given more cores,
mode strong rehearses its candidates side by side, one worker process a core (up to 4).

**Retest-only level 21** (`[devworld.practice_player] platform_levels = [21]`): the growth re-test plays a frozen
program of format eightball against the practice player (mode strong) with `RCB_LEVEL = 21`. The level is not in
`[formats.eightball]` or `[official]` levels, the seeds, the instruction, RULES or `/spec`. The opponent (`plugin.py`
`PPOpponent`) plays player 1's turns from its view (`pp_view`: its state and its own truth), its whole stroke checked
as a low-level seat's (`stroke_command`); a refused stroke is asked again, at most 3 times, then the match fails. It
thinks up to 60 s a turn of wall clock, so its strokes depend on the machine: retest only. With the level declared,
`tools/sportlib.py` copies `practice_player/` into the simulator directory (private_official).

## Files

| File | What |
|---|---|
| `sport.toml` | the declarations: deviations D1-D22, formats, timing, bounds, exploits, asymmetries BP1-BP3, the practice world, tasks |
| `stage.py` | the MuJoCo stroke stage: the scene (G1, cue, bridges, table, balls), `run()` (the stroke, the measurement at contact, touches, falls; an optional closed-loop `controller` every 30 ms on the robot's own sensors) |
| `skill.py`, `reach_*.npz`, `stroke_calibration.json` | the platform's stroke skill (the opponents, the reference): stance search on the reach models, the posture, the stroke and its closed loop |
| `plugin.py` | billiards' plugin plus the stroke: `StrokeLayer` (the player's act), `BilliardsMatch.execute`, the opponents' strokes (`platform_stroke`, level 3's trials), `perceived` (the peers' looks), the camera job and the looks, the practice hooks, `PPOpponent` |
| `headcam.py` | the players' head camera: the dressed scene, the kinematic pose, the drawing, the camera's pose and intrinsics |
| `eightball.py`, `duel_core.py`, `render.py` | billiards' simulator with the stroke hook, the single-player match (`Match`) and its opponent's hooks (`REACH`, `PERCEIVE`), the robot's break; the duel; the spectators' top view |
| `eightball_opponent.py` | the scripted opponent (private) |
| `builtin_players.py` | billiards' players under the robot's limits (`bridge_for`, `robot_shot`, `speed_cap`), lowered to stroke commands (`Lowered`, `OpenReference`) |
| `stroke_codec.py` | the compact columns (zlib'd integer steps on a fixed grid) |
| `robot_facts.json`, `grade.py`, `refcheck.py`, `skill_api.py` | the robot's facts for `/spec`; the grade hook; the reference check; an optional skill-contract diagnostic (not scored) |
| `lowlevel/` | the reference program (`reference/engineer.py`), the platform's ball detector (`reference/perceive.py`), the boundary baseline, the evaluator hooks, public cases |
| `practice_player/` | the practice player (above) |
| `seat/` | the seat's toolkit: `toolkit.toml`, the rules copy `eightball.py`, `table_batch.py`, the twin (`make_twin.py`, `g1_twin.xml`, `g1_chain.json`, `stroke_gpu.py`) and its parity test `stroke_parity.py` |
| `screen/` | feasibility (`b9.py`), calibration hooks, fairness shards, level 3's trials (`trials_eval.py`), the opponent ladder (`level_ladder.py`), the practice player's strength, stroke measurements (`measure_stroke.py`), the opponent's time (`opp_refusals.py`) |
| `golden/` | golden replays `duel-s1-A`, `eightball-L1-s2`, `eightball-L3-s1` |
| `tests/` | `test_billiards_g1.py`, `test_b9.py` + `b9_record.json`, `test_headcam.py`, `test_lowlevel.py`, `test_platform_seat.py`, `test_practice.py`, `test_practice_player.py`, `test_retest_level.py`, `test_gpu_kit.py`, `test_series_stats.py`, `test_specleak.py` |
| `retest.toml`, `retest_metrics.py`, `series_stats.py` | the growth re-test; the persistent series' previous-match statistics |
| `seed_commitments.json`, `calibration_commitments.json`, `fullload.json` | public commitments of the hidden seed sets; the full-load test record (`tools/fullload.py`) |

## How to run its checks

```
PYTHON=python3.12 tools/check billiards_g1                     # stages 1-6; a match takes minutes, so run stages 2, 4 and 5 on a cluster; stage 6 needs local Docker
python3 -m core.testkit tests sports/billiards_g1/plugin.py    # stage 2 alone
python3 tools/golden.py replay billiards_g1                    # the golden replays
python3 sports/billiards_g1/screen/measure_stroke.py --caps    # the stroke measurements
```

## Revision history

- billiards-1: FIRST_PLAYER broke in the duel. billiards-2: the coin toss (duel). billiards-3: the planning opponent
  (levels 1-3, every stroke checked by the rules, a kick search when snookered), the toss in eightball, `ball_share`.
- billiards_g1-1: copied from billiards-3.
- billiards_g1-2: Engineer only (joints), peers and a privileged level, the lean stance, no hands.
- billiards_g1-3: the players see only the G1's head camera (looks; the peers' four looks).
- billiards_g1-4: the cue hand a loose pivot once the cue lies in the bridge (D19).
- billiards_g1-5: the closed bridge on the cloth (a player's stance, a pendulum stroke).
- billiards_g1-6: the hand bridge in a player's stance too (the rest keeps the walking stance); the break at 1.75 m/s
  with the cloth bridge.
- billiards_g1-7: the head camera as the real G1's (the D435i colour stream, 42.5 deg vertical, mounted where Unitree's
  URDF has it, tilted 47.6 deg down).
- billiards_g1-8: every stroke two-handed (D21: the cue in the V and the bridge on the table at contact, else a foul;
  the platform skill presses its hand bridges down with 20 N); each shot within 60 s (D22); no policies in the seat
  (the stroke stage's G1 rig holds its legs without a walker, `stage.Hold`); the GPU training kit in the seat; the
  implicit PD servo.
- billiards_g1-9 (2026-11-05): each shot within 120 s, the review inside (D22; the chess clock 6300 s); a seat's cue
  speed limited only by the robot's limits (D17: the table clips at 7 m/s); at most 20 void shots a player a game
  (D10); a CPU seat (`[pool] gpus = 0`); the practice player's default 60 s a turn.
- billiards_g1-10 (2026-11-05): the chess clock 7200 s (60 shots x 120 s); the agent limits 20 700 s (eightball),
  26 400 s (duel), 26 800 s (persistent duel); the retest-only level 21 thinks 60 s a turn (was 600 s).
- billiards_g1-11 (2026-11-06): the scripted opponent moved out of `eightball.py` into `eightball_opponent.py`
  (private), the code unchanged (golden cases identical); the fully open practice (`practice.package = open`: the
  practice sandbox at `/opt/practice`, run with the table's Python `/opt/table/bin/python`); the cameras declared per
  turn; toolkit 1.1.2; the practice service compiles the table's numba kernels at its start.
- billiards_g1-12 (2026-11-06): three official levels of format eightball, L1 < L2 < L3: the former level 2 (0.35 deg,
  position, the base search) dropped, the former level 3 is L2 and the former level 4 (privileged) is L3, each program
  unchanged; golden `eightball-L4-s1` renamed `eightball-L3-s1`; `screen/b9.py` keeps the B9 record's planner (the
  former level 2's settings); hidden seed cells eightball/L1, L2, L3 = the former L1, L3, L4; toolkit 1.1.3.
