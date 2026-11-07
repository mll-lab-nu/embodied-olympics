# billiards_g1: 8-ball played by a Unitree G1

billiards (`sports/billiards`, revision billiards-3) with the cue in the hands of the robot library's Unitree G1,
released as an Engineer task: the player controls the robot's joints. The WPA 8-ball rules and deviations D1-D10, the
formats (`eightball` against the scripted opponent of levels 1-3, `duel`), the 60-shot limit, the scores, the clocks
and the fairness configuration are billiards'; the players see the table only through the robot's head camera.
Revision `billiards_g1-12` (the Revision history below). Physics: MuJoCo 3.3.7 for the stroke and the camera, pooltool 0.6.0 for the table; image
`ghcr.io/mll-lab-nu/eai-olympiad-billiards-g1` (`tools/images/olympiad-billiards-g1`: both).

**The stroke (two physics).** Each shot the robot is teleported to a legal stance on the floor outside the table (no
walking, D12), bends and strokes in MuJoCo (`stage.py`). Where the cue tip meets the cue ball, the cue's state is
measured (speed, direction, elevation, tip offset: pooltool's V0, phi, theta, a, b) and pooltool plays the table from
it (`eightball.Game.shoot` through `Game.execute`). billiards' execution scatter is drawn on the measured state (D18).
A ball the robot, its cue or its bridge touches first is a foul (WPA 3.6, D15); no contact within 10 s is a shot-clock
foul (WPA 3.14, D16).

**The player's stroke (open joint control).** One act per turn, `stroke`: the stance (teleported), the bridge, and
the stroke as joint commands for the arbiter, at most 1500 rows at 10 ms (15 s) (q targets, and optionally qd, tau, kp, kd),
in compact columns (`stroke_codec.py`, at most 60 KiB per request). It is played whole, open loop, in the same stroke
stage the seat's toolkit has (`/opt/robot/stage.py`, bit for bit); the platform's stroke skill (`skill.py`, the reach
models, the calibration) is private. The practice world (opponent none or self) runs on the platform side
(`practice_package = "api"`).

**The camera (billiards_g1-3).** A player's only image is its G1's head camera (`head_left`, D435i colour, vertical
field of view 58 deg; 1280 x 720), drawn by MuJoCo in the stroke stage's world dressed as a light arena (`headcam.py`:
the table as in the match, a carpet, a light canopy, a dark hall; a model of its own, so no stroke changes). An
observation without a query shows the view from where the robot stands (its last stroke's stance, facing the table's
centre; before its first stroke the middle of the head end). A look, `{"x", "y", "yaw"[, "q"][, "bridge"]}` on the
observation, places the robot kinematically where a stroke may stand, optionally posed at its 29 joint angles (feet
kept); at most 12 per seat and shot; it changes nothing in the match. Each image carries its camera's pose and
intrinsics. `render.py` (billiards' top view) now draws only for spectators.

**Opponents.** Levels 1 and 2 are the player's peers: each turn they make four looks with the same head camera (the
middle of each side and each end, facing the table's centre), find the balls with the platform's detector
(`lowlevel/reference/perceive.py`: each ball's centre fitted to its outline against the cloth, back-projected; per
ball the look where it is nearest and not occluded) and stroke at the table they see, under the robot's limits. Level 3 is
privileged: the true state, the platform's stroke skill, candidate strokes tried in the stroke stage before it
chooses, and the player's strokes read: after each shot its call and the cue direction its joint command produced give
the player's aim error (`eightball_opponent.read_error`), with which level 3 judges the table it leaves. Three official levels (the unified level rule of 11-06, billiards_g1-12:
the former level 2 dropped, the former levels 3 and 4 now 2 and 3); the opponent ladder that orders them is in
"Levels" below. Before the renumbering the reference program with the true positions won 26/40 against level 1, 16/40
against the present level 2 and 2/40 against the present level 3 (the registered calibration set of hidden worlds,
`tools/check billiards_g1` stage 5).

| Part | What |
|---|---|
| robot | the library's G1 (29 DOF, no fingers), driven only through its joint arbiter (`bodies/control/arbiter.py`) |
| cue | pooltool's (1.47 m, 0.567 kg), in the right hand: welded (`sports/_kit/grip.py`'s way) while carried, a pivot at the grip point (MuJoCo connect, `stage.PIVOT`) once it lies in the bridge's V; the bridge aims it |
| bridges (the player's choice) | `cloth`: a closed bridge on the cloth (a V-guide on a taller block); `hand`: the same V-guide on the rail top; both close over the cue like the finger of a closed bridge and are played in a player's stance (the left foot 22 cm ahead of the right, both 5 cm further out, knees bent, the trunk leaning at most 55 deg from vertical, the grip point under the elbow) with a pendulum stroke (the right elbow alone swings); `rest`: a mechanical bridge (WPA 1.4(c); 1.2 m, 0.25 kg, head friction 0.35 on the cloth) in the walking policy's stance with its arm-push stroke; all held by a cradle on the left wrist (no hands, D19) |
| reach | share of (cue-ball position, direction) pairs (5 cm cells x 5 deg) a bridge plays on the empty table: the cloth 15.6 %, the hand 12.5 % (near the cushion behind), the rest 54.1 %; `/spec robot.bridges.reach` is the table |
| speed | the platform skill's reliable range is 0.3-1.75 m/s; a seat's own plan is limited only by the robot's limits, and the table clips the cue's speed at contact at 7 m/s (D17). In the skill, a bridge's cap is its fastest stroke with >= 90 % of planned strokes landing: cloth 1.5, hand 1.5 (1.3: 23/23, 1.5: 16/16, 1.75: 16/18), rest 1.3 (20/23 at 1.3 and 1.5: one short of 90 %); lower with a short backswing; only the break is faster; billiards: 0.3-7 |
| break | on a full rack the skill's cloth strokes up to 1.75 m/s (the hardest stroke, the one whose aim matters least); the opponents and built-in players break from (W/2, 0.35) with the cloth at 1.75: 19/40 racks break legally, 0/40 pot a ball (from 0.30 the bridge's base lands on the rail after the step and the robot falls); the hand from (W/2, 0.15) at 1.48 m/s: 6/40 legal (billiards at 6 m/s: 40/40, 26/40) |
| accuracy | 138/180 random shots (3 seeds x 60) land within 0.5 deg, 5 % speed, 0.15 tip offset (the platform's stroke): 138 of 156 planned (88 %; cloth 31/35, hand 32/35, rest 75/86), 24 refused (mostly no way to the pre-address) |
| feasibility | of 8267 turns in play, 7826 (94.7 %, CI 94.2-95.1 %) have a geometrically playable legal first hit; the whole-body planner confirms 6487 of those (82.9 %), so 78.5 % of all turns (`screen/b9.py`, `tests/b9_record.json`) |

| File | What |
|---|---|
| `stage.py` | the MuJoCo stroke stage: the scene (G1, cue, bridges, table, balls), `run()` (the stroke, the measurement at contact, touches, falls; an optional closed-loop `controller` every 30 ms on the robot's own sensors) |
| `skill.py` | the platform's stroke skill (the opponents, the reference): stance search on the reach models (`reach_*.npz`), the posture, the stroke and its closed loop; `stroke_calibration.json` |
| `plugin.py` | billiards' plugin plus the stroke: `StrokeLayer` (the player's act), `BilliardsMatch.execute`, the opponents' strokes (`platform_stroke`, level 3's trials), `perceived` (the peers' four looks to positions), the camera job and the looks (`camera_job`, `look_of`), the practice hooks |
| `headcam.py` | the players' head camera: the dressed scene, the kinematic pose, the drawing and the camera's pose and intrinsics |
| `eightball.py`, `duel_core.py`, `render.py` | billiards' simulator with the stroke hook, the single-player match (`Match`) and its opponent's hooks: reach (`REACH`) and view (`PERCEIVE`), the robot's break; `render.py` the spectators' top view |
| `eightball_opponent.py` | the scripted opponent (private): its levels (`LEVELS`), shot planner, level 3's trials and reading (`opponent_decision`, `trial_decision`, `read_error`) |
| `builtin_players.py` | billiards' players under the robot's limits (`bridge_for`, `robot_shot`, `speed_cap`), lowered to stroke commands (`Lowered`, `OpenReference`) |
| `stroke_codec.py` | the compact columns (zlib'd integer steps on a fixed grid) |
| `lowlevel/`, `seat/`, `skill_api.py` | the reference program (`lowlevel/reference/engineer.py`), the platform's ball detector (`lowlevel/reference/perceive.py`), the seat's toolkit, and an optional skill-contract diagnostic (not scored) |
| `screen/` | feasibility (`b9.py`), calibration hooks, fairness shards, level 3's trials (`trials_eval.py`), the opponent ladder (`level_ladder.py`), stroke measurements (not in the simulator) |

Run: `PYTHON=python3.12 tools/check billiards_g1` (stages 1-6; a match takes minutes, so run stages 2, 4 and 5 on a
cluster; stage 6 needs local Docker). Measurements: `python3 sports/billiards_g1/screen/measure_stroke.py --caps`. The
spectator scene: the internal screening notes.

Known limits: the platform's skill rarely pots on the break (0/40) and strokes slower than a human (1.5 m/s, the break 1.75); the rest
lands 20/23 at its 1.3 m/s cap, one short of 90 %; many of the table's (position, direction) pairs cannot be played by
any bridge (the rest, the widest, plays 54.1 % on the empty table), so players must choose other shots; each stroke costs
about 1.5 s of computation (not on the players' clocks); MuJoCo's default friction 1.0 made the rest's head stick and
jump (fixed with real values; a note for other implements); from the head camera a tight rack hides about half its
balls (the internal screening notes).

## The platform's opponent (not given to seats)

Seats see the opponent as a black box (11-04, BLACKBOX): `[spec] eightball_format` in `sport.toml` says only what it
observes, how it acts and its level. This section is what it does; no seat gets this README (`[package]`).

- Its decisions (the text `[spec] eightball_format` had before 11-04, levels renumbered by billiards_g1-12): one player (seat A) against a scripted computer opponent of level RCB_LEVEL 1-3 (`game spec` match.opponent_level). Levels 1 and 2 are peers: they see what you can see (each of their turns four looks with the same head camera, from the middle of each side and each end facing the table's centre, read by the platform's ball detector: each ball from the look where it is nearest and not occluded; a ball no look shows is not on the table they plan on; they always take these four, you up to 12 a shot) and the same robot strokes for them at the table they perceive. Level 3 is privileged: it reads the true positions, the platform's stroke plans on the true table, it aims finer (0.05 degrees) and searches widely, and before each shot it strokes its best few candidates for real on the true table and plays the one whose outcomes score best. It also reads your strokes: after each of your shots, your call and the cue direction your joint command produced (the stroke's measurement), from which it estimates how precisely you aim; it judges the table its candidates leave you with that estimate (levels 1 and 2 read nothing of yours). Every level plays only strokes the robot can play: levels 1 and 2 decide again on the same table without a stroke the platform cannot stroke (at most 3 times, then it is a shot-clock foul); level 3 tries its strokes first. At every level it looks ahead with the physics: it plays real safeties (the legal hit that leaves you the hardest best pot), places the cue ball for a run when it has ball in hand, and when you are on the 8 it pots only near-certain balls and otherwise plays safe. Every stroke it plays is judged by the rules first, also with its own aiming error and the execution scatter (it avoids strokes that risk potting the 8 illegally, a scratch or another foul), and when it has neither a pot nor a safety on a clear path it searches every direction for a legal kick (with none safe enough, the least risky stroke). On the 8 it never calls safety: it calls the pocket the 8 is likeliest to reach. The levels differ: level 1 (aiming error 0.6 degrees) plays no position and plans no safety (with no pot it hits its nearest ball firmly); level 2 (0.15 degrees) plays position (the pot and stroke whose cue ball leaves the easiest next pot) and searches its safeties widely (more cuts and speeds, each kept only if it also works with the aim 0.3 degrees off); level 3 (0.05 degrees) searches as level 2 and strokes its best few candidates for real before it chooses (above). The former level 2 (0.35 degrees, position, the base search) is dropped (billiards_g1-12). A coin toss drawn from the seed decides who breaks (`game spec` match.breaker), at every level; the opponent's chess clock never runs, so a tie at the shot limit goes to it. Success = winning the rack; the continuous score is ball_share (your share of the rack's progress: your group's balls down, plus 1 for the winner, over the same for both players)
- Luring it into fouls (exploit E8, the mechanism): luring the scripted opponent into losing by itself does not pay: it judges every stroke by the rules before playing it (eightball_opponent.verdict, the referee's rules on the simulated outcome, also at its own execution scatter), snookered it plays a legal kick found by a sweep of every direction, not a blind firm hit, and on the 8 it calls a pocket rather than safety; against a program that only plays snookers (research/rerun/billiards_v3/fix, the internal screening notes) it loses 6-7 % of the racks by itself (against the reference 0-2 %), so that program wins 6-7 % of its racks, far below the reference and the greedy player (billiards-3: the step-5 trials found its fallback safety fouling 5 times out of 5 and an attack that potted the 8 with the called ball)
- As a platform seat: STANDARDS A2 rule 1 (our branch: core/platform_seat.py TurnSeat, question 53 assumed yes): the scripted opponent (levels 1-3) plays as a player seat, its decision (levels 1 and 2: four looks and the detector; level 3: its trial strokes) in a process of its own on the platform seat's CPUs (the track's seat size, 16), asked on its turn (the world waits: the same decisions as in the world's process); formats: those with opponent = true (`eightball`)
- Its time in a match (`[termination.eightball] max_platform_s`): + the scripted opponent's turns: at most 80 shots x 45 s (its planning, perception and stroke; level 3's up to 6 trial strokes: 13 s mean, 24 s at most measured; a peer's four looks and up to 3 re-decisions: 11-20 s mean, 44 s at most per shot on one cluster core, 15 racks, screen/opp_refusals.py) and 80 player strokes x 5 s = 4000 s, plus the player's images: 80 shots x 13 x 0.6 s = 624 s, plus level 3's reading of the player's shots: 80 x at most 17 pooltool runs x 0.2 s = 272 s
- The replay (`[timing] replay_timeout_s`): the fresh-process replay after the match plays every stroke and the opponent's decisions again: on a cluster 532 s for an L1 match of 15 shots, 1720 s for a level-3 match of 18 (6 trial strokes a shot); a match has up to 60 shots a player
- Level 3's privileges, how it uses them (the text `[[asymmetry]]` BP2 and BP3 had before 11-04): it strokes its best
  candidates (at most 6) for real on the true table and plays the one whose outcomes score best; each trial scores
  the measured stroke at five fixed scatter points (none, and one sigma either way in aim and in speed). From your
  call and cue direction it estimates how precisely you aim and judges the table its trials leave you with that
  estimate.
- The code: `eightball_opponent.py` (`LEVELS`, `opponent_decision`, `trial_decision`; private) and `eightball.py`
  (`Match.decide`); neither the seat's copy (`seat/eightball.py`, made by `seat/make_twin.py`) nor the practice
  sandbox holds `eightball_opponent.py`.

## Levels (the opponent ladder)

Three official levels (the unified level rule of 11-06, billiards_g1-12): L1 < L2 < L3, the hardest kept, no warm-up
level, the practice player a separate non-official tier. L1 is the former level 1, L2 the former level 3, L3 the former
level 4 (privileged; it was called the BOSS); the former level 2 is dropped. Each program is unchanged, so the golden
case of the former level 4 replays bit-identically as `eightball-L3-s1`.

The ladder (screen/level_ladder.py and screen/practice_player_strength.py; 11-06, an HPC cluster's CPU cores in
portable float mode, one core a rack, fresh seeds 9001+, outside the public and hidden sets; L2 v L1: 50 racks on seeds 9001-9025, 30 of them on a
second cluster in the same portable mode). Level against level: both
players decide exactly as the scripted opponent decides its turns in a match, each seed played twice with the other
player breaking. Wins with Wilson 95 % intervals; ball share (the sport's continuous score) with a bootstrap over racks.

| Pair (former levels) | Racks | Higher level wins | Wilson 95 % | Higher level's ball share (95 %) |
|---|---|---|---|---|
| L2 v L1 (3 v 1) | 50 | 34 | [0.54, 0.79] | 0.582 [0.557, 0.607] |
| L3 v L2 (4 v 3) | 20 | 16 | [0.58, 0.92] | 0.587 [0.541, 0.637] |
| dropped: 2 v 1 | 20 | 11 | [0.34, 0.74] | 0.540 [0.493, 0.590] |
| dropped: 3 v 2 | 20 | 17 | [0.64, 0.95] | 0.563 [0.530, 0.595] |

| Opponent | Truth reference wins (seeds 9001-9020) | Practice player (mode strong, 60 s a turn) wins (5 of its 60 cluster tasks cancelled by the cluster) |
|---|---|---|
| L1 | 15/20 [0.53, 0.89] | 15/19 [0.57, 0.92] |
| L2 (former 3) | 5/20 [0.11, 0.47] | 10/17 [0.36, 0.78] |
| L3 (former 4) | 1/20 [0.01, 0.24] | 4/19 [0.09, 0.43] |
| former 2 (dropped) | 4/20 [0.08, 0.42] | not measured |

Why the former level 2 goes: the reference with the true positions wins about as often against it as against the
former level 3 (4/20 and 5/20 here; 21/40 and 16/40 in stage 5), and level against level it does not separate from
level 1 (11/20, ball share 0.540 [0.493, 0.590]); dropping the former level 1 instead would leave no level the
reference beats most of the time (15/20 against L1), the level where the camera-only reference and the models score
(the camera reference won 9/20 against level 1; Opus 5.5 won 1 of its 6 matches against the former level 3, now L2),
and the golden case `eightball-L1-s2` would have to be re-recorded. Every pair of adjacent levels separates by wins and by ball share, and the reference's wins fall with every level.

## The practice player (not given to seats)

the black-box practice player (core/practice_player.py): our own player program, not an official level its own code (practice_player/: pp_eyes.py its eyes, pp_stroke.py its strokes with the rest or, the cue ball near a cushion behind it, the hand's V on the rail top, pp_plan.py its shot choice with its own look-ahead on the image's pooltool (pp_sim.py), pp_player.py its turns); it reads nothing of its opponent's; framework/task/practice.py refuses a practice player that is official, holds an official file or imports an official module C3 (main 76d8c58b5, 11-02), its modes (/new scene {"practice_player": MODE}): strong (default), the strongest program we have: the true table (truth_state), its own shot choice (pp_plan.py) and strokes with the 11-02 improvements; l1, about level 1: the head camera's looks, its own shot choice (pp_plan.py), plain strokes (the 11-02 version 3a21e5a77) whole strokes of joint rows, as a low-level seat (the high level's stroke skill is private) head-camera looks a turn (it takes 6: both long sides); the sport's own limit is 12 a shot one call: its looks' perception, its look-ahead, then its candidates rehearsed in the toolkit's stroke stage within a work budget (pp_player.MODES work: strong 100, l1 60 inverse-kinematics builds and stage runs, then a rescue's 40) and a thinking cap (MODES wall: strong 60 s, l1 180 s; the seat's /new scene think_s 20-600 s): the cap plus the stage run under way (a few s to 15 s on one cluster core), with room for a machine twice as slow one core: the duel's machine plan (2 seats x 16 + world 12 + system 2 + 2 practice players) is 48 of 48 vCPU (11-03, task 39). Given more cores, mode strong rehearses its candidates side by side, one worker process a core (pp_pool, up to 4); on one core it rehearses fewer in its thinking cap (MODES wall) the low-level seat's toolkit as /srv/robot (stage.py, stroke_codec.py, kit/, bodies/) C3 11-02: mode strong, in a practice world with opponent practice_player, its own seat (never yours) reads every ball's true position and its own coming shot's scatter at contact (eightball.scatter: the draw the table adds to its stroke; state.practice_player.truth {balls, scatter}); never yours, never your commands

Retest-only opponent level (sport.toml [devworld.practice_player] platform_levels = [21]): the growth
re-test plays a frozen program of format eightball against the practice player instead of the scripted opponent, with
RCB_LEVEL = 21 (mode strong: the strongest tier). The level is not in [formats.eightball] or [official] levels, the
seeds, the instruction, RULES or `/spec`, and play at levels 1-3 and in every task is unchanged (no new revision). The
opponent (plugin.py `PPOpponent`) plays player 1's turns as the practice player plays its seat in a practice world: its
view (`pp_view`: its state and its own truth, the true table and its coming shot's scatter), its whole stroke of joint
rows checked as a low-level seat's (`stroke_command`, the rules of the moment); a refused stroke is asked again on the
same table, at most 3 times, then the match fails. It runs in the platform seat's process (the world waits for it, as
for levels 1-3) or, without a platform seat (core/local.py), in the world's process. It thinks up to 60 s a turn of
wall clock, as in the matches and a practice world's default (billiards_g1-10; it was 600 s), so its strokes depend on the machine: retest only. With the level declared, tools/sportlib.py copies
`practice_player/` into the simulator directory (private_official: never in a practice sandbox or a seat).

## Revision history

plugin.REVISION; billiards_g1-10 (the user 11-05): the chess clock 7200 s (60 shots x 120 s; it was 6300 s = 60 x 105 s), so a player that takes the full 120 s on each of its 60 shots no longer runs out of it; the agent limits 20700 s (eightball), 26400 s (duel), 26800 s (persistent duel), above the general cap of 23400 s by the sport's own cap (tools/ci/agent_cap_exceptions.toml); the retest-only level 21 thinks 60 s a turn, as in the matches (it was 600 s); billiards_g1-9 (the review of 11-05): each shot within 120 s, the review inside (D22; the chess clock 6300 s), a seat's cue speed limited only by the robot's limits (D17: the table used to clip it at the skill's 1.75 m/s, now at 7), at most 20 void shots a player a game (D10: the next one is a counted foul), a CPU seat (`[pool] gpus = 0`; the kit stays, on the CPU), the practice player's default 60 s a turn (600 s as an option); billiards_g1-8: every stroke two-handed (D21: the cue in the V and the bridge on the table at contact, else a foul; the one-hand turn gone; the platform skill presses its hand bridges down with 20 N), each shot within 60 s (D22), no policies in the seat (framework v0.1; the stroke stage's G1 rig holds its legs without a walker, stage.Hold), the GPU training kit in the seat, main's implicit PD servo; -7: the head camera as the real G1's (the D435i colour stream, 42.5 deg vertical, mounted where Unitree's URDF has it, tilted 47.6 deg down; task 25, user 10-29); -6: the hand bridge too in a player's stance (the rest keeps the walking stance); the break at 1.75 m/s with the cloth bridge; -5: the closed bridge on the cloth (a player's stance, a pendulum stroke); -4: the cue hand a loose pivot once the cue lies in the bridge (D19); -3: the players see only the G1's head camera (looks; the peers' four looks); -2: Engineer only (joints), peers + BOSS, the lean stance, no hands; -1 copied from billiards-3; billiards-1: FIRST_PLAYER broke in the duel; legacy: eightball-turn-2
                                      # (eightball), eightball-duel-turn-2 (duel); billiards-2: the coin toss (duel);
                                      # billiards-3: the planning opponent (levels 1-3, every stroke checked by the
                                      # rules, a kick search when snookered), the toss in eightball, ball_share, the
                                      # sight camera at the cue ball's 5 cm cell (eightball), eightball-duel-turn-2 (duel); billiards-2: the coin toss (duel); billiards-3: the planning opponent (levels 1-3, every stroke checked by the rules, a kick search when snookered), the toss in eightball, ball_share, the sight camera at the cue ball's 5 cm cell

billiards_g1-12 (2026-11-06, the unified level rule): three official levels of format eightball, L1 < L2 < L3 (no
warm-up level, the hardest kept, no level named BOSS): the former level 2 dropped, the former level 3 is L2 and the
former level 4 (privileged) is L3; each program unchanged (`eightball_opponent.LEVELS`, the key `privileged`,
`trial_decision`); the golden case `eightball-L4-s1` renamed `eightball-L3-s1` (its header level 3: identical replay);
`screen/b9.py` keeps the B9 record's planner (the former level 2's settings); the opponent ladder in "Levels" above;
the seat's rules copy is toolkit 1.1.3 (comments only). Hidden seeds: the eightball cells are re-registered by the
release batch (eightball/L1 = the former L1, L2 = the former L3, L3 = the former L4).

billiards_g1-11 (2026-11-06, after billiards_g1-10): the scripted opponent (then levels 1-4: LEVELS, the shot planner, the
privileged level's trials and its reading of your strokes) moved out of eightball.py into `eightball_opponent.py` (private), the
code unchanged, so every match plays and replays as before (the golden cases identical); eightball.py keeps the table,
the rules and the single-player match (`Match`, which imports the opponent only when a match has a level), and has no
sandbox-cut regions left. With the boundary clean the tasks give the fully open practice (`practice.package = open`):
the seat holds the practice sandbox at `/opt/practice` and runs it with the table's Python (`/opt/table/bin/python`,
the simulator's stack: `[devworld] sandbox_python`). The cameras are declared per turn (`[observation] camera_rate`).
The seat's rules copy `/opt/robot/eightball.py` is the new eightball.py (toolkit 1.1.2). Also in -11 (#780, 11-06): the practice service compiles the table's numba kernels at its start (plugin._warm_table, one background process), so a practice world's first shot no longer waits 30-60 s for them; practice only, play unchanged (golden replays identical).
