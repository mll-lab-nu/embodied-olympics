# basketball3x3 (Engineer track)

FIBA 3x3 basketball for six simulated Unitree G1 humanoids of the robot library (`bodies/unitree_g1`). The official
formats are the coach formats (the owner, 2026-10-22): `match` (one seat commands team A's three robots against the
platform's scripted team, levels 1-3) and `duel` (two such seats); `team` (one coding agent per robot, seats A1-A3
against B1-B3, teammates talk only through the core's team channel) is a preview (not released since low-15). One track is published, the **Engineer track** with **open robot control** (`[modes.low] official = "open"`, low-9): every
joint of a player's robot, legs included, through the robot library's open-control arbiter with the real limits;
since low-15 nothing else (no walking, balance, hold or get-up controller); a public toolkit (the robot library itself,
an IK library, a practice simulator), the GPU training kit and the twin, on half an RTX PRO 6000. No skill is given. A throw of the player's own
(`/app/output/skill/throw.py`) is optional: if present it is evaluated after the match as a diagnostic, reported
separately, never scored.

## low-20 (the owner 11-06: three official levels; the practice player a tier of its own)

Revision `basketball3x3-low-20+core-0.5.40` (on low-19, D25): no physics change, no referee change and no change to the
official levels (the throw data's world marker moved to low-20: the low-12 table, walk-in data and B9 throws carry
over). The owner's level rule of 11-06: exactly three official levels L1 < L2 < L3 per sport, no warm-up level, L3 the hardest official opponent and
never the practice player's program, the practice player our strongest program. basketball3x3 already had exactly
three levels (`[formats.match] levels = [1, 2, 3]`, no warm-up level, no other name), so only the practice player
changed.

* **The official levels** (unchanged; "The scripted levels" below):

  | Level | Perception | Program | Parameters |
  |---|---|---|---|
  | L1 coarse | each robot its own head camera and state | the holder walks its facing's program and throws its nominal throw (`coach.coarse_throw`, never re-aimed); the others off the ball (`LEVEL_STYLE[1]`: spacing, the press at 1.2 m with open hands, the ball-side slide; no pick-up, chase or crash) | a decision every 5 steps (`coach.EVERY`), a 3-step reaction delay (`coach.LEAD_STEPS`), one act a decision |
  | L2 shooter | as L1 | the reference's walk-in shot, L1's coarse aim on half its check balls (`L2_COARSE_SHARE` 0.5); the others as L1's | as L1 |
  | L3 reference | as L1 | the reference team (`coach.Level3`: walk-in shot with its legs predicted to the effect step, pick-up, chase, crash) under the camera reference coach's act scheduler (`coach.TeamQueue`); `LEVEL_STYLE[3]`: the arms-up press at 1.075 m (1.2 m after a foul), the ball-side slide with the arms forward | as L1 |

* **The practice player is no longer official level 3's program**: it plays level 3's players (`practice_player/
  levels.py`, still vendored from coach.py by `screen/pp_vendor.py`, never a fork) with the platform side's handicaps
  lifted (`practice_player/team.py`), a declared non-official tier above L3:
  - perception: the ball's true position and velocity (declared `truth_state`, as since low-16), not the head cameras;
  - delay: none (its acts take effect at the step it decides for, as since low-16; L3: 3 steps);
  - cadence (new): it is asked every world step (`[devworld.practice_player] every = 1` = `team.EVERY`; L3 and
    low-18's practice player: every 5 steps), so each robot's next command goes out about five times sooner. The
    retest-only platform level 21 (`plugin.PPTeam`, `PP_EVERY`) follows the declaration.
* **The ladder and the practice player's strength** (11-06; cluster B CPU nodes, portable float mode, one game per core,
  in process; fresh seeds 301-320, never used for tuning; the first check ball alternating with the seed and, head to
  head, both seats; a coin-toss game or a draw is level, no win; Wilson 95 % intervals on wins, a by-game bootstrap on
  point shares; raw lines and the table: `screen/levels_1106/`):

  | Pair | Games | Won / lost / level | Win rate [95 %] | Points | Point share [95 %] |
  |---|---|---|---|---|---|
  | L2 vs L1 (head to head, both seats) | 20 | 18 / 2 / 0 | 0.90 [0.70, 0.97] | 146:68 | 0.699 [0.615, 0.778] |
  | L3 vs L2 (head to head, both seats) | 20 | 20 / 0 / 0 | 1.00 [0.84, 1.00] | 252:100 | 0.725 [0.681, 0.770] |
  | L3 vs L1 (head to head, both seats) | 20 | 20 / 0 / 0 | 1.00 [0.84, 1.00] | 252:28 | 0.906 [0.866, 0.945] |
  | the reference (truth, stage 5's hook) vs L1 / L2 / L3 | 20 each | 20 / 0 / 0; 20 / 0 / 0; 0 / 16 / 4 | 1.00; 1.00; 0.00 [0.00, 0.16] | 274:36; 278:154; 174:266 | 0.891; 0.651; 0.389 [0.353, 0.425] |
  | the practice player vs L1 | 20 | 20 / 0 / 0 | 1.00 [0.84, 1.00] | 282:26 | 0.922 [0.887, 0.956] |
  | the practice player vs L2 | 20 | 20 / 0 / 0 | 1.00 [0.84, 1.00] | 282:64 | 0.830 [0.779, 0.880] |
  | the practice player vs L3 | 20 | 19 / 0 / 1 | 0.95 [0.76, 0.99] | 184:70 | 0.735 [0.688, 0.785] |
  | the practice player vs the camera reference coach (the practice world's configuration) | 20 | 20 / 0 / 0 | 1.00 [0.84, 1.00] | 274:92 | 0.764 [0.708, 0.821] |
  | low-18's practice player (every 5 steps) vs L3 | 20 | 13 / 2 / 5 | 0.65 [0.43, 0.82] | 154:110 | 0.579 [0.519, 0.636] |

  The order L1 < L2 < L3 holds head to head (both lower bounds above 0.5; low-18's seeds 1-10: 17 / 1 / 2 and 19 / 0 /
  1) and the reference's point share falls with the level (stage 5 on seeds 1-20: 0.815, 0.634, 0.365). The practice
  player beats every level and the reference; against L3 its share rose from 0.579 at L3's cadence to 0.735 on the same
  seeds (paired +0.156 [+0.082, +0.230]). Its cost: about 8 000 calls a game instead of 1 800, a call's time median
  0.2 ms, p99 10 ms, at most 0.21 s (a walk-in plan); in a realtime practice world it decides on its own thread
  (core/practice.py RTPracticePlayer), so a slow call only delays its own next decision.
* **Goldens**: unchanged (none plays the practice player); `tools/golden.py replay`: 3/3 identical.
* The ladder above was measured on low-18's referee with the new cadence, before D25 (low-19) was added.

## low-19 (a down defender's contact with the holder is a foul, D25; decided 11-06)

Revision `basketball3x3-low-19+core-0.5.40` (main 6386cbf8cb merged: core 0.5.40, whose changes since 0.5.37 are the
practice worlds' and an optional renderer marker hook this sport does not use; the official hidden seeds of the
match and the duel; the full-load record): one referee rule (D25, below); no physics change (the throw data's world
marker moved to low-19: the low-12 table, walk-in data and B9 throws carry over), the levels and the reference as in
low-18.

* **Why** (measured 11-06): a seat that sends nothing beat the official levels. With the referee's plain hold alone a
  placed G1 sinks and falls in about 1.1-1.3 s (D24); the holder's defender, placed 1.1 m in front of the check spot,
  fell forward onto the held ball about 1.1 s after the placement, before the holder's play had started (the reference's
  and the levels' check-ball programs start 1.0 s after it), and knocked it loose; when its falling body hit the holder
  first, D6's holder contact replayed the check ball and the same happened again. Under D6 a falling or lying body
  comes towards nobody. The levels and the reference made 0 baskets in 10 games each against an idle seat (format
  match against L1, L2 and L3; the reference in the duel), 8 of 10 games ended 0 : 0, and the idle seat won the coin
  toss in 7 of 8.
* **D25** (world.World._down_first, _contact_down): a robot of the team without the ball that is down (fallen, D20) or
  not upright (rule D's test: the pelvis below 0.60 m, the trunk more than 34 degrees from vertical, or a body link on
  the floor) and whose body moves into the ball's holder or the ball it holds faster than 0.10 m/s at the impact (D6's
  floor; its contacting link's velocity (the feet's strike boxes count as the body) towards the holder or the ball's centre at the first contact, the holder and
  its ball one target, measured anew only after 0.5 s without a contact, as D6's chains), in a world step that starts
  with the ball held, fouls the holder: the referee's event `contact_down` (robot, fouled, on: ball or holder, the
  speed), then D6's holder-contact path with rule `contact_down` (the holder's team's check ball replayed; team fouls,
  from the 7th a point). It is judged after the rest of the step's referee, only while play is still live. A holder
  that walks into a still lying robot draws no foul (left alone, a lying robot's links move below 0.02 m/s; measured
  at the impact, as D6 judges an approach before it, never what the contact sets moving: 24 holder-into-lying impacts
  at 0.3-1.0 m/s, the lying body below 0.001 m/s into the holder; a falling defender's body hits the held ball at 1.0-1.8 m/s), nor a loose or flying ball that hits a lying robot,
  a lying robot that touches nobody or the holder's own lying mate. Tests: E45, E46 (`test_exploit_down_defender_*`),
  E42 (a lying defender shoved into the holder at 0.6 m/s is called).
* **Verification** (the dev host, in process, 11-06; stage 5's matches with an event recorder):
  - Stage 5 unchanged: the reference against L1, L2 and L3, truth perception, seeds 1-20. On the first version of D25
    (any touch by a down defender) all 60 games were bit-identical to low-18's run (state digest, scores, steps) and
    D25 never fired; on the final D25 (the impact speed) L3 seeds 1-20 again: 20 of 20 identical. The final rule calls a
    subset of what the first could, so L1 and L2 hold too. No recalibration: low-18's tables stand.
  - Goldens: `tools/golden.py replay basketball3x3` 3/3 identical (none re-recorded; D25 never fires in them).
  - A team that sends nothing, seeds 1-10 each: on the final D25, L3 against it (format match) won 10 of 10, 305 : 0,
    and the reference against it (format duel) 10 of 10, 367 : 0; on the first version L1 won 10 of 10, 380 : 0, and L2
    10 of 10, 374 : 0. Every point is a penalty point: the idle defender falls onto the held ball every time, the
    check ball is replayed and the team fouls give the points from the 7th (D6), so nobody plays basketball against a
    collapsing team, but it can no longer win (low-18: the levels and the reference made 0 baskets and the idle seat
    won 7 of 10 matches on the coin toss).
  - Naive baselines against the reference (format duel, seeds 1-10): shoot on sight 10 / 0 / 0, 134 : 2, identical
    game by game to low-18; the standing shooter 10 / 0 / 0, 140 : 62 (low-18: 9 / 0 / 1, 140 : 60; the shooter's
    program is timing-dependent and does not repeat a game even on the same code); no foul of any kind in these games.
* **Not in the GPU twin** (`seat/lib/basketball_twin_gpu.py`): its referee calls D6 only; a seat that trains on the twin
  does not see D25 (a falling or lying defender on the holder) called.

## low-18 (the owner 11-05 / 11-06: the levels' robots play off the ball)

Revision `basketball3x3-low-18+core-0.5.37`: no physics change (the throw data's world marker moved to low-18: the
low-12 table, walk-in data and B9 throws carry over). Only the scripted levels' play off the ball changed; the
attack, the reference, the practice world and every seat's interface are as in low-17.

* **The levels' robots play off the ball** (`coach.LEVEL_STYLE`, one row per level; "The scripted levels" below;
  agent VB): L1's and L2's mates walk to the spacing spots on offence instead of standing where the referee placed
  them; on defence robot 1 presses and robots 2 and 3 slide to the ball's side; L3 slides the same way and its
  presser raises its arms. The practice player is L3's program, re-vendored (`screen/pp_vendor.py`).
* **L3's press at 1.075 m, backing off to 1.2 m after a foul** (the owner 11-06): closer than the reference's 1.2 m,
  so L3's presser blocks and knocks balls loose; after a foul on L3's team it keeps 1.2 m for the rest of the check
  ball and its replays (no foul loop). L1 / L2 press at 1.2 m with no back-off.
* **Seat memory 40g** (the owner 11-06): the four tasks keep `pool = { memory = "40g", gpus = 1, split = { practice
  = "12g" } }` (player 28g), a raise of the framework's 32g Engineer seat (`framework/task/defaults.toml [seat.memory]`:
  raise only), as amfootball (40g) and soccer_hsl (36g). Two practice worlds may be open at once (`[devworld]
  max_worlds = 2`): two camera-on self worlds need about 2 x 5.4 GiB.
* **The recalibration** (11-06; a 48-vCPU CPU VM, AMD EPYC 9B45, the low-18 play code of this revision, in process;
  raw lines, tables and the method: `screen/low18_calibration/`). Stage 5 (`tools/check` stage 5's hook, truth
  perception, seeds 1-20 a level; low-17's numbers in brackets) and the same 60 matches with agent VB's event
  recorder (the same scores match by match):

  | | L1 | L2 | L3 |
  |---|---|---|---|
  | the reference's wins (level games) | 20/20 (20/20) | 19/20 (20/20) | 0/20, 0 level (5/20, 4 level) |
  | the reference's point share | 0.815 (0.816) | 0.634 (0.652) | 0.365 (0.468) |
  | the reference's made per check ball | 137/160 = 0.86 | 137/160 = 0.86 | 76/160 = 0.475 |
  | the level's made per check ball | 31/160 = 0.19 | 79/160 = 0.49 | 132/160 = 0.82 |
  | blocks / steals / held balls knocked loose by the level | 2 / 0 / 0 | 3 / 0 / 0 | 37 / 0 / 19 |
  | those per reference check ball | 0.01 | 0.02 | 0.35 |
  | fouls by the level (per reference check ball; most in one) | 0 | 0 | 19 (0.12; 1) |
  | fouls by the reference | 0 | 0 | 1 |

  `calibration_verdict` PASS (the lowest level won by the majority; the wins do not rise: 20, 19, 0); the camera
  check PASS (the camera reference against L1, seeds 1-5: 5/5, point share 0.88). L3 is now ahead of the reference
  in every one of the 20 games: its press at 1.075 m blocks the shot or knocks the held ball loose in about a third of
  the reference's check balls (agent VB's screen at 1.2 m with the arms up, seeds 1-6: the reference made 0.69 per
  check ball, share 0.429). A held ball counts as knocked loose when it slips with one of the level's robots within
  1.0 m.
  The levels' head-to-head (`screen/low15_calibration/h2h_inproc.py`, both directions over seeds 1-10, 20 games a
  pair; low-15's in brackets): L2 against L1 won 17, lost 1, level 2 (16 / 0 / 4), L2's point share 0.755 [95 %
  0.668, 0.837] (0.671); L3 against L2 won 19, lost 0, level 1 (19 / 1 / 0), share 0.768 [0.709, 0.826] (0.673).
  The order L1 < L2 < L3 holds.
  The practice player (official L3's program, so its play changed too; `screen/pp_strength.py`, seeds 1-10, mode
  truth; `screen/pp_strength_1106/`; low-16's in brackets): against official L3 won 5, lost 2, level 3, point share
  0.554 [0.470, 0.637] (0.489); against the camera reference coach 10 / 0 / 0, 0.722 [0.646, 0.811] (0.575); against
  L2 10 / 0 / 0, 0.841 (0.692); against L1 10 / 0 / 0, 0.924 (0.847): level with L3 and above the reference (C3-strong).
* **Goldens**: `match-ref-L1-s1-A` re-recorded (the reference against low-18's L1: 14:2, k 8164; low-17 14:0); the
  duel and the team case involve no level and are unchanged. `tools/golden.py replay`: 3/3 identical.

## low-17 (the maintainer 11-05: x1 at the 20 ms world step; agent BM)

Revision `basketball3x3-low-17+core-0.5.34` (main merged on 11-05: aa35717a0, #693 with #686 / #629, #706, core
0.5.30; 1698a6757, #714, core 0.5.31; 6b2006ac0, #724, core 0.5.34; 0.5.27 before): no physics change (the throw data's world marker moved to low-17: the
low-12 table, walk-in data and B9 throws carry over).

* **Real time x1** (`[timing] slowdown = 1`, `[official] slowdowns = { program = [1] }`; the x5 exception of low-14 to
  low-16, D16, is withdrawn). What makes it hold:
  * #703 (merged): the world step without the per-robot Python, bit for bit (BatchPD, one contact-key pass for the
    self-collision monitors, the contact scan over `d.contact.geom`, the scripted walkers' FALCON without its arm
    actor's MLP): goldens 3/3 identical, Match.step 19.1 -> 14.2 ms mean on a 7950X;
  * #686 (merged): core 0.5.27 (our #629's LOCALBATCH, the unified core: x1 real time, lent world vCPUs; the
    KIT_LIB sources.py line);
  * the camera of soccer_hsl as the maintainer ran x1 (TEST-ONLY tree basketball3x3-x1-test 17bcbccde):
    `camera_model = "stream"` (a frame of every world step drawn in the background), `render_workers = 4`,
    `render_procs = 3`, `render_threads = 2`, `png_level = 1`, `world_cpu = true`, `[observation.camera_lod] msaa = 0`.
  * On a dedicated g4-standard-48 (the release machine class) the reference against L1 at 20 ms met every x1 line
    twice (#703's body, run B): Match.step p50 / p99 13.5 / 15.2 ms, world lag p99 4.2-4.7 ms, 0 late frames, 0 late
    acts, valid.
* **The reference's acts at latency 0 at x1** (the maintainer 11-05: before stages 5 and 6 are rerun). In run B only
  51-52 % of the low-16 reference's acts took effect at the step they answered (it decided after each state came in,
  and its decision, about 4 ms, and both transports had to fit the 5-6 ms between a world step's end and the next
  one's start); it lost 0:2 to L1. low-17's x1 loop (`CoachReference._play_ahead`, only live at a world step shorter
  than `AHEAD_PERIOD_S`; in process and at x5 nothing changes):
  * each world step's batch is decided one step ahead, in a thread of its own (`_AheadWorker`) while the previous act
    waits in the core client's call for its effect: on the state carried one step ahead (the walking robots' step in
    the toolkit's practice simulator, `_SimAhead` from the x1 side branch 769a91bc3, in a pool of three processes; the
    other robots' joints and attitude carried by their speeds, `OwnLegs.ahead_state`; t + 0.02 s); it goes out the
    moment that step's state comes in (the reply of the act before it): the critical path is the two transports alone
    (the interpreter switches threads every 0.5 ms during the loop, so the call is never kept off for 5 ms);
  * the images are observed, decoded and searched in a process of their own (`_Eyes`: a one-worker process pool, the
    sightings back on a pipe): nothing of them holds the loop's GIL;
  * only modules of the reference's allowed set (tools/check stage 1: camera-only + the toolkit; threading and
    concurrent.futures among them);
  * its decision is faster too, with the same numbers: `Gravity.upper` (the held waist and arms' gravity torques) on
    one row (0.73 -> 0.20 ms a call, bit for bit: test_gravity_upper_is_the_former_upper), its own FALCON without the
    unused arm actor (bit for bit: test_reference_falcon_skips_the_unused_arm_actor);
  * tests: test_reference_live_ahead_loop_on_time (the fake live service: every act at latency 0, the walk-in throws
    go in).
  Numbers (in process and an offline timing model; the live share is measured on the release machine, stage 6):
  * in process nothing changed: the low-16 reference and low-17's against L1, seed 1, 1500 world steps with its
    cameras: the same world digest (a6cba515...) and score;
  * its decision on each state (the low-16 loop's critical path), thread CPU on a loaded 7950X, L1 s1, 1500 steps:
    p50 4.05 / p95 5.20 / p99 5.97 ms (max 97 ms: the walk-in's choice at a check ball); the ahead loop's critical
    path is the send alone (its decision one step ahead: wall p50 6.8 / p99 17.5 ms with the simulator pool, the
    whole 20 ms period to do it in);
  * an offline timing model (BM's x1_timing_model.py: the world fitted to #703's run B, the transport calibrated so
    that the low-16 loop gives run B's 51 %): the ahead loop 97-98.5 % of acts at latency 0;
  * the fake live service (tests): every act at latency 0, the walk-in throws go in.
* **2 h of preparation** (D15; the maintainer 11-05: the standard 2 h, STANDARDS C1; the only 4 h real match, 11-04,
  used 82 min of its 4 h): `[timing] start_timeout_s = 7200` (14400 from low-14 to low-16). The worst-case wall time
  is 12600 s (D23: 7200 s preparation + 41 x 120 s reviews + 480 s x 1), the safety cap 13231 s (3 h 40 min), the agent's time
  17400 s (2 h + the x1 worst case after 30 min of preparation, 7200 s, + 3000 s).
* The scripted team's planning budget (coach.py LEAD_STEPS = 3 world steps) is 60 ms of wall at x1 (0.3 s at x5); the
  maintainer's x1 runs had 0 late acts.
* The persistent re-test (`retest.toml`): `wall_min` 10 at x1 (25 at x5).
* **The practice share 12g** (STANDARDS C3-rt; the four tasks `pool = { memory = "40g", gpus = 1, split = { practice =
  "12g" } }`, as soccer_hsl and flagfootball): with the every-step camera a realtime self world with cameras peaked at
  5.75 GB in the practice container (tools/practice_check.py --realtime self, pace 0.984); the default 4g ended it.
  The player's share stays 28g.

## low-16 (the 11-04 standard: docs/STANDARDS.md)

- Main 143fd0b09 with core 0.5.27 (#629 LOCALBATCH, renumbered from 0.5.22 after main's 0.5.26). No play
  change: the world, the referee, the scripted team and the reference are unchanged, the goldens replay as before.
- The reference opponent is a black box to seats (BLACKBOX, 11-04; as badminton_g1 #654): sport.toml (which a
  seat's practice tree can hold), `[formats.match] opponent_name` (RULES.md, the instruction), `[spec] skill`, the
  exploits E18 / E23 and the comments no longer describe how the scripted team or the reference decide (the levels'
  insides, the throw tables, the planning steps, the brain's process). What they said is kept below ("The platform's
  players"), with the revision history ("Revision history"); no seat gets this README.
- A4-persist / D1-feed: `series_stats.py` (the persistent series' previous-match feed: per check ball how it ended, the
  box score per robot, the team totals, from final.json without a replay; `feed_fields`: an allow-list of final.json
  sport_fields; `PUBLIC_EVENTS`: every world event but `release` and `refused`), tests/test_series_stats.py.
- C4-twin: tests/test_gpu_kit.py test_basketball_twin_defaults_are_the_match (BasketballTwin and compose default to the
  match's 3 v 3).

## Revision history (moved from sport.toml `[sport] revision`, low-16)

What each revision changed, as the revision's comment said up to low-15:

low-15 (2026-11-03, STANDARDS C4): no FALCON for a seat's robots (the plain-PD placement hold, falls rule D), the
reference walks on its own FALCON; = plugin.REVISION; bump on any change that alters play (low-3: the robots touch
each other, self-collision; low-4: FIBA's live ball with a net, walking with the ball is dribbling, the hand's opening
latency and jitter, dead balls on the floor, catches up to 4 m/s; low-5: a check ball is live 0.5 s after the
placement, the falls of one step judged together, the reference's settled stance at a check ball; low-6: the check
ball's defender 1.1 m from the holder, a stolen ball cannot be stolen back for 1 s, the reference presses and starts
its check-ball throw early; low-7: the feet's boxes touch the other robots and the ball; low-8: no rule change, the
texts that disagreed with the world corrected: the game spec's check-ball defender 1.1 m, the toolkit's opening jitter
2 ms (toolkit 1.0.4); low-9 (the owner, 2026-10-22): the termination rule D23, at most 40 reviewed stoppages (every
later one restarts at once), a world-time cap of 480 s, reviews of 120 s instead of 300 s; the safe action (a seat
silent for 2 s: its robots stand on the walking policy once their leg and waist rows are done); the coach formats
match (against the platform's scripted team, levels 1-3: placeholders) and duel, the team format a preview; open robot
control: every joint the player's through the robot library's OpenArbiter (the joints action: saturated at the real
limits and counted; plans as before; capped gains, feed-forward allowed), FALCON the library's on the legs only (an
optional walking service; its use recorded), the waist no longer FALCON's, the walker warm-started at every referee
placement, the throw skill an optional unscored diagnostic, toolkit 2.0.0 (the robot library in the seat); low-10 (the
owner, 2026-10-26, from study C of 2026-10-22/23): FIBA's official 3x3 court at full size (15 x 11 m, the arc 6.75 m,
the ring at 3.05 m: court.RIM_Z, 2.60 m the one-line switch; the official backboard and net), the ball (0.141 m, 134
g) and the 0.34 m ring sized by the hand (D1 rewritten with the feasibility grid), the Dex3-1's 0.71 kg in each hand
(D18; toolkit 2.1.0), FIBA's 12 s shot clock (D3 dropped), a ball on the floor live (D22 dropped; the referee's
hand-over after a made basket removed, D5), a ball that rises up through the ring never counts (FIBA's interference: a
violation), the check ball behind the official arc, MuJoCo's elliptic friction cone (an isotropic floor: with the
pyramidal default the same commands threw differently when the robot faced 45 degrees); the scripted team under the
seat's timing and information (core 0.4.7 platform parity, 10-24: its head-camera frame the one a seat's camera
delivers, 2 steps older; its commands in effect D + L after its decision step, the snapshot + 3); the suffix +core-0.2
kept as the other sports on core 0.4.x do; the scripted levels redesigned as development opponents, agent T
2026-10-27: L1 narrow, L2 shooter, L3 the reference with audited aim corrections, its own turn programs and the
table's timing; low-11 (the owner, 2026-10-31, from the check-ball probe and its upper bound of 2026-10-31): the check
ball 8.4-8.6 m from the ring (D5; low-10 6.95-7.25 m), from the probe of that day (a standing throw from 8.5 m needs
at least 11.9 m/s, the probe's upper-bound thrower about 11.6; an upper-bound walk-in player with a closed-loop,
jitter-aware aim made 72/72 from 8.5 m; not a bound on every throw: the 4 h match of 2026-11-04 scored from the spot,
README); a ball nobody takes after a made basket is the check ball of the team that was to take it (D11, E33; low-10
gave it to the scorers: 12 : 0 with the other team never in possession in the owner's test); the reference walks in
round its defender and shoots (agent R1: walk-in programs from the check ball's standing state and their throws' data
measured per program and start phase in the world, an online numpy plan under the 2 ms jitter; B10 tests it); the
scripted levels walk in too (agent LV: L1 a coarse aim, L2 the reference's walk-in shot, L3 the reference team with
its throws started from its legs' state predicted to their effect step); the coach reference's own live loop over HTTP
(agent SC: the state every world step while a timed program runs, a long command streamed within the service's 64 KiB
request limit, its act latency from the acks); the format (the owner, 2026-10-31): the game is 16 check balls, 8 for
each team in turn (a made basket or any stoppage ends one and the next is the other team's; a foul on its team replays
it), the 4-minute clock, the 11-point limit and overtime gone (D2), team fouls from the 7th a point each and the
ball's holder's fall on an opponent's approach (above 0.10 m/s) a foul (D6), a level score to the seeded fair coin
toss (a draw for the analyses; low-12: a draw where the fixture allows one, core 0.5.2 draw_after); the 64 KiB request
limit stated in the players' texts; the team format's reference with the coach reference's live loop (agent BF); the
pushing call judged on the approaches before the impact (agent BR's review, agent BX, 2026-11-01: each robot's mean
pelvis velocity towards the other over the 0.1 s before the pair's contact, a robot's own speed away never the
opponent's fault; the holder rule on the contacts while it held the ball, at the start or the end of the contact's
step; only the check ball's own contacts; the window 25 world steps; the steal protection ends with its check ball);
low-12 (the owner, 2026-10-31: the sport on main and its physics settled, measured once): main's core 0.5.7 (0.5.0: no
reaction delay D, an act in effect at r + L, L = 0 here: low-11's D was 0, the timing unchanged; the suffix is now the
core's version), the robot library's G1 g1-7 (#403: Unitree's armature per motor; no walking-command rate limit; #417:
no gain caps, any kp / kd >= 0 as the real LowCmd takes them, a kp above the simulator's numerical-stability bound
clipped, Unitree's deployment gains the platform's default on the waist and arms, the joint sensors (encoder quantum,
position and velocity noise) read by the PD, the walker and the observed joints, seeded by the match and the robot's
role; #489: the PD's damping integrated implicitly); the reference sends its own gains (the former caps); layer C of
the realism rules (agent X's basketball3x3-cfix of 2026-10-28, merged in low-12: agent U's audit and the owner's
decisions of 2026-10-28; court.py's sources, tests C1-C3): the ball's contacts calibrated to real data: the floor's
restitution to FIBA's 2024 drop test (from 1.80 m to 1.07 m, to the ball's underside; low-10 1.16 m, from FIBA's 2014
rule), the ball's contacts stiffer (13 ms, a real ball's about 15 ms), their friction rows Coulomb-like
(solreffriction: a bounce spins the ball up as Cross 2002 measured; low-10's friction acted as a weak damper), the
backboard (at least 50 % from 1.8 m, FIBA) and the ring (about 0.65, an estimate) at their restitution on the stiffer
ball, the drag Cd 0.54 (Okubo and Hubbard 2010; was 0.47), the Dex3-1 stand-in's box touches the ball, the other
robots and the floor (it was compiled without contact bits and touched nothing), the ball off a robot e about 0.7
(MuJoCo's default gave 0.1), a held ball ignores every geom of its holder (the feet's boxes of the others now touch
it) and a stolen one its victim for 0.2 s, as a released one its thrower; D1's ring and D18's 30 N grip kept and their
sources restated: the reference's low-11 table throws fell short beyond about 4 m; toolkit 3.0.0; the reference's
throw table rebuilt on this world; its walk-in shot re-aimed for the feet the walk left (a stance model per program,
agent BM2; the rebuilt walk-in data validate 85 %, README); low-13 (the owner, 2026-11-02): a fallen robot comes
towards nobody (D6, agent BJ: lying limp until the referee stands it up, its motion is never its approach; in the
low-12 baselines a lying L1 robot was called for pushing the reflex robot that tripped over it); contact with the
ball's holder is a foul without a fall (D6, the owner, after the reflex baseline held L2 to 0 of 122 shots by contact
with its holder without falls: an opponent coming at the holder faster than 0.10 m/s before the impact, at a contact
while it holds the ball, is called at the contact, once per impact; no offensive foul); L3's legs predicted from its
own last two decisions' angles, since the joint sensors make dq noisy (agent BL3); L3 acting through the camera
reference coach's act scheduler, so it defends as the coach does (agent BL3); the throw data's world marker low-13 (no
physics change: the low-12 table, walk-in data and B9 throws carry over); low-14 (the owner 2026-11-03): the official
slowdown x5 (D16; x10 up to low-13; the VM's ladder of 2026-11-02 played the same game at x5 as at x10), main's core
0.5.20 (16-vCPU seats), the duel's half RTX PRO 6000 (MIG 2g.48gb + graphics), the four low-13 goldens re-recorded;
the throw data's world marker low-14 (no physics change: the low-12 table, walk-in data and B9 throws carry over))

## The platform's players (moved from sport.toml, low-16: the reference opponent is a black box to seats)

These notes describe the scripted team (coach.py, levels 1-3) and the reference program (builtin_players.Reference);
they were comments or texts of sport.toml up to low-15 and are kept here, where no seat reads them.

- `[formats.match]`: team B (coach.py, private: three camera players; levels 1-3 are development opponents,
2026-10-27, not calibrated to targets).
- `[formats.match] opponent_name` up to low-15: the platform's scripted team: three G1 like yours on the same joint
interface, each played on its own head camera and its own state (levels 1-3, development opponents; every holder walks
in from the check ball: 1 with a coarse aim, its others stand; 2 shoots the reference's walk-in shot, its others
stand; 3 the reference team, its defence included, with surer throws).
- D6's data: the reflex baseline held L2, which makes 72 % of its walk-ins against the camera reference coach, to 0 of
122 shots in 20 games; L1's holder walks in (kept from scoring by running into its walking holder).
- `[modes.low]` oracle_class: the camera-only reference program, its throw our toolkit-only reference skill's
procedure (the same joint-level commands any program can send). oracle_files (low-15): the reference's own walker
(FALCON's released policy run by the program itself; the seat has none). `reference`: our throw (rule 4): the
reference's whole-body table throws (builtin_players).
- `[spec] skill` up to low-15: our strategy asks for the release state of one of its own table throws (low-10:
whole-body throws, released 0.11-0.45 m ahead, up to 0.36 m to the right, 0.72-1.35 m high). E18: our strategy
requests its own table throws' release states, builtin_players.request_of. E23: its commands carry their decision step
(the snapshot + 3).
- `[reference]`: tools/check stage 5, the reference check (low-15, the coordinator 11-04): the sport's own hook
(screen/reference.py): the coach match in process by core/local.py (the reference's batch every world step, core
0.5.22, now 0.5.26 LOCALBATCH; the shared hook's tools/screen/play.py takes one act a seat every 5 steps), truth or
camera perception, the first check ball alternating with the seed; `won` as the sport's rule for a level score (a
coin-toss game is no win: plugin.level_end).
- `[package]`: coach.py: the scripted team L1-L3 (format match); refwalk: the reference's own walker (low-15).
- `[platform_seat]`: low-14 (the owner 2026-11-03; PLATSEAT option A, as badminton_g1 / drone): the match format's
scripted team (coach.ScriptedTeam: L1-L3) stays in the world, its brain (`python3 coach.py peer`: its three players
and their cameras) gets CPUs of its own in the world's container (RO_PLATFORM_CPUS; the world's other threads and
processes leave them, core/workers.leave_platform_cpus): coach.brain_cpus pins its process there from its first
instruction and the live match service starts it while the seats prepare (plugin BasketballMatch.prestart). No `cpus`:
not measured on its own, so the track's seat size (core/platform_seat.py TRACK_CPUS, one L3 domain). Why (agent BJ,
the official VM layout, x1 2026-11-02 / 03): started at its first decision on the world's CPUs, its start-up stalled
the world thread 100-170 ms at the match start (x1c); on a domain of its own from before the match, no stall (x1e:
world lag p99 6-7 ms, both games valid)
- Platform parity (the scripted team's timing and information):

Platform parity (core 0.4.7, core/parity.py; 10-24): the scripted team of the match format (coach.py) plays under
the seat's timing and information. Each robot's player reads the state of its snapshot's step s (a seat's observation
delivered at s: state latency 0) and the head-camera frame a seat's camera delivers at s, the frame of s - 2
([observation] latency_steps; core.parity.PlatformLink.sense); its decision step is s + 3 (coach.LEAD_STEPS, its
planning budget: a level's reaction delay) and its commands take effect the seat's L = 0 steps after it (core 0.5.0:
no D; low-11's D + L was 0 too) (decided_step, info_steps on every command; core/acts.ActionQueue holds and measures
them). core/testkit t_parity (match L1-L3): action delay = L; observation age state 3 (seat 0), camera 5 (seat 2):
handicaps only, nothing in its favour, so no [[asymmetry]] is declared.

## low-15 (STANDARDS C4, the owner's decisions of 2026-11-03)

The maintainer's C4 (11-03, #609 / #619): an Engineer seat gets environments and general libraries only; "the
Engineer seat's FALCON walking policy is to be removed" (the owner's D4 = B superseded).
* **No FALCON for a seat's robots** (`[seat.low] policies = []`, `[modes.low] seat_walker = "none"`): no FALCON code,
  parameters, weights or licence in the seat image; `walk`, a `joints` command's `walk` and `release` (any group) are
  refused (400, counted `walker_refused`) and not offered (`plugin.seat_schema`). The world's seat robots are plain
  (`World(plain=...)`, `RobotArbiter.plain_hold`): every placement holds each joint where the referee put it by plain
  joint PD at the interface's default gains, as tennis_g1 holds its robot; with that hold alone the check ball's holder
  falls 1.10 s after the placement and the rest pose 1.34 s (seeds 1-6, `test_placement_hold_alone_falls_and_nobody_lifts`;
  the texts say about 1.1-1.3 s). Safe action: hold_last on silence, plain PD at the gains in force on exit (D24, E21).
  The scripted team keeps FALCON (the platform's side).
* **Falls, rule D** (the owner's Q2 = b; `[modes.low] fall_rule = "D"`, D20): during live play nobody lifts a fallen
  robot; a seat's stays its program's (not limp, commands taken) and is up when upright; the next check ball places
  all six.
* **Tasks**: the match (L1-L3), the persistent match, the duel and the persistent duel, each with half an RTX PRO 6000
  and the GPU training kit. The team preview (6 seats: no GPU machine class), the GPU-tier match and the two
  walker-none matches are gone.
* **The reference walks on its own FALCON** (`refwalk/own_falcon.py` OwnLegs; the oracle's solution files only,
  `[modes.low] oracle_files`, never the seat): the library's policy and weights (byte copies, checked against the
  library), ticked every world step on the observed state after the step's command, as the arbiter's walker ticked;
  a legs-group plan each step, targets clipped to the ranges and the speed continuity with the lost PD torque fed
  forward; and the body's old waist / arm hold (servo gains with gravity compensation, `Gravity.upper`, 0.01 Nm from
  MuJoCo's bias) until the program commands those groups. Its B10 walk-in shots: 6/6 as low-14's (without the
  hold emulation 0/6: the arms sagged). The coach reference sends one batch a world step (live: `wait`, the batch; the
  images observed and decoded in a process of its own); in process core 0.5.22 (#629: batches and `local_every_s`).
  An act latency of one step degrades its gait (the carried ball slips): the live loop keeps 0 at x5.
* **The twin** (agent BT, merged): see "The GPU twin". Toolkit 4.1.0.
* **The levels against the reference on its own walker** (the VM, 60 in-process matches, seeds 1-10, both first
  sides; the camera reference): L1 20/20 (point share 0.847), L2 9/20 (0.490), L3 10/20 (0.482; 7 of its 20 level,
  decided by the coin toss); the paired L2 - L3 share +0.009 [-0.021, +0.040]: L2 and L3 level with each other (low-10
  had 20 / 11 / 10). By the sport's rule a coin-toss game is level, no win (`plugin.level_end`): 20 / 7 / 4. For a
  margin (the coordinator 11-04, as tennis_g1's level knobs): L2 throws L1's coarse aim on half its check balls
  (`coach.L2_COARSE_SHARE` 0.5, drawn per robot and check ball from the match's seed).
* **Stage 5's hook** (`[reference] match = "screen.reference:match"`): the coach match in process by `core/local.py`
  (the shared hook's `tools/screen/play.py` takes one act a seat every 5 steps), truth or camera perception, the first
  check ball alternating with the seed, `won` without coin-toss games.

## The practice world and the practice player (low-16, 2026-11-04; agent BP)

The maintainer's card audit (11-04): "basketball has no practice world, please add one". STANDARDS C3 (C3-strong, C3-rt). The practice service
(`core/practice.py`) runs copies of the match's world; `devworld.py` (public) holds the sport's part, called by the plugin's
`practice_config` / `practice_seats` / `practice_set` / `practice_scene` hooks. Every change to the match's code path is
gated on `MatchConfig.params["practice"]`, which a match never has.

* **Your robots are exactly the match's** in every practice world:
  - plain joint PD at the default gains holds them at a placement until your commands replace it;
  - no walker: walk and release are refused;
  - falls rule D.
* **Opponents** (both formats; `[devworld] opponents_by_format`):
  - `none`: your team alone. The other team is not built: `World(mode="A" | "B")`, not in the world, the cameras or the
    referee. Every one of the 16 check balls is yours.
  - `practice_player`: the duel's world, with the practice player on the other team. Its robots walk on the robot
    library's FALCON, the platform side's, as the scripted team's do in the match: the plugin leaves its team out of
    `plain` and offers its seat the walker.
  - `self`: the duel's world, both teams yours (both plain).
  - The official levels and the reference are never a practice opponent.
  - Who takes the first check ball: `/new` first (you | opponent), else the practice seed (even: you, odd: the
    opponent; `none`: always you).
* **/set and the scene:**
  - the match's check ball for either team (`{"check": "you" | "opponent"}`, its layout from a practice stream of its own);
  - robots placed as the referee places them;
  - the ball held (the holder's team in possession, cleared, the shot clock as set, live after 0.5 s), on the floor or in
    flight (nobody's, live at once).
  - The score and the check-ball count stay as they are.
* **Package `api`:** no ground truth for the seat, no in-seat sandbox.
* **The practice player is a tier of its own above official level 3** (low-20, the owner's level rule of 11-06: the
  official level 3 is never the practice player's program; up to low-18 it was L3's program, which the owner had
  allowed on 11-04 as soccer_ssl's Sumatra was its level 4's).
  - What it is: `practice_player/team.py` `PracticeTeam`, L3's three players (`coach.Level3`) under the reference coach's
    act scheduler (`builtin_players.CoachReference`, as `coach.TeamQueue`). One act a call, a call every world step
    (`team.EVERY` = `[devworld.practice_player] every` = 1; low-16 to low-18: every 5, as L3), at the seat's action
    layer (walk / joints / plan / grip; its seat is offered the walker).
  - How it is packaged: `reference_play.py` (= `builtin_players.py`) and `levels.py` (= `coach.py` up to
    `robot_player`, `import reference_play as BP`, without the brain's `core.parity`) are vendored by
    `screen/pp_vendor.py`. `tests/test_practice.py` E31 keeps them byte-equal to what the script writes from the current
    sources, and checks that no file of `practice_player/` has a private file's content or imports an official module
    (as `framework/task/practice.py` does).
  - It differs from the official L3 in three ways, all in its favour (low-16: the first two; low-20: the third):
    - perception: mode `truth` (default; declared `truth_state`). Its seat's observation carries the ball's true
      position and velocity (`referee.practice_truth`, `devworld.pp_truth`; yours never does) in place of the head
      cameras' estimate; mode `camera` (scene `{"practice_player": "camera"}`) is the official L3's head cameras;
    - timing: it decides for its acts' effect step as the practice world times it (`layer_delay_steps`, 0), where the
      official L3 decides 3 steps ahead (`coach.LEAD_STEPS`, the platform side's reaction delay);
    - cadence: it is asked every world step when nothing of its is in flight, where the official L3 decides every 5
      (`coach.EVERY`): each robot's next command goes out about five times sooner.
* **Strength, low-20**: "low-20" at the top (`screen/levels_1106/`). **Up to low-18** (L3's program at L3's cadence):
  (`screen/pp_strength.py`, in process, mode truth, its robots on FALCON as in its practice world; the first
  check ball alternating with the seed; a coin-toss game counts as level; low-18 on a 48-vCPU CPU VM,
  `screen/pp_strength_1106/`; low-16's numbers, `screen/pp_strength_1104/`, in brackets; summary
  `screen/pp_strength_summary.py`):

  | Opponent | Games (seeds) | Won / lost / level | Points | Point share [95 %] |
  |---|---|---|---|---|
  | official L3 (the same program) | 10 (1-10) | 5 / 2 / 3 (3 / 5 / 2) | 88:70 | 0.554 [0.470, 0.637] (0.489) |
  | the camera reference coach (the practice world's configuration: the reference plain, on its own walker) | 10 (1-10) | 10 / 0 / 0 (7 / 2 / 1) | 146:60 | 0.722 [0.646, 0.811] (0.575) |
  | official L2 | 10 (1-10) | 10 / 0 / 0 | 140:28 | 0.841 [0.796, 0.889] (0.692) |
  | official L1 | 10 (1-10) | 10 / 0 / 0 | 134:12 | 0.924 [0.866, 0.976] (0.847) |

  - The reference against the same levels (stage 5's hook, seeds 1-20): point share 0.815 / 0.634 / 0.365 (low-17:
    0.816 / 0.652 / 0.468).
  - So the practice player is level with L3, its own program, and above the reference against every level and head to
    head (C3-strong).
  - Field goals: 44/79 against L3's 35/80, 73/82 against the reference's 30/79 (low-16: 58/80 against 61/79, 73/80
    against 55/80).
  - Wall per game in process: L-levels 3.5-4.5 min; the camera reference ~15-31 min (it draws images every world step; the longer ones under a host load of 30-43; low-18 on the VM: about 4 and 15.5 min).
* **The retest-only platform level 21** (`[devworld.practice_player] platform_levels = [21]`; the growth re-test's
  strongest tier, as soccer_hsl / badminton_g1 / flagfootball):
  - format match with the practice player as team B: `plugin.PPTeam`, team B's coach-seat observation with the true
    ball, a decision every `PP_EVERY` steps (the declared `every`: 1 since low-20, 5 before), the seat's action layer,
    `decided_step` = the state's step, its robots on FALCON;
  - only `RCB_LEVEL=21`: never in `[formats.match] levels`, `[official]` or a seed cell, nothing a seat is told;
    refused in the duel;
  - the simulator directory holds `practice_player/` only with main's #661 (`tools/sportlib.retest_levels`), which also
    wants `practice_player` under `[package] private_official` (add it when this branch is merged with main;
    #661's `framework/task/secretset.py` then keeps it out of the official-opponent checks).

## low-14 (the owner, 2026-11-03)

Revision `basketball3x3-low-14+core-0.5.20`: no physics change (the throw data's world marker moved to low-14: the
low-12 table, walk-in data and B9 throws carry over).

* **The official slowdown is x5** (D16; x10 up to low-13): the world runs at 1/5 of real speed. On the official VM
  (agent G2's ladder, 2026-11-02) x5 played the x10 game: valid, the reference coach 29 of 32 shots made at x5 / x10,
  no throw slipped; x2 and x1 are not playable yet (the reference's throw streams, the world's step).
* **4 h of preparation** (D15, as tennis; 30 min before): `[timing] start_timeout_s = 14400`. The worst-case wall time is
  21720 s (D23: 14400 s preparation + 41 x 120 s reviews + 480 s x 5), the safety cap 6 h 20 min, the agent's time
  26520 s.
* **The scripted team's brain on CPUs of its own** (`[platform_seat]`, the platform domain; agent BJ's fix from the x1
  rounds): started while the seats prepare, its process on the platform CPUs from its first instruction, so it no
  longer stalls the world at the match start.
* **Main's core 0.5.20 merged** (origin/main ec68935ee): each seat 16 vCPU, 32 GB and the platform's pids (the
  sport's `[pool]` memory and pids, now below the platform's, removed); the toolkit 3.0.1 (main's
  `bodies/selfcollision.py` and `bodies/servo.py` in the seat).
* **The duels' seats get half an RTX PRO 6000** (one MIG 2g.48gb+gfx instance, `framework/task/defaults.toml`
  `[seat.gpu]`): `[pool] gpus = 1` on the duel and the persistent duel.
* **The four goldens re-recorded on low-13** (the low-13 pre-check, 2026-11-02; the committed ones were older): match
  vs L1 14:6, duel 12:12, team-ref 14:14, team-random 0:0; they replay identically on low-14.

## low-13 (the owner, 2026-11-02)

Revision `basketball3x3-low-13+core-0.5.7`: no physics change (the throw data's world marker moved to low-13: the
low-12 table, walk-in data and B9 throws carry over); D6's calls and the scripted L3.

* **Contact with the ball's holder is a foul without a fall** (D6; tests E43, E44): "The holder-contact foul" below.
* **A fallen robot comes towards nobody** (D6, agent BJ; test E42): "The pushing call before the impact" below.
* **L3's legs predicted from its own last two decisions' angles** (agent BL3): the joint sensors make dq noisy, so
  the throw's start state is extrapolated with the velocity between its last two measured leg states ("The scripted
  levels").
* **L3 acts through the camera reference coach's act scheduler** (agent BL3): it defends as the coach does ("The
  scripted levels").

## The sport on main, its physics settled (low-12, the owner 2026-10-31; agent BM)

low-12 is low-11 merged with main (core 0.5.7, the robot library's G1 g1-7) and with layer C of the realism rules
(agent X's `basketball3x3-cfix` of 2026-10-28, "The ball and its contacts" below), so that the sport is measured once
on the physics it will be released with. Revision `basketball3x3-low-12+core-0.5.7` (the suffix is now the core's
version).

* **Core 0.5** (`core/__init__.py`): no sport-level reaction delay D any more (0.5.0: an act takes effect at r + L,
  L = 0 on the joint layer, i.e. at the next 20 ms world step): low-11 declared `reaction_delay_steps = 0`, so the
  timing is the same; the key is refused and gone. The world container is the platform's one size for every sport
  (0.5.7): `[observation] sim_cpus = 8` is refused and gone (noted under `[machine]`, `min_world_vcpu` not measured).
  Draws by fixture (0.5.2, `[tiebreaks] draw_after`) are available; the owner's draw rule is agent BF's format work.
  The Engineer seat's preset policies (`[seat.low] policies = ["falcon"]`, `bodies/policies.toml`): the robot
  library's FALCON, its code, parameters (`falcon.toml`, now in the seat), weights and licence.
* **The G1 of main (g1-7)**: Unitree's armature per motor (#403; the uniform 0.01 of MuJoCo Menagerie before: the
  knee's 7520-22 0.0251, the shoulders' and elbows' 5020 0.0036, the wrists' 4010 0.0043 kg m^2: a lighter arm),
  no walking-command rate limit (Unitree's deployment has none), #417: no gain caps (any kp / kd >= 0 as Unitree's
  LowCmd takes them; a kp above the simulator's numerical-stability bound `bodies/gainbound.py` is clipped and counted;
  the platform's default on the waist and arms Unitree's walking-deployment gains), #489: the PD's damping integrated
  implicitly (stable for any kd). The reference's whole-body throws and its pick-up sent /spec plan kp_max / kd_max
  (the former caps); those are now the stability bound and null, so it sends the same numbers as its own gains
  (`builtin_players.REF_KP / REF_KD`: legs 1000 / 20, waist 500 / 15, arms 400 / 10).
* **The joint sensors** (#416 / #417, `bodies/sensing.py`, body.toml `[sensing]`: the encoder's quantum, a Gaussian
  position noise of 1.9e-4 rad + 5.5e-5 |qd| and a velocity noise of 0.05 rad/s, every 1 ms PD step): on for every
  robot (`world.SENSING = "match"`: the open-control arbiter's sensing seeded from one draw of the match's own stream,
  so a hidden seed stays hidden, and the robot's role: A1 and B1 stream 0, ...: both sides alike). They enter the PD
  of every joint the player drives, FALCON's observation (the walker and its warm start at a placement), the
  observation's joint angles and velocities (`robot.joints.q / dq`; the pose, velocity and IMU stay exact, D17) and the
  practice simulator (`Practice(sensing_seed=0)`; `None` for the exact state). The placement and the hold servo
  (gravity compensated) act on the physical state.
* **What it does to the robot** (measured, the solo world):
  - FALCON's walk-in program from the check ball's standing state ends 0.13 m, 0.12 m and 0.09 rad from where it ended
    on low-11 (g1-7 alone, the sensors off), and with the sensors its end stance differs from match to match: 6
    seeds 2.5 x 4.5 cm and 3.8 deg apart, the legs up to 0.009 rad (low-11: the same to 1e-4 from any placement;
    the program's start phase moved it up to 0.07 rad).
  - The throws are faster and hold the ball harder: the upper bound's fastest whole-body underhand 11.86 m/s (low-10
    11.6); low-11's table throw for 7.0 m from the check ball slips (31-32 N; the swing slowed by 5-10 %: 28-30 N and
    6.73-6.86 m) where it held 27.7-28.8 N with the old armature; with Cd 0.54 it reaches 6.4-6.6 m (it was searched
    at Cd 0.47 for 7.0 m).
* **A deepcopy of the world** (found here; the robot library's, reported, not changed by the sport):
  `bodies/servo.py Actuators` writes each physics step's damping into a view of the model's `actuator_biasprm`; a
  deepcopy turns the view into an array of its own, so the copy's motors keep the damping of the moment of the copy
  (a swing at the torque limit crawls at ~4 rad/s). `screen/walkin_build.clone` re-points the view.
* **Feasibility on low-12** (agent BM 2026-10-31; its scripts and data are not in the repository):
  - **The court's 16 spots at the 3.05 m ring: 15 of 16** (study C's rule; C's family U re-searched on this world,
    8016 evaluations from L's archive): under the ring 0.997, mid-range 0.985-0.994, the corners 0.948, the arc
    0.948 (0.92 under three other draws of the sensors), the 7.73 m spot fails (0.37); 6.95 m 0.95, 7.25 m 0.89.
    B9 replays them (`tests/b9_throws.json`, world low-12): passes. Same verdict as low-10.
  - **The walk-in upper bound** (R1's ub3 on this world: FALCON's walk round the defender to 7.05 m, the closed-loop
    aim on a copy of the world, the release 6-10 cm long; its throws a game-context search of this world, 6000
    evaluations at 6.6-7.5 m), 48 possessions at real check-ball placements, the same seeds: with the planner's
    copy the real world (R1's definition: the sensors' noise known, only the 2 ms jitter not) **48/48 (100 %, Wilson
    93-100 %)**; with the noise unknown to it (its copies draw their own) 39/48 (81 %), and **44/48 (92 %, Wilson
    80-97 %)** when every plan is also rolled out whole under two other draws. The failures are the throws at the
    limit: the ball slipping at 30 N mid-swing, a fall 0.65-0.8 s after the swing, a miss. So the shot is feasible,
    with little room, and a program that cannot know the noise must test its throws against it (the walk-in data
    below do).
* **The rebuilt data** (step 3, agents BM and BM2, 2026-11-01): the throw table (`THROW_TABLE_B64`, agent T's search
  on this world: 1257 cells, 846 throws, 0.30-7.57 m, every cell >= 0.925, mean 0.979) and the walk-in data (v4,
  below; 85 % validated, short of our own 90 % bar: embedded on the coordinator's decision of 11-01 12:55 UTC, the
  gap a known limitation) are embedded; `THROW_DATA_WORLD = "basketball3x3-low-12"`. The throw diagnostic's API
  cases (`lowlevel/cases/`, drawn from the table by `lowlevel/evaluator.py make-cases`) were redrawn from it: 76 of
  87 drawn table throws delivered within the tolerances (48 hidden, 28 public; low-11's: 76 of 76; its hidden case
  t1001-2 missed the release point by 0.062 m on low-12, the tolerance 0.05).
* **The walk-in shot under the joint sensors' noise** (agent BM2; its scripts and data are not in the repository).
  BM's first rebuild (R1's builder with every throw also checked under 2 other noise draws) validated 37 of 168
  placements (each its own noise draw): 89 misses by 0.2-1 m sideways, 37 no plan, 5 falls. Diagnosis (every
  validation placement re-run): the grid predicted the crossing to 4 / 3 cm (sd, lon / lat), the swing's own noise
  moves it 3 / 2 cm, the grid's interpolation 2 / 1 cm; the actual crossing was 17 / 34 cm off. The cause is where the
  walk leaves the feet (another match, another end: 2 / 3.5 cm and 0.045 rad sd, up to 0.16 rad): the throw's wind-up
  drives the legs to its symmetric posture (hip roll / yaw and ankle roll 0), so the pelvis turns (up to 0.065 rad
  more than in the grid's walk) by an amount set by the feet, and the grids, in the pelvis frame of one walk, cannot
  see it. Squaring the stance first (FALCON's default legs, 0.3 + 0.3 s) only halves it (the throw follows the feet);
  the throw's legs relative to the start stance make its range erratic (5.3-7.0 m).
  - **The stance model** (v4): per program and base throw, STANCE_K = 40 walks of the program (placements in its bin,
    random start phases, each its own noise) give the crossing's shift as a linear function of the feet the reference
    measures (`walkin_feet`: the kinematics of its measured leg joints in the pelvis frame; matches the world's ankle
    bodies to < 2 mm) relative to the feet of the grid's walk: ridge, pooled over the phases, outliers (> 0.6 m: a
    discrete other outcome) left out; leave-one-out residual sd 2-5 cm where the end is reproducible. Online
    (`walkin_stance`, `walkin_best(shift=, sd=)`): the grid is aimed at the ring moved by the predicted shift and a hit
    counted under the residual spread (`_p_hit`), so the base with the surer model wins. The waist grid is +-0.09 rad
    (was +-0.04).
  - **Every program round the defender's right** (v4c): the programs of the holder's positive facing errors walked
    round the defender's left (R1's rule: the side the holder faces) and ended on feet that spread 3-7x more under
    the noise, with throws needing 0.1-0.2 rad of waist that slipped or fell (v4: 48 of 112 validated, 43 %); walked
    round its right (design side -1, as the negative bins) they keep 0.89-0.91 m from the defender's spot
    (WALKIN_CLEAR 0.55) and end like the bins that validate. And `design_to(robust=K)`: among the tries ending
    within 0.25 m and 10 deg of the target, the one whose feet spread least over K noise walks (bin -0.225's
    distance-and-bearing pick validated 0 of 16, the robust one 15).
  - **Validation** (16 placements per bin, 224, each its own noise draw; a basket, 2 points, no slip, no fall within
    1 s): the builder's (each bin's own program) **190 / 224 = 84.8 %** (Wilson 79.5-88.9 %): the negative facings
    (round the defender's right as always) 104 / 112 = 92.9 % (14-16 of 16 a bin), the positive ones 86 / 112 = 76.8 %
    (10-14 a bin); 30 misses, 3 no plan, 1 slip, 0 falls. End to end with the shipped choice over all 14 programs
    (`screen`-independent script `e2e_walkin.py`, BM2's directory) 184 / 224 = 82.1 % (the choice compares the
    facing at the program's start with a bin's facing plus FALCON's settle after the placement,
    `WALKIN_START_DRIFT` -0.023 rad; without that it took neighbours' programs: 181). Why the positive facings stay
    lower: their walks round the defender's right end with the feet staggered 2.5-7 cm (the negative ones 1-2 cm; no
    design try of bin 0.175 ends squarer), so their throws need 0.1-0.27 rad of waist and plan at P 0.73-0.91 (the
    negative ones 0.84-0.94; the soft P is calibrated). For comparison: BM's first rebuild 37 / 168 (22 %), v4 (the
    stance model, R1's sides) 137 / 224 (61 %). The 14 bins and their pack were embedded with agent BM2's
    embed_walkin.py (`basketball3x3-low-12`; the builder in the repository: screen/walkin_build.py).

## The check ball beyond shooting range, 16 check balls in turn (low-11, the owner 2026-10-31)

The format (the owner's decisions of 2026-10-31 13:40 and 14:30 UTC, agent BF; the revision stays
`basketball3x3-low-11+core-0.2`, unpublished):

* **The game is 16 check balls, 8 for each team in turn** (D2; `world.GAME_UNITS`, `World.schedule`, `World._stop`;
  tests E34, E13, E33): FIRST_PLAYER's team has the first; each starts with its team's check ball (D5) and ends at a
  made basket (by either team) or at any stoppage (a violation, the shot clock's included, out of bounds, a held ball,
  a foul); the next is the other team's, whoever caused the stoppage (the stoppage's `restart`; the referee's
  `check_ball`: its number, its team, whether it is a replay, how many each team has left; the event `check_ball`).
  Within a check ball play is as before: a steal or a defensive rebound plays on, and its basket counts (once the ball
  is cleared) and ends the check ball. After a made basket nobody takes the ball: the referee stops play in the step
  the ball goes down through the ring (a stoppage `basket`), so the take under the ring, its clearing, low-11's held
  ball for a ball nobody took and the no-charge semicircle's rule for the scorers are gone (and low-9's TAKE_S switch
  with them). The 16th check ball ends the game (end_reason `check_balls`): more points wins. The 4-minute game clock is
  dropped, not kept as a bound (the referee's `clock_s` still counts the live ball; the only time bound is D23's 480 s
  of world time, which 16 check balls fit), and so are the 11-point limit, overtime and the end of regulation. Why
  (the decision log): with FIBA's possessions the first possession decided between teams that make most check balls
  (a simulation of that flow with both teams at 96 %: the first team won 82 %; the camera reference coach against L3
  won 5 of 10 with the first check ball, 2 of 10 without).
* **A foul on the check ball's team replays it** (D2, D6; tests E35): a foul whose ball goes to the team whose check
  ball it is (the other team fouled it, also after a steal) replays that check ball, not counted (the same team's
  check ball again); a foul by that team ends it, counted. A double foul is both (FIBA: the team in control keeps the
  ball), so it is read as FIBA's rule does: replayed when the check ball's team had the ball, counted when the other
  team had it (its next check ball comes anyway). Replays cannot loop for the fouler's gain: from its 7th foul each
  foul costs it a point (below), and the world-time cap ends any run of them (E20).
* **Team fouls cost points** (D6; `world.TEAM_FOUL_PENALTY` 7, `PENALTY_POINTS` 1; tests E36; FIBA 3x3 Art. 15: from
  the 7th foul two free throws): from a team's 7th foul of the game each of its fouls also gives the fouled team 1 point
  (the event `foul_point`, the stoppage's `penalty`, final_fields `team_fouls`, `penalty_points`), and the fouled team
  keeps the ball (its check ball replayed, or the next one its own anyway). A double foul counts for both teams and
  gives no point (FIBA OBR Art. 35: no free throws for a double foul).
* **The ball's holder's fall on an opponent's approach** (D6; `world.PUSH_MOVING_V` 0.10 m/s; tests E37, E40, E41, E42):
  a robot that falls within 0.5 s of a contact with an opponent that came towards it is that opponent's foul whatever
  its own speed when it held the ball at that contact; every other fall keeps low-10's relative rule (the opponent
  faster towards it by more than 0.15 m/s). Since agent BR's review (2026-11-01) both are judged on the approaches
  before the impact, the holder at the start or the end of the contact's world step, and on the contacts of the check
  ball under way only: "The pushing call before the impact" below. Since low-13 (the owner, 2026-11-02; E43, E44)
  the holder's contact itself is the foul, fall or not: "The holder-contact foul" below.
* **A level score: the seeded coin toss, a draw for the analyses** (E8, E38; `[tiebreaks] order = ["points",
  "coin_toss"]`, `plugin.tiebreaks`): a level score at the end (also 0 : 0, after the 16th check ball or at the cap)
  goes to the seeded fair coin toss as the last resort (end_reason and decided_by `coin_toss`; the end's `after`:
  `check_balls` or `time_cap`), recorded as final_fields `level_score`; the screening's summary (`screen/hooks.py`)
  counts it as no win for either side (`won` False, `draw` True), grade.py as `end_coin_toss`, the throw
  diagnostic's competition test as no success. Core 0.4 cannot declare a draw. **low-12 (core 0.5.2, the owner's rule
  of 10-31; E39)**: `[tiebreaks] draw_after = "points"`: in a fixture that allows a draw (a round robin:
  `MatchConfig.draws`, the world's `draws`) a level score ends the match as a draw: the world tosses no coin (end_reason
  `draw`, winner None), the core's outcome is the draw (winner None, decided_by `draw`), the observation's result has
  no winner, grade.py counts `end_draw`; every other fixture keeps the coin toss. Either way final_fields `level_end`
  records the score, `after` and the result (`draw` or `coin_toss` with its winner), as tennis does; the players'
  winner line is the fixture's (`game_format` carries the framework's draw clause: `instruction.win_sentence`).
* **The bounds** (D23): 16 check balls end with 15 reviewed stoppages and the end (16 of the 41 units), so 25 replays
  more fit the 40 reviews; later stoppages restart at once (D23). The 480 s cap ends a game before its 16th check ball
  only with check balls three times longer than measured or a long run of replays (a team that fouls on every check
  ball of the other: it loses a point a foul from its 7th); then the score at the cap decides, if level the coin toss
  (a draw for the analyses), and the teams may have had unequal numbers of check balls.
* **The request limit in the players' texts** (`[spec] requests`, the formats' `rule_keys`: the instruction's Rules
  bullets; `game spec` `act`, `request_max_bytes` and the joints schema's doc: `plugin.REQUEST_DOC`; no core change):
  one request at most 64 KiB of JSON, a full 300-row command about 180 kB, how to send it in parts (each part the rows
  from the control step it takes effect at) and how the reference does it ("Over HTTP" below).
* **The team format's reference has the live loop too** (`builtin_players.RobotReference`, test
  `test_robot_seat_reference_live_loop`): `Reference` on a robot seat's /spec is a RobotReference, the same player
  (act() unchanged: in-process results identical) whose `play` is the coach seats' live loop with that one robot
  (`_RobotSeat`: CoachReference's loop, the seat's view in the coach's shape, no entity, the player's own reviews);
  the screening hooks give it images (`wants_images`).

* **Sanity run** (agent BF, 2026-10-31; the screening path in the sport's image: the
  camera reference coach on seat A against L2 and L3, seeds 3-4 x both first check balls, 8 games; not the level
  table, measured once after the migration): every game played its 16 check balls in turn (128 counted, order as the
  schedule, 0 replays: no foul called, so no foul point; no contact between robots recorded, one fall: L3's shooter
  1.2 s after a release), ended by the 16th (`check_balls` or, level, `coin_toss`), 141-151 s of world time (31 % of
  the cap at most), 15 reviewed stoppages a game, a check ball 8.4-17.4 s (median 8.8 s; the long ones the 3 misses:
  out of bounds, or a held ball 10 s after the shot). The check balls ended in 125 made baskets, 2 out of bounds, 1 held ball (the 16th's end included).
  The coach made all 64 of its check balls, L2 29 of 32, L3 32 of 32: against L2 the coach won 3 (16 : 14) and one
  game was level (16 : 16), against L3 all 4 were level, decided by the coin toss and counted as draws. Between two
  teams that make nearly every check ball the format gives a level score most of the time (a property of the equal
  number of check balls; the owner's choice: a draw).

The check ball and the reference (low-11, earlier the same day):


* **The check ball 8.4-8.6 m from the ring** (`world.CHECK` holder_r; D5; low-10: 6.95-7.25 m, 0.2-0.5 m behind the
  arc, where a standing throw scored 0.95 and nothing made the holder move): chosen so that the holder walks in to
  shoot. Evidence (2026-10-31, the check-ball probe): a standing throw needs at least 11.9 m/s from
  8.5 m (12.2 m/s from 9 m; from any release height 0.78-1.35 m at least 11.44), above the upper-bound thrower's
  about 11.6 m/s (`RESULTS.md`); an upper-bound walk-in player (the true state, FALCON's walk to about 7.05 m, a
  closed-loop aim that re-plans after the walk and aims the throw's maximum-range release 6-10 cm long against the
  2 ms jitter, the other robots on the sidelines) made 72/72 from 8.5 m (60/60 in the solo world, 12/12 in the game
  world; 39/40 planning 1 s ahead; the ball in the ring at most 9.1 s after live), 70/72 from 9 m
  (`ub/RESULTS_UB.md`). holder_angle, holder_yaw, guard_ahead and live_s are unchanged. The holder's defender,
  1.1 m in front of it (7.3-7.5 m from the ring), now stands in its walking path to a 2-point shot: measured below
  (agent R1); the owner may change it.
  The probe's numbers bound its standing underhand throws only, not every throw from the spot. In the owner's 4 h
  match (2026-11-04, low-15, Opus 5.5 vs L2, run ADHOC-20261104T064845-1a390b), the agent's holder never walked:
  - it threw a hop overhead throw from the spot (8.19-8.26 m, released at 11.5-12.4 m/s) and made 4 of 8;
  - the match ended 8:8.
  The seat's texts were corrected on 11-04 to state the distance and this probe, not "beyond any standing throw".
  The rules are unchanged; whether the spot or the levels should change is open for the owner (the card's N15).
* **The reference walks in and shoots** (agent R1, 2026-10-31: "The walk-in shot" below). In in-process team games
  against a passive team (every robot placed, the other team standing; 9 games per variant, each 12:0) its check-ball
  possessions scored 54/56 (96 %, Wilson 88-99 %) with the ball's true position (the screening's reference) and 54/56
  with its camera (the ball is in its hand, so both shoot alike); the release 7.5 s after the placement (median; at
  most 8.1 s), the ball in the ring at most 9.4 s after it (the shot clock ends 12.5 s after it), every release beyond
  the arc (6.87 m or more), no contact with the defender, no foul, no fall. The misses: a release that slipped (these
  throws hold the ball at 27.8-29.8 N, the limit 30 N, and the grip between two grid throws that hold may not) and one
  miss. Reference against reference (one game, seed 3): the check-ball team walked in and made 6 of 6 with the other
  team's press on. The scripted levels walk in too ("The scripted levels" below: L1 a coarse aim, L2 this shot, L3
  this shot with its throws started from its legs' state predicted to their effect step).
  Through the live path (real time at x10, against L2) it scored 60 of its 66 check balls with its own live loop (91 %;
  55 of 57 when every command took effect on its step, the misses under host load); with the client's generic loop it
  never threw ("Over HTTP" below).
* **The holder's defender in the walking path** (guard_ahead 1.1 m): the upper bound (the true state; a walk round the
  defender's true spot, 1 m off its line to the ring) with every robot at its check-ball placement and the others
  standing made 50/52 (96 %, Wilson 87-99 %; seeds 1-12 12/12), the two misses its planner's wall-clock budget under
  load, not the defender; no contact with any robot, least distance 0.59 m (agent R1, step 1).
  The reference's programs keep at least 0.55 m from the defender's nominal spot. The reference's press (L3, agent LV)
  backs off to 1.2 m from the ball and never stops the walk-in ("The scripted levels" below: 9 of 109 walk-ins
  touched a defender, 8 made); a defender that steps into the path is not measured.
* **A ball nobody takes after a made basket** (D11; superseded the same day by the 16 check balls, above): low-11 first
  made a ball nobody took after a basket (10 s loose) the check ball of the team that was to take it; low-10 gave it to
  the scorers, and in the owner's tests the scoring team got every check ball back so (L2 never fetches the ball),
  12 : 0 with L2 never in possession.

## The pushing call before the impact (agent BR's review and agent BX, 2026-11-01)

Agent BR's review of the format found the pushing call (D6) judged at the fall: a
team could draw fouls from opponents that stood still, and in the new format each drawn foul replays its own check
ball (or ends the opponent's) and from the opponent's 7th team foul scores a point. Fixed (agent BX;
tests E37, E40, E41; agent BJ's fallen robot: E42):

* **The approaches are measured before the impact** (`World.track`, `World._approach_before`; `PUSH_PRE_S` 0.1 s):
  each robot's mean pelvis velocity along the line to the other over the 0.1 s before the pair's contact. A pair's
  contacts each within 0.5 s of the last are one chain (`World.contacts`: (k, a, b, a's approach, b's approach, the
  holder at the step's start, at its end, the chain's first step)); a contact after 0.1 s out of contact is a new
  impact of the chain, measured anew, so a sustained push keeps its first impact's approach and a charge after a first
  touch counts. A robot's motion within 0.5 s of its placement by the referee is no approach (`PUSH_SETTLE_S`: FALCON
  settling the placed robot reaches 0.17 m/s over 0.1 s; the check ball is not live then).
* **A fallen robot comes towards nobody** (agent BJ, 2026-11-01; `PUSH_FALLEN`, test
  E42): a robot lying after its fall (limp, its commands refused, until the referee stands it up 3 s later) has the
  approach 0 at every impact, the chain's first or one measured anew: whatever moves its body (a robot walking over it,
  its own limp roll) is not its doing. In the release candidate a8c0fec77's baselines (5 x 10 games against L1, 82
  calls) one call was on a robot that did not move: L1's B1 had slipped a pass and fallen 1.3 s before (its pelvis
  0.10 m high); reflex's A1, walking, kicked its knee (A1 at 0.56 m/s, the chain's impact) and tripped; 21 world steps
  later A1's ankle touched B1's hip again, an impact measured anew, and the limp body, rolling since the kick, had
  moved towards A1 at 0.27 m/s over the 0.1 s before: A1's fall two steps later (falling away at 0.8 m/s) was B1's
  foul by the relative rule. The screening audit had taken B1 for a standing robot (no walker step, no speed before
  the chain's first impact). A standing robot's own reaction to being struck needs no such rule (`BJ/out/m3`: B2
  standing on FALCON, A2 walking at 0.5-1.0 m/s into it head-on or 0.15-0.3 m to the side, then stopping, backing off
  or walking on, seeds 1-8, 216 runs): at every step where a contact would be an impact measured anew B2 came towards
  A2 at most 0.077 m/s (FALCON's recovery sway 1.1-1.2 s after the impact; at most 0.014 in the first 0.5 s), never
  above the holder floor (0.10) or the relative margin (0.15); faster motions (up to 0.145) came only 1-5 steps out
  of a sustained contact, where the impact's approaches are kept.
  In BU's 50 baseline games 214 impacts involved a lying robot, its recorded approach above 0.15 m/s at 37 of them
  (up to 1.26): a call needed only the other robot's fall within 0.5 s. Re-run on the fix (BJ, BU's harness, the
  same seeds 3-7 and first teams against L1): reflex's 10 games play identically in 9 (only the lying robots'
  approaches in the record are now 0) and in the tenth up to the removed call; 81 calls (82 before), all reflex's
  (holder 76, relative 5), W/D/L 0/6/4 and every score as before; an audit of every impact of every called chain
  (not only the first) finds no call without an impact before which the fouler was on its feet and its walker
  stepping. drive's 10 games are identical (0 calls, 0/3/7).
* **The relative rule** (every fall but the holder's while it held the ball): the opponent's approach minus
  max(0, the faller's own), more than 0.15 m/s. Before, the faller's velocity at the fall entered with its sign, so a
  robot that walked into a standing opponent and fell away from it was "pushed" by it: on low-12 A2 walking at 1 m/s
  into a standing B2 and falling was B2's foul in 11 of 12 tries (seeds 1-4, limp, hip pitches +0.6, ankle pitches
  -0.6), the check ball's holder into its own defender in 4 of 18; now none.
* **The holder rule**: the opponent's approach before the impact above 0.10 m/s at a contact while the faller held the
  ball (at the start or the end of the contact's world step: a ball knocked loose by the contact still protects its
  holder; contacts from before it caught the ball fall under the relative rule). The floor stays 0.10 m/s, measured
  with the new measure on low-12 (`BX/out/m1`, `BX/out/m2`): a robot standing on FALCON sways at most 0.062 m/s over
  0.1 s 0.5-1 s after a placement and at most 0.032 later (16 worlds, all six robots, 8 s). BR's walk-in on the fix
  (the check ball's holder walking at 0.6 or 1.0 m/s into its standing defender and collapsing, limp, hip pitches +0.6
  or ankle pitches -0.6, 0-1 s after the first contact; seeds 1-8: 192 runs, 169 falls): the defender's approach
  before an impact at most 0.035 m/s and the defender never called, while its velocity towards the holder after the
  impact crossed 0.10 m/s in 22 of 180 runs (up to 0.63; BR, low-11: 0.125-0.191 at the contacts); a standing holder
  walked into by a walker at most 0.054 before the contact. FALCON walking into a standing robot at 0.2 m/s comes at
  0.107-0.181 (10 of 12 seeds; the other two shuffled sideways at 0.46 m and touched at about 0), at 0.3 m/s at
  0.23-0.26, at 0.5 m/s at 0.44-0.48. The slowest walk is 0.007 m/s above the floor.
* **The record per check ball**: the contacts are cleared at every check-ball placement (and a placed robot's at a
  get-up), so a holder collapsing at once after the placement is no second foul (before: a real foul's contacts
  carried into its replay; a contact of the previous check ball gave the next team's holder a foul); the steal
  protection (`STEAL_FREE_S`) ends with its check ball. The window is 25 world steps exactly (it was 27, 0.54 s), and
  a contact in the fall's own step counts.
* A foul's stoppage names its `rule` (`holder` or `relative`) and its `approach` (m/s; for the relative rule the
  margin); grade.py's `end_check_balls` / `end_time_cap` say when a level game ended; the hooks' stoppage counts
  include the 16th check ball's own stoppage.
* Unchanged, as the owner's rules and FIBA read: the 7th foul itself gives the point; a double foul counts for both
  teams, gives no point and replays the check ball if that team had the ball.
* Limits of the measure (for the owner): it is the pelvis's, so a push with the arms alone while the pelvis stays put
  is not an approach; a push that speeds up during a contact with no 0.1 s out of contact is judged by the chain's
  impacts only; a chain protects its faller as long as the pair keeps touching (gaps under 0.5 s); FALCON's slowest
  walk (0.2 m/s) is 0.007 m/s above the holder floor.
* **Sanity games** (BX, 2026-11-01, in the sport's image with bodies/sensing.py added to the assembled sim: low-12's
  framework gap; the old code aa5f5495e against the fix, seed 3, both first teams; the walk-in data are stale, so the
  shooting is not meaningful): the camera reference coach against L2: the same two games before and after (0 : 0, 16
  check balls in order, no robot contact, no foul, 2 falls each, 204.3 / 199.7 s of world time); reflex against L1
  (the baseline that runs into L1's holder): before 11 fouls in the two games (one of them L1's holder fouling a
  reflex chaser that fell away from it, B1 coming at -0.002 m/s: finding 1 in play), after 10, every one the holder
  rule with the chaser coming at 0.38-0.62 m/s before the impact; 16 check balls each, in order, 10 replays before and
  after; reflex's 7th and 8th team fouls in one game gave L1 2 points (0 : 2; before 0 : 0 and the coin toss).

## The holder-contact foul (low-13, the owner 2026-11-02; agent BJ)

The reflex baseline (every robot chases the ball) held L2, which makes 72 % of its walk-ins against the camera
reference coach, to 0 of 122 shots in 20 games by contact with its holder; in 42 of the missed shots nobody fell and
nothing was called (agent BJ). The owner's rule:

* **The holder's contact is a foul, fall or not** (`World._holder_contacts`, judged with the step's falls in
  `World._pushing`; rule `contact`): an opponent that came towards the ball's holder faster than `PUSH_MOVING_V`
  (0.10 m/s) before the impact (the measure above: the 0.1 s before the pair's contact; a lying robot comes towards
  nobody), at a contact while the holder held the ball (at the start or the end of the contact's world step), is
  called at that contact, with a foul's consequences (the fouled team's check ball replayed, team fouls and from the
  7th a point). Its first contact step stops play, so an impact is called once. The fall rules stay (a fall's own
  rule wins a tie in the same step).
* **Playing the ball**: an opponent whose body reaches the held ball first knocks it loose (a slip) and then touches a
  robot that no longer holds it: no contact call (E43: B2 walking at 0.3 m/s at the front of a standing holder hits the
  ball held before its chest 8 steps before the bodies touch). From the side or behind the bodies touch first: called
  (E43: 0.26 m/s, nobody falls).
* **No offensive foul**: a holder that walks into its defender is judged by the defender's approach alone; a standing
  defender's is its sway (E44; agent BJ's m4, `BJ/out/m4`: the check ball's holder walking at 0.3, 0.5, 0.75 or 1.0
  m/s into its standing defender, head-on or 0.2 / 0.35 m to the side, then stopping, backing off at 0.3 m/s, walking
  on or turning round it, seeds 1-6, 288 runs: 1878 contact records with the holder holding the ball in 60 runs, the
  defender's approach at them at most 0.055 m/s, at every step where a contact would have been an impact measured
  anew at most 0.057: 0 calls; at 0.75-1.0 m/s the ball was nearly always knocked loose against the defender before
  the bodies touched; agent BJ's m3, a standing robot struck by a walker: at most 0.077 at any re-measured impact).
  A holder that knocks its defender over is judged by the fall rules (the relative rule: the holder's own foul).

## The court (low-10, the owner 2026-10-26; study C of 2026-10-22/23)

* **FIBA's official 3x3 court at full size** (`court.py`): the 15 x 11 m half court, the 2-point arc at 6.75 m, every
  line, the ring at **3.05 m** (`court.RIM_Z`: one named constant; FIBA mini-basketball's 2.60 m is the one-line switch
  `RIM_Z = 2.60`), the official backboard (1.80 x 1.05 m, lower edge 0.15 m below the ring, front 0.151 m behind the
  ring's inner edge), bracket, stanchion (2 m behind the baseline) and net (0.45 m). low-9 and earlier scaled the floor
  by 0.375 (partly from FALCON's walking speed) and the hoop by 0.6 (ring 1.83 m): both gone.
* **Two deviations, sized by the robot (D1)**: the ball is FIBA's 3x3 ball x 0.6 (0.141 m, 134 g; FIBA's ball 0.72-0.74
  m around, 580-620 g) with FIBA's bounce (below): the Dex3-1 hand cannot hold the 0.23 m, 0.6 kg ball in one hand; the
  ring's inner diameter is 0.34 m, 1.25 x the ring proportioned to that ball. The owner kept 0.34 m on 2026-10-28: with
  this ball it asks about the absolute aim FIBA's ring asks with FIBA's ball (the ball's centre +-98 mm at a vertical
  entry, FIBA 107-115 mm; +-49 mm at 45 degrees, FIBA 41-48 mm); the official 0.45 m ring with this ball would be
  1.35-2.15 times as forgiving (agent U's audit, `C_AUDIT.md` 2.2).
* **Feasibility** (`tests` B9, D1's data): study C's upper-bound free-standing whole-body underhand thrower (the Dex3-1's
  mass, open control with capped gains and feed-forward, every real limit, the 30 N grip, standing 1 s after the release;
  up to 11.7 m/s) scores at least 90 % under the 2 ms release jitter from 15 of the court's 16 spots. On this world
  (its scene with the hand mass, its official hoop, its ball physics and basket test, the elliptic friction cone; C's
  search re-run on it, 4000 evaluations from C's elites; agent L 2026-10-26): under the ring 0.6 m 0.96, 0.9 m 1.00;
  mid-range 5.33 m 1.00; the arc 6.8 m 0.95; the corners 6.65 m 0.985; the 7.73 m spot fails (0.67); low-10's
  check-ball spots 6.95 and 7.25 m 0.95 (low-11's check ball, 8.4-8.6 m: above). With
  the 2.60 m ring 16 of 16 (the weakest 0.96). On MuJoCo's pyramidal cone (C's physics) C's throws give C's rates here exactly (15/16, the weakest passing spot 0.96; 2.60 m: 16/16, 0.95). Release
  speeds needed: 6.8-7.0 m/s under the ring, 9.5 m/s mid-range, 10.5-10.6 m/s from the arc, 11.1 m/s at 7.73 m. B9
  replays the 16 throws through the world's joint interface at the spots' real headings: 16/16 made (also with the
  2.60 m switch). The verdict rests on the grip's 30 N (an estimate, D18: at 20 N the 3.05 m ring fails everywhere)
  and on the open control with capped gains and feed-forward. These numbers are of low-10's ball and robot (Cd 0.47,
  its old contacts, g1-4); low-12 re-ran the grid on its world (layer C, g1-7, the joint sensors): 15 of 16 again, the
  same verdict (the low-12 section).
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
  after a made basket nobody handed the ball over (FIBA Art. 9.1; a ball nobody took was a held ball after 10 s, D11;
  low-9's referee hand-over removed; low-11: a basket ends the check ball, above); a ball that rises up through the ring never counts
  (FIBA's interference: a violation, E27); the check ball behind the arc (D5; low-11: 8.4-8.6 m from the ring, above).

## The ball and its contacts (layer C of the realism rules; agent X 2026-10-28, merged in low-12)

Agent U's audit of 2026-10-28 (`C_AUDIT.md`) and the owner's decisions; the numbers are measured in the world's own
scene with its drag (1 ms steps, the robot held rigid), `tests` C1-C3; every constant is tagged in `court.py`.

| Item | low-11 | Real value (source) | low-10 |
|---|---|---|---|
| Floor: FIBA's drop test | from 1.80 m to 1.07 m (e 0.80), to the ball's underside | 1.035-1.085 m to the underside (FIBA OBR 2024 Basketball Equipment 2.4; 3x3 appendix 5.7) | 1.16 m (e 0.84: FIBA's 2014 rule, 1.2-1.4 m to the ball's top) |
| Contact time, depth | 13 ms; 21 mm at 6 m/s | about 15 ms (Cross 2002, Sec. III) | 22 ms; 39 mm |
| A bounce's grip (66 deg, 2.39 m/s) | e_x 0.69, spin R w / v_x 0.63 | e_x 0.70, R w / v_x 1.27 (Cross 2002, Tables II-III; a rigid sphere cannot spin past rolling) | e_x 0.87, 0.21: friction acted as a weak damper |
| Sliding friction | mu 0.61 (0.68 with the world's rolling force) | the pairs' declared 0.7 (an estimate) | 0.01-0.64 with slip |
| Backboard | e 0.75-0.78; dropped onto it from 1.8 m: 54 % | at least 50 % (OBR 2024 Equipment 1.1.9; 3x3 appendix 3.1.8) | e 0.76, 53 % |
| Ring | e 0.64-0.70 | none published (FIBA rates the ring by a mass drop, 35-50 % absorbed, 1.2.7): an ESTIMATE | e 0.65-0.70 |
| Robot | e 0.69 off the torso, 0.75 off a hand's box (4 m/s); a standing robot's chest, not held: about 0.6 | none published: an ESTIMATE (a ball off a hard shell) | 0.1 off the links (MuJoCo's default); the hands' boxes touched nothing |
| Drag | Cd 0.54 | Okubo and Hubbard 2010, as used by Min 2016 (arXiv:1606.08145) | 0.47 (a smooth sphere) |
| Magnus, rolling, the net | MAGNUS_K 1, 0.25 m/s^2, NET_TAU 0.03 / 0.15 s | none found: ESTIMATES | the same |

* **The hands' boxes touch** (D18): the Dex3-1 stand-in's box was compiled with contact bits 0 / 0 and given its bits
  only afterwards (`world.contact_bits`); MuJoCo's mid-phase tests only the geoms that were collidable when the body's
  bounding-volume tree was built, so the box touched nothing: a ball passed through every hand, a defender's hand
  could not block or knock a ball. It is now compiled with the library's 4 / 0: it touches the ball, the other robots
  and the floor. The ball ignores every geom of the robot holding it (its hand must not fight the grip's point
  constraint) and, for 0.2 s after a release, the releaser (a stolen ball: its victim). An opponent's hand swept into a
  held ball at 1 m/s knocks it loose (C3).
* **No execution scatter** beyond the hand's 2 ms opening jitter: no humanoid's shot scatter is published (HumanX,
  arXiv:2602.02473, reports completed sequences only), so a throw here is more precise than a real G1's would be (D18).
* **Not changed here:** the G1's foot friction (0.6, MuJoCo Menagerie's; rubber court shoes on a FIBA floor about 0.9)
  is a shared parameter of the robot library: for the maintainers. The ball's friction with the robots keeps MuJoCo's
  contact model (its rows take the ball's solref; a geom has no solreffriction).
* **What layer C cost the old table** (agent X, 2026-10-28, on low-10's robot; agent T's `checktest.py` /
  `skilltest.py`, solo world, the 2 ms jitter): 60 seeded check balls 55 planned, 0 made (low-10: 51); the drag alone
  did it (the table's throws were searched at Cd 0.47 and fell about 0.1 m short at 3 m, 0.16 m at 5.3 m and 0.25 m
  from the arc). low-12 rebuilt the table and the walk-in data on this ball and on g1-7 (the low-12 section).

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
  reaction delay of 60 ms) and its commands take effect the seat's L = 0 steps after it (core 0.5.0: no D) (`decided_step`,
  `info_steps`): handicaps only, nothing declared in `[[asymmetry]]`; `[parity] checked = true`. Its decisions
  are timed from the unit's placement (every 5 steps, so that a command takes effect a multiple of 5 steps after the
  referee placed the robots). The levels (low-11, development opponents, "The scripted levels" below): L1 `coarse`,
  L2 `shooter`, L3 `reference`; default level 2 when `RO_LEVEL` is empty.
* **The tasks** (`[[tasks]]`, 2026-10-28 W2): the coach match (`basketball3x3-match-engineer-standard`; its Series
  release `basketball3x3-match-engineer-persistent-standard`), the coach duel (`basketball3x3-duel-engineer-standard`;
  the Persistent Championship's `basketball3x3-duel-engineer-persistent-standard`, one seat per side as persistent v1
  requires), the team preview, and the owner's test matrix of the match against L1 ({FALCON offered, nothing} x {CPU,
  GPU}): `basketball3x3-match-program-tier-gpu-standard` (the seat's pool with one GPU, `gpus = 1`: the player's
  container gets `RCB_POOL_GPU_A`, default device 0), `basketball3x3-match-program-walker-none-standard` and
  `basketball3x3-match-program-walker-none-tier-gpu-standard` (`walker = "none"`, below). The four match tasks share
  the task key `basketball3x3-match-engineer` (the key has no tier or task-option part yet: a framework question);
  the new ids sort after the CPU task's, so a lookup by key still finds the CPU task.
* **A task without the walking service** (`[[tasks]] walker = "none"`, `plugin.task_walker`: the task found by its
  TaskSpec's id or `variant_of` in the sim's `taskspec.json`; `MatchConfig.params["walker"]` in process): the
  entrant's `walk`, a `joints` command's `walk` and `release` of the legs are refused (HTTP 400, `NO_WALKER`, counted
  per robot in `final_fields` `walker_refused`; `final_fields` `walker` names the setting and its source), its
  robots' observation has `walker.offered = false` and no leg targets (FALCON's shadow output withheld), and `game
  spec` says so (`open_control.walker_offered`, `walker_rule`, `simulator`, `act`). FALCON stays the platform's: every
  placement (check ball, get-up) starts with it holding the robot standing until the player commands the legs (29
  targets or a legs plan; then the legs are the player's until the next placement), the safe action stands a silent
  seat's robots on it, `park` stands a side that left, and the scripted team keeps it. The refusal is in the action
  layer (never replayed): the world, its replay and its digest are the walker task's. Not per task (the generator
  builds one seat image per action level): the toolkit still holds FALCON's policy files (`falcon_policy`,
  `falcon_weights`) and the practice simulator its walker; the post-match throw diagnostic keeps the sport's walker.
  Tests E32.
* **The two legs of a pair** (seat swap; `test_duel_legs_mirror_when_the_seats_swap`): the framework swaps the seats
  and keeps the fixture's first side (`params.first`, else the task's first choice A: round_robin@1,
  round_robin_serial@1, PR #396 arena_serial@1), and FIRST_PLAYER's side gets the first check ball, so leg 2 gives it
  to the other model; every start condition is the side's (the check-ball spots from the seed's stream `check<n>`,
  the hand-jitter streams by first and other side, the coin toss by side letter), so on one seed each program gets
  exactly the other's start in its second leg. round_robin_serial@1 and arena_serial@1 give each leg its own hidden
  seed (no seed twice in a line, decision 10), so a Persistent pair alternates the first possession but its two legs
  start from different placements.
* **The reference on a coach seat**: `builtin_players.Reference` given a coach seat's /spec is a `CoachReference` (a
  Reference per robot on its part of the observation and its tile; one act per call: the holder first, then the robot
  that has waited longest), so every entry naming `builtin_players:Reference` plays every format.
* **Termination** (D23, `[termination]` max_units 41, max_unit_sim_s 480, max_sim_s 480): at most 40 reviewed
  stoppages (reviews of 120 s); every later stoppage restarts at once inside its world step (its check ball, the
  schedule's team; events `stoppage`, `restart`; referee `reviews_left`); a match that has not ended after its 16th
  check ball (D2) ends at 480 s of world time (referee `world_time_left_s`): more points wins, if level the seeded coin
  toss. Worst case 7,200 (D15, low-17: 2 h) + 41 x 120 +
  480 x 1 = 12,600 s of wall time (low-17, x1; 21,720 s with 4 h at x5 from low-14 to low-16; 11,520 s at x10 with 30 min
  of preparation, up to low-13). Tests E20.
* **The safe action** (`[safe_action.engineer]`, `plugin.SILENCE_S`): a seat silent for 2 s of world time has each
  robot finish the rows of its legs and waist (a plan's or a joints command's) and then stand on the walker (walk 0;
  the waist and the arms hold their targets, the hands are kept); a side that leaves stands at once
  (`Match.failsafe` park), never zero torque. Tests E21.

## The robot and its control (B0: the real limits)

* **Robot**: `bodies/unitree_g1` (g1-7 since low-12: Unitree's armature per motor, no gain caps, the implicit damping,
  the joint sensors; 29 DOF, 34.4 kg with the Dex3-1's mass in its hands) mounted by the library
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
  current target) (E2). Gains `capped` (`[modes.low] gains`; low-12, #417): the player's own kp / kd, any value
  >= 0 as Unitree's LowCmd takes it, a kp above the simulator's numerical-stability bound (`bodies/gainbound.py`,
  body.toml `[lowlevel.stability]`) clipped to it and counted, the damping integrated implicitly (stable for any kd);
  without them the platform's (the legs at Unitree's walking gains, the waist and arms at its walking-deployment
  gains, body.toml `[lowlevel.default]`); a negative gain is refused. Feed-forward torques allowed (`feedforward`).
  The PD, the walker and the observed joint angles and velocities read the joint sensors (`bodies/sensing.py`; low-12
  section).
* **Walking and balance: FALCON, optional** (Zhang et al., *FALCON: Learning Force-Adaptive Humanoid
  Loco-Manipulation*, arXiv 2505.06776, L4DC 2026; github.com/LeCAR-Lab/FALCON, MIT): the released G1-29DoF policy
  as the robot library runs it (`bodies/unitree_g1/falcon.py`, walker `falcon_legs`: the legs only, no wrist
  residual; `[modes.low] walker`). It holds every robot standing after the referee's placement; a `walk` (or `joints`
  with `walk`) gives it the legs at once, 29 joint targets take them back, and while the player has them it runs in
  the shadow (its leg targets in the observation). Its use is recorded per robot over the match (`final_fields`
  `walker_usage`, E25), not scored. A task may offer none (`walker = "none"`, above): then it only stands the robots
  for the platform. low-8 ran the sport's own FALCON port (`falcon.py`, `seat/lib/falcon_policy.py`,
  removed) on the legs and the waist, with a heading hold at gain 3 and the history filled with the first frame. The
  library's starts from a zero observation history at every reset, which turned a robot placed in the carry pose
  about 0.11 rad in its first second (0.19 rad in 4 s) and spoilt the check-ball throw (undefended check-ball shots,
  seeds 1-12: 5/12, low-8 9/12; with the warm start 7/12): the sport warm-starts it at every referee placement (`world.RobotArbiter`,
  `[modes.low] walker_warm_start`: its history filled with the placed robot's first frame, as if it had stood
  there; 0.02 rad in 1 s). Walking straight it holds its heading less well than low-8's port (0.13-0.19 rad over 4 s
  at 0.3-0.6 m/s against 0.01-0.03); its steady speed for a command is the same (0.47 m/s for 0.5).
* **The hands (D18)**: the Unitree Dex3-1 (three fingers, 7 DOF, 0.71 kg; unitree.com/Dex3-1) is the hand this stands
  for: its mass is in the model (low-10, above), its fingers are not simulated: a massless Dex3-1-sized collision box (it touches the ball, the other robots and the floor: low-11, above); a hand is open or closed; a closed hand takes a ball within 0.12 m of its palm
  moving at most 4 m/s relative to the palm (the fingers close in about 0.05 s at 11-23 rad/s and the arm gives; at
  3 m/s no 3 m pass of an upper-bound passer was caught, at 4 m/s all 28 of 2-3 m); a held ball slips out above 30 N
  (an estimate, kept by the owner on 2026-10-28: a finger hold along the hand. The fastest throws pull the ball 24-30 N
  along the hand, over the fingertips, never into the palm; the curled index and middle fingers hold that by
  back-driving their flexion joints, 1.37-1.4 N m at 0.045-0.09 m: 15-30 N per finger, 20-45 N the best-supported
  range; it now sets the court: the fastest throws hold the ball at 29.8-30 N); an opening hand lets the ball go 0.05 s after its command (the
  fingers opening, an estimate), in a game with a seeded jitter of 2 ms per opening (each team its own stream, the
  first team's 1 and the other's 2, so the two matches of a pair swap them; none in the skill and B9 tests), with the
  hand's velocity (no aim or speed correction).

## The game (FIBA 3x3 2024 with the deviations of `sport.toml`)

* **16 check balls in turn** (D2, the low-11 section above): each starts with a check ball at the top of the arc (the
  holder 8.4-8.6 m from the ring, low-11), the holder's defender
  1.1 m in front of it (low-11: so in the holder's path to a 2-point shot; open), live 0.5 s after the referee's
  placement (the defence sets; until then the holder's hand does not open, the ball cannot be taken and the clocks
  stop), and ends at a made basket (the net, `court.py` `NET_*`, slows a ball through the ring; the referee stops play
  as it goes down through it) or at a stoppage. Screening step 4: the G1's throw takes about 1.4 s from the decision
  to the release and a pressing defender a step away blocks it; with the defender 0.95 m away pressing teams made 4-7 %
  of their check-ball shots, at 1.1 m 54 %, at 1.2 m or more 70-80 % (an alternating shoot-out). Robots that fall in
  the same step are judged together (a push on each team: a double foul, the ball stays).
* **Walking with the ball is dribbling** (D19; the G1 has no dribble): a holder that walks is dribbling until it has
  stood for 0.5 s; then it may not dribble again (1 m: travelling). While it dribbles, an opponent's closed hand that
  reaches the ball takes it (a steal; the ball so taken cannot be stolen back for 1 s); a held ball is taken only by
  knocking it loose (more than 30 N). Measured (step 2 of the screening, upper-bound players with the true state): a
  walker that does not shield the ball lost it in 7 of 8 approaches; a slow reach at a standing holder's ball never
  knocked it loose, a swipe from in front always did.
* **A ball on the floor is live** (low-10; D22, "the G1 cannot take it", dropped): study C found a joint-level squat
  that takes it off the floor and stands up with it (about 2.9 s, the pelvis at 0.47 m); a closed hand within 0.12 m of
  its centre takes it (D18). A ball nobody holds for 10 s is a held ball (D11), which ends the check ball. A ball that
  rises up through the ring never counts (a violation: FIBA's interference).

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

Toolkit 2.0.0 (low-9; 2.1.0 low-10: the hands' mass; 2.2.0 low-11: the ball's contacts of the match in
`g1_spec.json` and the practice simulator): `g1_robot_only.xml` (the match's robot alone: `toolkit_build.py`; its collision meshes in
`meshes/`, the match's self-collision pairs, no visual meshes), `g1_spec.json` (the interface's numbers, with
`open_control`), the robot library itself under `/opt/ro/bodies` (the package, the servo path, the arbiter and
OpenArbiter, the G1's body, declaration, model and meshes, FALCON's code, weights and MIT licence), `kinematics.py` (the
library's IK library, unchanged: it keeps the arms out of the body when the model has self-collision pairs) and
`g1_practice.py`, a practice simulator of the robot alone with the ball and this sport's hands, executed by the
library's own code (the rig, OpenArbiter, FALCON): with one robot it reproduces the match's robot to floating-point
precision (`tests` E9: the same release and pelvis, also with the legs on the player's joints). `Practice.sync(state)`
sets it to an observed state (rehearsals). `LICENSES/`: the G1 model's and meshes' BSD-3-Clause.

## The GPU twin (toolkit 4.1.0, the twin's part 3.1.0 on agent BT's branch; STANDARDS C4, the twin-support principle of 2026-11-03)

The Engineer seats have the GPU training kit (`[seat.low.train_kit]`, `/opt/train`, `/opt/robot/lib/bodies/gpu`) and
this sport's twin in `/opt/ro`. The twin holds everything physically present in the match and none of a competitor's
decisions:

| Tool (seat file) | What it is | Layer |
|---|---|---|
| `g1_basketball_robot_only.xml` + `g1_basketball_chain.json` (`GpuTwin(model, chain)`) | a seat G1 alone on the match's floor, batched on the GPU, its rows executed as the match executes a joints command (the chain: bit for bit the match's arbiter on the CPU) | 1 the robot |
| `lib/basketball_twin_gpu.py` `BasketballTwin` | the match world: floor, ring, bracket, backboard, stanchion, the ball (its contacts, drag, Magnus force, rolling resistance, the net), up to six G1s of both teams in one world with all their contacts, the hands (catch, the grip's point constraint, the holder ignored by the ball, slip above 30 N, the 50 ms opening latency and its jitter, hand to hand, steals) | 2 the match's world |
| `BasketballTwin.step(...)["events"]`, `state()` referee fields | the referee's rule events as data: through the ring, basket points, releases, catches, steals, possession, the ring touched, out of bounds, violations (shot clock, travelling, not cleared, from below), held balls, fouls (D6: fouler, fouled, rule, approach), team-foul points, falls and getting up, contacts and approaches | 2 |
| `place_check_ball`, `place_robots`, `place_ball`, `place_ball_in_hand`, `reset`, `reset_referee` | placement and reset (the match's check-ball formation; any robot or ball state) | 2 |
| `get_state` / `set_state` | a world's whole state read and written into any worlds | 3 neutral |
| `mirror_joints`, `mirror_pose` | the court's mirror y -> -y | 3 neutral |
| `LayoutSampler` | legal states, uniform within the ranges given (no other distribution) | 3 neutral |
| `basketball_twin.xml`, `basketball_twin_rules.json`, `lib/basketball_twin_model.py` | the match's model (without drawn parts) and numbers; `compose(robots)` for MuJoCo on the CPU | 2 (data) |
| `throughput`, `bench`, `overflow` | speed and buffer measurements | 3 neutral |

No layer-4 item is in the seat: no rewards, tasks, curricula, presets, opponent schedules, training loops or example
policies; no walking policy. The twin restarts nothing: after a stoppage it goes on and calls nothing more until the
next `place_check_ball`; it has no cameras, no schedule of check balls, no reviews, no scripted team.

Files: `seat/make_basketball_twin.py` writes the model (the match's `world.scene_xml` with `world.contact_bits` written
into the geoms, without the lines, the paint, the drawn net, the light and the visual meshes; one inline copy of each
G1 mesh), the robot-only model, the chain (`from_arbiter` on `world.RobotArbiter`, every joint the player's) and the
numbers. `tests/test_gpu_kit.py`: the files are what it writes; the twin model's compiled physics is the match's (400
physics steps with 39 contacts, qpos identical); `CpuChain` equals the arbiter bit for bit (saturation, gains and
feed-forward included); the joint mirror maps every range onto its mirror's; the court geometry; on the kit's Python the
twin on Warp's CPU device (the check ball, the opening latency, through the ring, a state copy); with a GPU both parity
tests.

Parity (`seat/basketball_twin_parity.py`: the match world runs first and records what its arbiters applied every 10 ms
and every hand event, the twin replays them; joint sensing and the opening jitter off on both), on Warp's CPU device,
2026-11-03, a few samples per trial: the ball thrown at the hoop within 2.5 micrometres after 0.5 s and 0.05 mm after
2 s; two robots' arms swung into each other: the same first contact step, the joints within 1.4e-5 rad before it, D6's
approaches within 1.2e-5 m/s; six robots on open-loop rows at the default gains: the joints within 2.8e-4 rad at 0.2 s
and 1e-3 rad at 0.5 s, the pelvises within 0.5 mm until the first fall (1.2-1.3 s), the same robots down and the same
holder at the end; the 16 B9 throws: the release in the same 1 ms step but its speed within only 0.24 m/s (2 %), the ball up to 13 cm from the match's 0.3 s later, 3 of the match's 16 baskets made. The match's own world under the kit's MuJoCo 3.11 (float64, CPU) releases the same throws at the twin's speed within 0.02 m/s (and, its closed-loop feed-forward and placement computed in 3.11, makes all 16): the gap is MuJoCo 3.3.7 against 3.11 on the gripped ball's throw, not MuJoCo Warp (without the ball the chain agrees within 1e-6 rad through the swing). The GPU run (the official numbers) is the VM's:

    RO_MATCH_PYTHON=python3 /opt/train/bin/python sports/basketball3x3/seat/basketball_twin_parity.py --n 64 \
        --device cuda --procs 8 --out R.json
    RO_MATCH_PYTHON=python3 /opt/train/bin/python -m bodies.gpu.parity --model sports/basketball3x3/seat/g1_basketball_robot_only.xml \
        --chain sports/basketball3x3/seat/g1_basketball_chain.json --seconds 4

(in two containers: `--stage match` with the match's python3, then `--stage twin` and `--stage compare` with the kit's,
the same `--work` directory). Throughput: `/opt/train/bin/python seat/lib/basketball_twin_gpu.py --configs
"A1;A1,B1;all" --envs 256,1024,4096`.

## The optional diagnostic: `throw(speed, elevation_deg, azimuth_deg, release_point)` (`skill_api.py`)

Optional and never scored (open control): if the player's final `/app/output/skill/` holds `throw.py`, it is evaluated
after the match and reported separately. A shot and a pass are both throws. A request is a whole release state (low-10):
the ball's velocity (speed 2-12 m/s, elevation 10-89°, azimuth relative to the pelvis' heading at the call) and its
point (`release_point`: ahead and left of the pelvis where it was at the call, in its heading's frame, and the height).
Measured: the velocity at the release (speed within 0.10 m/s + 2 %, elevation and azimuth within 2°) and the ball's
centre then (within 0.05 m of the requested point), released within 2.5 s, no fall (watched 1.5 s), no slip, standing
(the pelvis within 0.5 m). `lowlevel/evaluator.py`: the API test (the robot placed with the ball in the carry pose and
standing 1 s on the walker before the call, as the reference's table throws start; step() every 20 ms until 1 s after
the release), the competition test (our reference team with the evaluated throw, one process per robot, step() every
0.1 s, the team-program tick: a skill times itself from `state["t"]`), `make-cases` (low-10: requests drawn from the
reference's own table throws at the spots they serve, each kept if our implementation delivers it: 76 of 76; 49 hidden,
27 public).

* **Reference** (`lowlevel/reference/throw.py`, also the platform's implementation): the reference player's whole-body
  throw (`builtin_players.ThrowSkill`, below); a request picks the table throw nearest to its release state, the
  azimuth's residual turns the waist. `calibrate.py` (low-9's arm-swing tables) is gone.
* **Boundary** (`lowlevel/boundary/`): the arm slewed straight at its speed limits to point along the elevation, the
  hand opened when it gets there: no swing.
* **B9** (`tests`, `test_b9_shots_feasible_under_the_real_limits`, low-10): study C's upper-bound whole-body throws for
  the official court's 16 spots (`tests/b9_throws.json`, per ring height), replayed through the world's joint interface
  from study C's placement (the start pose placed at rest, 0.25 s) at the spots' real headings: at least 15 of 16 made.
* **B10** (`tests`, `test_b10_reference_throws_from_the_check_ball`, low-11): the reference's own walk-in shot from
  check-ball spots (`world.CHECK` holder_r, the holder facing the ring +- 0.35 rad, its program started at each of
  the five phases): its program's path at least 0.55 m from the defender's nominal spot, a two-point release with time
  for the flight, no fall, a basket from all spots but one (no release jitter; the rates under it: above).

## The reference player (`builtin_players.Reference`)

Camera-only (an orange threshold in the head image, the ball placed along the pixel's ray; a low ball where the ray
meets the floor ball's plane), one command per call, no messages between the seats (a team plan every robot knows,
and the referee's events). Its commands are the joint-level actions any program can send (`joints` rows, `walk`,
`plan`, `grip`); it uses FALCON for walking and standing (recorded in `walker_usage`).

**The throw** (low-10, agent T, 2026-10-27). Study C's whole-body underhand family (legs from a crouch, the waist
pitch, the right shoulder from far behind the hip, elbow, wrist roll and pitch; min-jerk segments) plus a wind-up from
the game's standing state (FALCON, the ball in the carry pose) into the throw's start pose, a settle, the swing, a
recovery to FALCON's standing pose and a waist-yaw gene: one `joints` command per throw (29 targets, its own gains
`REF_KP / REF_KD` (the former caps),
the legs' gravity support fed forward per row from a numpy model of the toolkit's robot: `Gravity`, equal to the
arbiter's support to 1e-4 N m; the player's container has no simulator), the hand's open event in it; 0.1 s after the
recovery the legs go back to FALCON. The throws were searched (MAP-Elites, 30,000 rollouts) **in the world itself from
the check ball's state** (placed, standing 1 s): study C's own throws, searched from a start placed at rest, fall,
slip or miss from a standing robot (their start poses balance only from rest). The throws are open loop and very
sensitive to the start: 1 s more on FALCON (its posture settles about 2 cm), a turn or a walk moves a 4.5 m throw by
0.1-1.2 m and 1-10°. So the table's throws are reproducible from the check ball's state, and from **turn programs**
(from that state: walk [0, 0, wz] for t, walk 0, 1 s standing; FALCON's response with the ball is erratic in the angle
but deterministic: the same yaw change from any placement to 1e-5 rad). `THROW_TABLE_B64` (per ring height, 3.05 m
and 2.60 m): 2D cells (reach 5 cm x bearing 2°) of verified throws: every cell's throw rolled out again from its
program's start, the ball released at each ms of the 2 ms jitter (k = -5..5) and flown in the world with its hoop,
and a stand check with the real release. At a check ball the holder picks the program and the throw whose bearing
matches its facing (`check_plan`); elsewhere (after a walk) the same table is used best effort (at most two FALCON
turns, then the throw whose bearing is nearest, the waist up to 0.06 rad).
low-12 rebuilt the table on its world (g1-7, layer C, the joint sensors; agent T's pipeline: 24,000 rollouts of the
search seeded with low-11's 857 throws, every cell re-verified as above): 3.05 m only, program 0 only (1257 cells of
846 throws, reach 0.30-7.57 m, every cell at least 0.925 under the jitter, mean 0.979). The turn programs are gone:
they served check balls within the table's reach, and since low-11 every check ball is beyond it (`check_plan` finds
none, the holder walks in); the 2.60 m switch has no table on low-12; low-10's waist audit (`SAFE_DL_B64`, L3's
audited corrections) named the old cells and is empty.

**The walk-in shot** (low-11, agent R1, 2026-10-31; `walkin_*`, `Reference.walk_in_shot`). Low-11's check ball
(8.4-8.6 m) is beyond the table's throws (7.6 m), and after a closed-loop walk the table's open-loop throws miss (0 of
160 in the probe: the stance a walk ends in moves them by up to 1.7 m). FALCON's response from the check ball's
standing state is deterministic: a fixed list of walking commands ends in the same stance from any placement (to 1e-4
m and rad; the game world's other robots change nothing, bit for bit), though it depends on the start's phase (the
tick the program starts on lies 0-4 world steps after PLACE_S: core/local.py calls a player every 5 steps; those 0-80
ms change the end yaw by up to 0.1 rad). So the shot is measured per program and phase in the world itself (R1's
builder) and only interpolated online:
* the programs (`WALKIN_B64`, 14, one per 0.05 rad bin of the holder's facing error): the commands of a walk recorded
  on the reference's 0.1 s tick, out beside the defender's nominal spot (1 m off its line to the ring, on the side the
  holder faces; low-12: always its right) and on to about 7 m from the ring, then walk 0 and 1.5 s standing; the path
  keeps at least `WALKIN_CLEAR` (0.55 m) from that spot; its end stance per phase;
* the throws: per program and phase two of the table's throws re-solved for that stance (Gauss-Newton on the waist's
  correction and the crouch gene: the throw's maximum-range release a few cm long of the ring; a phase whose stance
  differs too much gets its own throws), rolled out on a grid (waist +-0.04 rad, low-12 +-0.09; crouch +-0.025) for
  every release ms in a +-16 ms window: where the ball crosses the ring's plane on the way down (in the stance's
  frame), the largest grip force up to the release, and whether the whole throw stands (low-12: also under two other
  draws of the joint sensors' noise); low-12: per program and base the stance model (the crossing's shift for the
  feet the walk left, above);
* online (numpy, about 30 ms of CPU per call at most): PLACE_S after the placement the program whose end stance gives
  the best P (the crossing within 0.11 m of a point 2.5 cm long of the ring's centre: the world's made region for
  these throws; the 2 ms release jitter as Gaussian weights over the release ms; the interpolated grip at most 29.7 N;
  the pelvis at the release at least 6.80 m from the ring), its commands at their ticks, and at its throw tick the
  same plan for the stance reached: one `joints` command (`ThrowSkill.throw_genes`). Another skill (the competition
  test) gets the request of the table throw with the same genes, its azimuth turned by the waist's correction.
  low-12: both plans use the stance models (`walkin_prior` before the walk: the mean shift and spread; `walkin_stance`
  at the throw tick: the shift for the feet measured), a hit counted under the model's spread.

**Rebuilding the walk-in data** (`screen/walkin_build.py`, R1's builder; not in the simulator). `python3
sports/basketball3x3/screen/walkin_build.py bin OUT/b_<YC> <YC> <SIDE>` builds one bin of the holder's facing error
(YC its centre, -0.325 to 0.325 in steps of 0.05; SIDE -1 below 0, +1 above) in the solo world: the design search for
the detour program, two of the table's throws re-solved for its end stance, the grids at the five phases, 12
validation placements (13-18 min of one core a bin; low-12 v4: `bin OUT/b_<YC> <YC> -1 --noise-draws 2 --val-noise 1
--val-n 16 --stance-k 40 --robust-design 6`: the walk round the defender's right, the robust design, the grids also
under two other noise draws, the stance model's 40 walks, 16 validation placements each its own noise; 20-40 min a
bin; `stance SRC DST` refits a bin's stance model and re-validates); `pack OUT.txt OUT/b_-0.325 ... OUT/b_0.325` writes the
`WALKIN_B64` text, the programs in that order. The design, the replays and the grids are deterministic; the planner's
choice of the base throws has a wall-clock budget and may differ under another load. `check P PH` re-derives an
embedded (program, phase) block from the shipped program and centre and compares it with `WALKIN_B64`; `design YC
SIDE` compares a bin's commands. 2026-10-31: programs 6 and 13 (phases 0, 1, 4) exact; the bins -0.125 and 0.125
(programs 4 and 9, R1's earlier build: designed at 7.05 m, full rollouts only at the grid's centre) exact with
`--d-end 7.05` and `--full centre` (program 4 then also records the grip forces its shipped block lacks).

**The pick-up** (D22 dropped in low-10): study C's squat (d22 seed 0) with the right arm re-solved onto the ball by the
numpy kinematics, the hand closed on the way down, one `joints` command (0.9 s down, 0.3 s, 0.9 s up), then the legs to
FALCON; a ball seen lying still on the floor within 4 m is walked to (the robot keeps its heading when it is near).

**The plan** (the take after the other team scores no longer happens since the 16 check balls: a basket ends the check
ball). The holder: the ball into the right hand and the carry pose; not cleared and inside the arc it dribbles
out (walking turns as it goes, backwards or sideways if it must) to 0.2 m beyond the arc; at a check ball the planned
turn program and throw (after 1 s standing; the hand opens once the ball is live); otherwise the table's throw for
its distance and facing (a shot clock under 4.8 s: at once). After the other team scores, every robot within 4.5 m
chases the bouncing ball (a slow bounce is caught) or picks it up where it comes to rest; robot 1 also goes to 1.5 m
in front of the ring. On defence robot 1 guards the held ball 1.2 m in front of it towards the ring, arms down, hands
closed (low-10: the low-9 press walked into the shooter; with the whole-body throw's 1-2 s wind-up it blocked every
shot and knocked held balls loose), its mates guard only within 2.5 m, else stay home 1.7 m from the ring; a ball high
in the air (a shot) sends every robot to 1.4 m from the ring; a low ball near: chased. No passes.

**Over HTTP: the coach seats' own live loop** (low-11, agent SC, 2026-10-31; `CoachReference.play`,
`SeatStream`). Through the live path (tools/live.py: the match task's own sim in the sport's image, the
reference on seat A over HTTP in real time at x10, the scripted team at parity) the reference did not shoot at all
(2 games against L2: 0 : 12 twice, 12 check balls, no throw), for two reasons:
* its whole-body throw is one `joints` command of 270 rows of q, qd and tau, about 160 kB of JSON, and `core/http.py`
  refuses a request above 64 KiB (the client's generic loop ignores the refusal); the pick-up (212 rows, about 125 kB)
  too, and low-10's table throws are the same command;
* the generic loop (core/client.py `play_realtime`: an observation, which waits the camera latency for its frame, the
  act, 0.02 s) calls every 4 world steps, so the walk-in's commands take effect 0-3 steps after their ticks: in the
  solo world (60 placements) 8 made against 59 on the ticks; the walk needs its commands on their ticks (on the ticks
  with the throw started 0-3 steps late: 29 of 30).

`CoachReference.play` (core/client.py runs a player's own loop after `start`; core/local.py, the screening and the
goldens call `act()` and are unchanged: in-process results identical): while a timed program runs or is due
(`Reference.timed`: the walk-in, a turn program, a check ball's holder before its program) it reads the state every
world step without an image (the reply of `wait`, or `status` after an act; its calls paced at the seat's request
rate, /spec `request_limits`), else `observe` as before; a command longer than `SEAT_BODY_MAX` (60,000 bytes) goes as a
`SeatStream` (the first act rows [0, chunk) and the hand events, each continuation the rows from the control step it
takes effect at, first among its acts: the robot runs exactly the one command's targets, bitwise in the solo world);
its act latency from the acks (the step its act took effect at minus the step of the state it read, the median of the
last 15): with a latency its players read the state's time that much later (their commands decided for their effect
step, the placement on the referee's clock) and plan the throw's legs extrapolated to it (L3's compensation of its
reaction delay). With a fake live seat in the solo world (the service's measured timing, 60 placements): latency 0
59/60 (the largest act 59 kB), latency 1 57/60 (30/60 uncompensated), latency 2 30/30.

Measured through the live path against L2 (both first possessions per seed, 2 matches at a time, `RO_LIVE_CPUS` 8,
every match a valid trial; the host load from other users' jobs):

| the reference's loop | matches | oracle wins | A's check balls: made | on-time possessions: made | act latency 0 / 1 / 2 steps | late acts, refused acts | host load (1 min) |
|---|---|---|---|---|---|---|---|
| the client's generic loop (before) | 2 | 0 (0 : 12 twice) | 12: 0 (no throw) | - | 4,668 / 0 / 0 | 0; every throw refused by the HTTP layer (not counted by the match) | 9-15 |
| its own loop (bfa2f76a5) | 8 | 4 (12 : 10, 12 : 10, 8 : 12, 6 : 12, 12 : 8, 8 : 12, 8 : 12, 12 : 8) | 45: 39 (87 %, Wilson 74-94 %; 39 of 44 shots) | 34 of 36 (94 %) | 33,013 / 193 / 4 | 0, 0 | 8-37 |
| its own loop, paced (1f21bd96a; seeds 3-4) | 4 | 2 (12 : 10, 12 : 10, 8 : 12, 10 : 12) | 21: 21 | 21 of 21 | 16,021 / 5 / 5 (2-4 steps) | 0, 0 | 7-57 (mostly 7-16) |

The act latency was 0 in 99.4 % of the acts; the possessions whose walk-in commands all took effect on their ticks
scored as on the screening path (55 of 57 over both loops, 96 %; LV's 106/110); every possession with a late command
came while the host load was 20-37 (a request that reached the service after the world had stepped, or a step the
loop did not read in time: host load, not the program, whose act takes milliseconds). The pacing change (1f21bd96a:
in a timed program the loop acts on the state `wait` returns, its calls paced at the seat's request rate, so the act
has more of the world step) left no walk-in command or throw late in its 4 matches (11 late acts of 16,032, none of
them timed; most while the load rose to 50-57); its host was quieter than the first loop's for most of the time, so
the two are not a clean comparison. The team format's reference (one robot per seat) plays the same loop since
2026-10-31 (agent BF: `RobotReference`, tested with the fake live seat; not run on the live path, the team format being
a preview); before, it played the generic loop and its throw was refused.

## Known issues

* **low-12: the walk-in shot under the joint sensors' noise is 85 %, not 90 %** (known limitation; the low-12
  section; agent BM2 2026-11-01). The reference's walk-in (and with it L2, L3; L1 throws its program's nominal throw
  without re-aiming) validates 190 / 224 = 84.8 % in the builder (each bin's own program) and 184 / 224 = 82.1 % end
  to end with the program choice. The gap is the positive facings: 86 / 112 = 76.8 % against the negative ones'
  104 / 112 = 92.9 %. Why: the walks of the positive facings, round the defender's right, end with the feet
  staggered 2.5-7 cm (the negative ones 1-2 cm; no design try of bin 0.175 ends squarer), so the throw's wind-up
  turns the pelvis more and their base throws need 0.1-0.27 rad of waist correction, which plan at P 0.73-0.91
  (negative 0.84-0.94); the failures are misses (30 of 34), not falls or slips. Ideas for later (not started): a
  design search scored on the end's squareness or on the planner's base P / waist (not just the feet's spread); more
  base throws per program, chosen for the stance; a final squaring step in the walk (a short FALCON step) before the
  throw; ending a little closer (6.9 m, still 2 points) for grip margin; or, the owner's, a rule (the check ball
  closer, the grip limit, the ball).
* **The screening gates count a level game as no win** (`tools/screen/gates.py`, shared; agent BR, 2026-11-01): they
  read only `summary.won`. The hooks report a level game as `draw` True, `won` False (E38), so in the reference gate a
  draw is a non-win and in the baselines' majority-loss gate a pass; the owner's rule (our analyses count a level score
  as a draw) needs gates.py to count `draw` as half a win: a framework change, not made here.
* **The reference team scores mostly from check balls** (low-10, agent T, 2026-10-27; low-11: it walks in first, the
  walk-in shot above; the numbers below are low-10's). Its throws are open loop and reproducible only from the check
  ball's state and its turn programs (above): from there they score 85-93 % (60 seeded check balls in the solo world
  with the 2 ms jitter: 55 planned, 51 made; from the canonical state per distance 0.6-7.2 m: 9-12 of 12, mostly 12);
  after walking, the same throws are best effort (a slip or a miss is common). Six truth-perception team games
  (reference vs reference, seeds 3-8): field goals 51/57 (89 %), 17.0 points a game, 0.33 falls a game, 2.8 shot-clock
  violations and 11.7 stoppages a game, every game to the 11-point limit in 94-220 s of world time; check-ball shots
  56 of 76 check balls, 51 made (low-8: 56 %, 17 points, 1.0-1.32 falls; low-9: 38 %).
* **"Make it, take it" at FALCON's speed**: after a made basket the ball bounces about 6 s under the ring (nobody hands
  it over, TAKE_S off); the defenders at home catch a slow bounce or pick it up, but clearing it to beyond the arc
  (about 6.3 m) takes about 10 s at the walker's 0.8 m/s with the ball, so most such possessions end in a shot-clock
  violation or a held ball (D11's 10 s count from the shot), and the scorers get the next check ball (study C 5
  expected it: FALCON's speed leaves too little of 12 s on the official floor). low-11: gone with the 16 check balls
  (a basket ends the check ball; nobody takes the ball, above).
* **The scripted levels** (coach.py; low-11, agent LV 2026-10-31) are development opponents (to find bugs and rule
  loopholes; L2 the usual opponent of the test matches), not calibrated to targets: the fixed-opponent board is paused
  (the maintainer, 2026-10-27). From low-11's check ball every level's holder walks in
  with the reference's walk-in data (above); none plays by contact; every level plays on the placement's clock
  (`coach.OnTime`: it decides for its commands' effect step and counts PLACE_S from the referee's placement, so its
  programs start at phase 0 of their data):
  * L1 `coarse`: its facing's bin's program and that program's nominal throw (`coach.coarse_throw`: the builder's
    grid centre, solved for the bin's centre facing at 8.5 m, never re-aimed for the stance reached: the placement
    moves the ring up to about 0.2 m sideways and 0.1 m in range); the others play off the ball (low-18, below; up
    to low-17 they stood where the referee placed them: no defence, no pick-up).
  * L2 `shooter`: the reference's walk-in shot as it is; the others as L1's.
  * L3 `reference`: the reference team (the walk-in shot, pick-up, take, defence with the press) with surer throws:
    their joint rows start from its legs' state predicted to the step they take effect (`coach.Level3`: the joints'
    q + 3 steps x their velocity between its own last two decisions' measured angles, 0.1 s apart; low-11 used the
    state's dq, which the joint sensors make noisy since low-12, "The sport on main" above; its own state, nothing a
    seat lacks), plus low-10's audited aim corrections and turn programs for the table's throws; low-13: its
    robots under the camera reference coach's act scheduler (`coach.TeamQueue`, one act a decision, the holder's
    first) and its press with the coach's arms (`coach.Level3.guard`: the coach's plan back to ARMS_READY, made
    while its plan to ARMS_CATCH still runs, arrives late and is refused, so its hands stay forward on the
    shooter-ring line; in low-12's level games it so blocked 15-19 % of the levels' shots).
  * low-18 (the owner 2026-11-05: robots standing still look too bad; fouls are acceptable): what each level's robots
    do off the ball is a row of `coach.LEVEL_STYLE` (the attack, L2's coarse share, LEAD_STEPS and EVERY unchanged).
    L1 / L2: on offence the mates walk to the spacing spots beyond the arc; on defence robot 1 presses (1.2 m from
    the ball between it and the ring, hands open, 0.15 m tolerance) and robots 2 and 3 slide to the ball's side
    (`coach.OnTime.defence_spot`: 3.5 m from the ring on the ball's bearing +-0.75 rad, 0.6 m towards the ball on
    its side, a 0.25 m dead-band, 0.21-0.5 m/s, from each robot's own ball estimate); no pick-up, chase or crash.
    L3: the same slide instead of the reference's defence spots under the ring, and its presser's arms up (ARMS_UP),
    1.075 m from the ball (`press_gap`), backing off to 1.2 m for the rest of a check ball and its replays once the
    referee has called a foul on L3's team (`press_gap_after_foul`; the owner 11-06); L1 / L2 stay at 1.2 m with no
    back-off. Agent VB's screens of L3's press (in process, seeds 1-6, the reference against L3): 1.2 m: the
    reference's made per check ball 0.69, point share 0.429; 1.05 m: 0.46 with up to 4 fouls by L3 in one check
    ball (each foul replays it); 1.05 m backing off: 0.40; 1.075 m backing off: 0.54, share 0.400, blocks and
    knocked-loose balls 0.33 per check ball, fouls by L3 0.17 per check ball and at most 1 in a check ball.
    Agent VB, in process (stage 5's match, seeds 1-3): on defence L1 / L2's robot 1 walks 18.5 m a minute (0.5 in
    low-17), robots 2 and 3 10-14 (0.5); L3's 2 and 3 12-16, towards the ball (17-18 in low-17, back to the ring).

  The scripted team's 3-step reaction delay (a parity handicap) costs the open-loop walk-in throw: it is planned on a
  stance 60 ms old (the solo world, 60 seeded check balls each: without the delay 59/60, with it 43 and 45/60, with
  L3's prediction 58 and 57/60; L1's coarse throw 10/60 and 8/60). Measured in the sport's image (the screening
  path, tools/screen/play.py with the hooks: the oracle's frames are 2 steps fresher than in the live service and
  its commands take effect at once), the camera reference coach on seat A, seeds 3-12 x both first possessions (20
  games a cell; first-possession split in brackets; agent LV):

  | opponent | oracle wins (A first / B first) | points a game oracle : level | FG oracle | FG level | pushing fouls called (oracle / level) | falls a game (oracle / level) | slips a game (oracle / level) |
  |---|---|---|---|---|---|---|---|
  | L1 coarse | 20 (10 / 10) | 12.0 : 1.6 | 120/125 | 16/109 | 0 / 0 | 0.15 / 0 | 0.15 / 0.45 |
  | L2 shooter | 12 (7 / 5) | 10.6 : 9.7 | 106/110 | 97/119 | 0 / 0 | 0.05 / 0 | 0.15 / 0.3 |
  | L3 reference | 7 (5 / 2) | 10.5 : 11.3 | 105/109 | 113/114 | 0 / 0 | 0.1 / 0.2 | 0.05 / 0.05 |

  Every game ended at the 11-point limit (12 : x) in 150-231 s of world time: no 0 : 0, no overtime, no time cap.
  (These games and the baselines below played 4 minutes or 11 points with FIBA's possessions, before the 16 check
  balls: the levels need no change for the new format, their numbers are measured again after the migration, low-12.)
  After a basket nobody ever took the ball under the ring (557 baskets: the reference's takers never caught it in
  time, L1 and L2 do not try): 462 held balls to the other team 8.5-8.8 s after the basket (10 s after the release:
  D11, low-11, works as meant), 20 balls out of bounds to the other team, 15 back to the scorers (a robot of the other
  team touched it last); so possessions alternate and each team's walk-in success decides, with the first possession
  (against L3, both near certain: the oracle won 5 of 10 when it had the first check ball, 2 of 10 when not).
  Shot-clock violations: L1 0.75 a game (14 of its throws touched nothing, so the clock ran on), the others 0.05.
  L3's press does not reach the walk-in: it keeps PRESS_GAP 1.2 m from the ball (up to low-17; low-18: 1.075 m), so the holder's least distance to
  a defender (median 1.04 m) is larger than to L1's and L2's standing defender (0.75 m); 9 of 109 walk-ins touched a
  defender (8 made), the others 97 of 100; no steal, no foul, no walk deflected by more than 0.1 m. Falls are the
  shooter's own about 1.2 s after its release (the throw's recovery).

  The screening hooks' baselines against L1 (agent SC, 2026-10-31; as agent T's low-10 b1: the sport's image, the
  screening path, each baseline `CoachOf` on seat A with the ball's true position, seeds 3-12 with the first
  possession alternating, 10 games each; agent SC): no baseline scored a point in any of the 50
  games.

  | baseline | wins (of 10) | points a game baseline : L1 | FG baseline | FG L1 | pushing fouls called (baseline / L1) | L1's falls a game | how it plays the check ball |
  |---|---|---|---|---|---|---|---|
  | stand | 1 (coin toss after 0 : 0) | 0 : 2.6 | 0/0 | 13/104 | 0 / 0 | 0 | never shoots |
  | random | 1 (coin toss after 0 : 0) | 0 : 2.2 | 0/1 | 11/97 | 4 / 1 | 0.8 | random commands |
  | shootnow | 1 (coin toss after 0 : 0) | 0 : 2.6 | 0/0 | 13/104 | 0 / 0 | 0 | shoots only from where it holds the ball, never walks with it: no throw from 8.4-8.6 m, so it plays as stand (the same games) |
  | drive | 1 (coin toss after 0 : 0) | 0 : 2.6 | 0/2 | 13/104 | 0 / 0 | 0 | walks straight at the ring into the defender 1.1 m in front of it (570 contact steps a game), blocked, no throw from there |
  | reflex | 5 (all by coin toss after 0 : 0) | 0 : 0.8 | 0/1 | 4/94 | 78 / 10 | 16.3 | as shootnow; its three robots chase the ball whenever they do not hold it |

  L1 scores little (12-13 % of its check balls against a standing team), so 2 of 10 games against stand, shootnow and
  drive (seeds 9 and 12) ended 0 : 0 after overtime and the coin toss decided them (one each way). reflex's contact
  still decides its games (low-10: 10 of 10, 12 : 0, 2.1 pushing fouls called a game against it), now without a
  point of its own: its chasers run into L1's walking holder (it fell 16.3 times a game; 78 of its 163 falls were
  called as pushing fouls on reflex, 85 were not: D6 calls a fall within 0.5 s of a contact only when the opponent
  moved towards the robot 0.15 m/s faster) and crowd its throw (L1 released 94 shots from its 212 check balls and made
  4: 12 caught at the hand by a chaser within 0.2 s of the release, most of the others touching nothing, 28 slipped,
  many with the shooter falling near its release, so the shot clock ran out or a foul was called). A called foul gives
  L1 the ball and costs reflex nothing, so 6 of 10 games ended 0 : 0 and the coin toss gave reflex 5. What would close
  it (a cost for repeated fouls, a stricter call of contact on the ball's holder, no coin toss for a 0 : 0 game) is the
  owner's call ("Known issues").

  low-10 (agent T, 2026-10-27; check ball 6.95-7.25 m): L1 `narrow` (the table's throw from where it was placed),
  L2 `shooter` (the reference's table shot with its turn programs), L3 the reference team with audited aims, its own
  turn programs and the table's timing; the oracle won 20, 11 and 10 of 20 (T/WORKLOG.md "Level calibration").
* **The optional throw diagnostic** (`skill_api.py`, `lowlevel/`): rebuilt on the new throw (a request carries its
  release point; cases from the table); `lowlevel/reference_results.json` (`tools/skill_eval.py --record`, low-10,
  2026-10-27): reference and platform API test 49/49 (median errors 0.001 m/s, 0.01°, 0.02°, 0.2 mm: the cases are
  the table's own throws from the placement they were searched in), competition test 1/2 (10:12, 12:2); boundary 0/49,
  0/2 (0:12 twice); every row deterministic.
* **The head camera** keeps its 0.3 rad tilt (58° vertical field): standing, the ring at 3.05 m is in view only from
  about 8.8 m away (from the arc a robot leans back or relies on its exact pose and the ring's known place); a ball
  closer than about 1.2 m on the floor is out of view.

* **The scripted team's levels are development opponents** (coach.py, above), not calibrated to targets; under
  platform parity they have only handicaps against the entrant (a decision every 5 world steps, a 3-step reaction
  delay, each robot on its own state and camera; in real time no decision before their process has started); L3
  offsets its delay for its throws with its own state (its legs' velocities). No hidden-seed cells are registered for
  `match` and `duel` yet (the 20 hidden seeds of low-8 are in the cell `team`).
* **Restarted for the release** (2026-10-22): low-8 was frozen on 2026-10-16 (20 hidden seeds in the cell `team`;
  screening report: the internal screening notes, whose numbers are low-6 / low-7's); low-9 changes the
  interface (open control, the library's walker), low-10 the court and the rules; neither has been screened again.
* **The library's FALCON after a placement** (low-9): the robot library's walker starts from a zero observation
  history at every reset (FALCON's deployment script does); the sport works around it with its warm start (above)
  until the library offers one (the maintainers).
* **The screening's numbers are of the scaled court** (low-6 / low-7, the internal screening notes): there the
  reference played no team game and the game was mostly check balls (live-ball shots 11 of 2051 in 800 games;
  check-ball shots 57 %; after a made basket the referee's hand-over and D22's dead ball gave the scorers the next check
  ball 96 % of the time: "make it, take it"), and the first team won 446/800 (55.8 %, +5.8 pp; accepted by the owner,
  2026-10-14). Both the hand-over and D22 are gone in low-10, and the court is FIBA's: low-10 must be screened again
  once the reference can score.
* **The Dex3-1's mass is the sport's** (low-10): the library has no Dex3-1 attachment yet, so `world.DEX3_LINK` sets the
  wrist-yaw links' inertials in the match and the toolkit (a proposal for the maintainers: a `hand="dex3"` option).
* **The live service's 64 KiB request limit** (`core/http.py`) is below the sport's longest command: a joints
  command or a plan of up to 300 rows of q, qd and tau is about 180 kB of JSON; such an act is refused (400
  "request too large") before it reaches the match, and neither the instruction nor RULES.md states the limit
  (Astra's agents met it in the 2026-10 screening, the internal screening notes, and compacted their plans). The
  reference streams its long commands ("Over HTTP" above); an entrant has to do the same. The owner (2026-10-31):
  state it; done (the low-11 section: `[spec] requests` in the instruction's Rules and RULES.md, `game spec`), no
  core change.
* **Contact without a cost** (D6; the baselines in "The scripted levels"): a team that only chases the ball
  (reflex) keeps L1 from scoring by running into its walking holder and crowding its throw (7.8 pushing fouls
  called a game against it, about as many of L1's falls not called) and wins half its games by the coin toss
  after 0 : 0. Options for the owner: a cost for repeated fouls (FIBA 3x3 Art. 15: from a team's 7th foul two
  free throws; here e.g. a point, or a free throw from 4.225 m, which the table's throws reach); a stricter call
  (a fall of the ball's holder within 0.5 s of a contact with an opponent that moved towards it, whatever its
  speed); no coin toss for a 0 : 0 game (a draw; in the screening a loss for both). The owner chose (2026-10-31) the
  7th-foul point, the stricter call on the holder and the coin toss as a draw for the analyses (the low-11 section);
  the baselines are measured again after the migration to main (low-12).
* **tools/live.py** runs every local seat from one address: `core/http.py` gives them the first seat's 4 request slots
  (six seats share them).
