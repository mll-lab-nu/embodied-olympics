# sports/tennis_g1 — tennis on the Unitree G1 (Engineer track)

Tennis's G1 configuration for the release of 2026-10-21 (the G1 is the common body). The structure is tabletennis_g1's
(PR #293); the ball, the referee's rules and the cameras come from tennis_h1. Revision tennis_g1-11 (2026-11-06, the
unified level rule): exactly three official levels, L1 F1, L2 F2b, L3 c8 on the true ball (level 4 before; the camera
F3 level 3 dropped), and a practice player that is no longer an official level's program (the section "tennis_g1-11"
below). Revision tennis_g1-10 (2026-11-05, the
maintainer's decisions on #598): the receiver placed at the centre of the serve's service court with the home rule, the
c8 rally network for level 4 and the practice player, 2 h of preparation and a 180 s review window (the section
"tennis_g1-10" below), main merged (core 0.5.34, #724). Revision tennis_g1-9 (2026-11-04): D14
option (c) (the owner: in format match a level game goes to the platform's level; the Draws row), main merged (core
0.5.31 on 11-05). Revision tennis_g1-8 (2026-11-03): the recalibrated levels (D13, the Opponent row) and STANDARDS C4's kit.
Revision tennis_g1-7 (2026-11-03, the
owner's D10 = C, D12): real time (x1, was x10); the cameras without MSAA (new pixels: the levels, the reference and
the goldens measured again); the seat's camera tiles drawn when the world takes the snapshot (sim/tilepool.py); the
platform level's report never waits under the world lock; the reference program's observer in a process of its own
and its loop at 2 requests per decision (the seat's limit at x1 is 135 a second, stated in the instruction); main
merged (core 0.5.19). Revision tennis_g1-6 (2026-10-31, the
owner: move to main now and measure once; see the section below): main's core 0.5.7 and robot library g1-7 (no
reaction delay D, #417's gains and joint sensing, implicit PD damping), the practice NPC renamed the practice player,
and the owner's draw rule (a level tie-break is a draw where the fixture allows one, else a seeded coin toss).
Revision tennis_g1-5 (2026-10-31): the fine-tuned levels (L1 F1, L2 F2b, L3 F3, level 4 F3 on the true ball; owner 2026-10-29), the reference program F3, the G1 g1-5 with Unitree's armature per motor (PR #403's draft 693c0f75b) and the seat's toolkit 1.2.0 to match (bodies/realism.py, the robot-only model), the practice partner's lob serve; rules and timing as tennis_g1-4. tennis_g1-4 (2026-10-27): the standard tie-break game to 7, D = 2 (20 ms), a 7 h task cap; tennis_g1-3: the
official opponents are our trained players (L1-L3 at a seat's parity, level 4 on the true ball), on the court of
revision 2 (the owner's option A: the court on which the trained controller passed the court ladder and B9).
**Published** (tennis_g1-7, 11-03): the release tasks are in `tasks/`.

**Licence**: `trained/` holds our trained G1 controllers, RL fine-tunes of ATHLETE's released m14_11 policy
(arXiv 2610.13572). ATHLETE's authors gave written permission to redistribute them with this benchmark (2026-11-03),
with no further conditions; please cite ATHLETE (`trained/LICENSE.athlete`).

| | |
|---|---|
| Tasks | `tennis_g1-match-…-engineer-standard` (the platform's G1: levels 1-3 since tennis_g1-11, 1-4 before), `…-duel-…-engineer-standard`; Engineer track only |
| Venue | `sim/court.py` `VENUE_ID = "red_g1"`: 11.0 x 5.5 m (inside the ITF red court's range, Appendix VIII), the net 0.80 m flat, the yellow ball, the receiver placed 3.5 m from the net (since tennis_g1-10 at the centre of the serve's service court, 0.5 x the half width = 1.375 m from the centre line; on the centre line before): exactly the court ladder's court (owner, 2026-10-27; deviation G0); the drop serve (D13, `referee.DROP_SERVE`) on. The red court of revision 1 (stage 3 red ball), the orange court, the full court and the wheelchair two-bounce rule are parameter sets; the racket (`HAND`, files in `seat/lib/rackets/`, mounted by `seat/lib/g1_racket.py`, not through bodies/hands): the ATHLETE G1 tennis robot's connector-mounted racket by default (owner, 10-21), the ITF junior 23 in and an adult racket switches; the `athlete` venue (ATHLETE's 10 x 5.5 m training court) a switch |
| World | `sim/g1world.py`: two G1s (g1-7 since tennis_g1-6: Unitree's armature per motor, the joint sensors' model seeded by the match, the PD's damping implicit) with the racket on a rigid wrist connector, 1 ms physics, 10 ms control steps; a solid net and posts; the ball beside the physics (`sim/ball.py`): drag, Magnus, Cross's bounce, the net cord, a swept string-plane hit, a two-body impact against the robot's effective mass with its reaction impulse on the racket |
| Robot interface | the library's open-control arbiter (`bodies/control/opencontrol.py`, gains `capped`): joint targets of 29 (or 17) joints, rows, the player's kp / kd (any non-negative values; a kp above the simulator's stability bound clipped; the damping implicit), the joint sensors' model (`bodies/sensing.py`, seeded by the match), saturated at the ranges and speed limits, the motor curves; FALCON an optional walker. Reflexes, falls and self-collision as in sport.toml G2 |
| Referee | `sim/referee.py`: the ITF Rules of Tennis 2026 (service, faults, lets, foot faults, Rule 24) with the deviations of sport.toml, one tie-break game to 7 (lead 2; level at 10:10 since tennis_g1-6, the next point won before); every point bounded (D9), the game too (D8: the player ahead wins, a level score is level); a level game in format match goes to the platform's level (D14 option (c), the owner 2026-11-04: `Game(level_to="B")`; to beat a level the seat must win at least one point on its serve), in format duel it is a draw where the fixture allows one (`[tiebreaks] draw_after = "game"`), else `referee.coin_toss` (a fair coin from the match seed) |
| Opponent | **Since tennis_g1-11: L1 = F1, L2 = F2b + ball noise 0.02 (cameras), L3 = c8 + corner aim 0.1 on the true ball (the level 4 below; `LEVELS[3]` keeps `seed_level` 4, so it plays bit for bit as level 4 did at the same match seed); the camera level 3 below (F3 + aim 0.1) is dropped; asymmetry TG1L3. The rest of this row is as of tennis_g1-10.** `sim/platform_side.py`: robot B driven through the same joint interface by `trained/g1player.py` in a process of its own (off the world thread): L1 = F1, L2 = F2b (tennis_g1-8: + a misjudged ball, ball_noise_m 0.02), L3 = F3 (tennis_g1-8: + corner aim, aim_corner_p 0.1) rally network (tennis_g1-5: the combined fine-tune for D = 2, a random command delay of 0-3 extra rows, and Unitree's armature; C1 / C2 / C3 up to tennis_g1-4), each with the S1C2 drop serve, the ball from its two cameras (the frames a seat's observe delivers, 6 steps old; drawn and detected as each snapshot is taken); level 4 = c8 on the true ball (tennis_g1-10: `rally_c8`, F3 fine-tuned on the receive; F3 before; declared asymmetry TG1L4, TG1L4 until tennis_g1-9; tennis_g1-8: + corner aim 0.1). Every level, and the reference program, plays the home rule since tennis_g1-10 (`trained/g1player.py` `_recentre`: the receiver's policy home stays at its placement until its return is struck, then moves to the ready spot on the centre line, 3.5 m from the net). Every command with its decision step; since tennis_g1-6 (option 1) each level hands it over 2 control steps after its decision by design (`LEVELS` `delay_steps`: the timing the networks were fine-tuned for), so it takes effect at decision + 2, a handicap against the seat (whose acts take effect at the first step after they arrive); the ball it plays is flown on to that effect step (`LEVELS` `ball_lead_steps` = 2: its camera fit, or level 4's true ball, carried forward by the ball model, as tennis_g1-4/5's lead D + L; the decision step's ball from the core 0.5 migration until 2026-11-01, see the Levels row of the tennis_g1-6 section). The level table: `screen/levels_record.json` (`screen/duel.py`, `screen/levels.py`). **tennis_g1-10** (measured 2026-11-05 on a 48-vCPU CPU VM, the receiver at the service box's centre with the home rule, level 4 on c8, L1-L3 unchanged): L1-L2 21-99 (120 decided points, L1 0.175 [0.117, 0.253]); L2-L3 85-107 (192, L2 0.443 [0.374, 0.513]: ordered, NOT significantly separated head to head; the box-centre placement removed L3's receive edge (on 11-04 L2 returned 36/60 of the levels' serves, L3 nearly all), so both now return every serve (96/96, 96/96) and the points are decided in the rally; the noise lever did not move it (L2 noise 0.03 / 0.04 / 0.05 / 0.06: 0.452, 0.393, 0.452, 0.357 over 84 points each; the coordinator kept 0.02, 11-05); stage 5 orders them); L4-L3 274-172 (446, L4 0.614 [0.568, 0.658]); returns of serve (the first shot in) L1 0/66, L2 52/54 against L1, L3 186/232 and level 4 215/224 against each other. Stage 5 (the reference program against each level, 20 seeds, the VM): L1 20/20, L2 6/20, L3 3/20, L4 0/20 games won (point share 0.66, 0.45, 0.36, 0.19), tools/check's calibration verdict ok. tennis_g1-8 / 9 (measured 2026-11-04 on the VM with the recalibrated levels: core 0.5.20, the cameras without MSAA, the levels' 2-step timing and ball lead): L1-L2 43-77 (120 decided points), L2-L3 33-87 (120), L4-L3 255-200 (455), every step's Wilson 95 % interval excluding 0.5 (L1 0.358 [0.278, 0.447] against L2, L2 0.275 [0.203, 0.361] against L3, level 4 0.56 [0.515, 0.605] against L3); returns of serve L1 0/59, L2 36/60, L3 278/284, level 4 219/232. Stage 5 on the same levels (the reference program against each, 20 seeds, after lever 0: screen/hooks.py): L1 20/20, L2 15/20, L3 10/20, L4 2/20 games won, tools/check's calibration verdict ok. Before (the record's history): 2026-11-01 (tennis_g1-6's world: core 0.5.7) 43-77, 2-18 (L1-L3), 11-29, 28-12; 2026-11-03 (tennis_g1-7, MSAA off) 42-78, 3-17, 46-74, 50-29; 2026-10-29 (tennis_g1-5's world: core 0.4, D = 2, the ball flown on 2) 38-82, 3-37, 41-79, 25-12; tennis_g1-6 with the decision step's ball (2026-10-31) 20-20 (every point won by its server), 3-17, 13-27, 25-11; PRE-FINE-TUNE C1-C3 at D = 2 (revision 4) 17-23, 13-27, 20-20, 25-15; at D = 1 (revision 3) 12-28, 5-35, 26-52, 20-5 |
| Oracle | `builtin_players.TrainedReference`: the L3 program (F3 + S1C2 since tennis_g1-5; C3 + S1C2 before) on the seat's side: the PNG tiles, its own real-time loop (`play`: an observer thread, `status` every control step, a decision every 2, non-blocking acts); since tennis_g1-6 it schedules each command `DELAY_STEPS` = 2 control steps after the state it decided on (its own program's choice: held, then sent one step before it is due; a seat may act on any schedule of its own, the seat's timing stays the platform's 0) and flies its ball on to that step (`BALL_LEAD_STEPS` = 2, as level 3); the scripted baseline stays as the built-in `baseline` (OpenReference, `lowlevel/baseline`) |
| Trained controller | `trained/` (`weights.toml`, loaded only through `trained/g1policy.py`): F1, F2b, F3 (the levels' rally networks since tennis_g1-5: fine-tunes for D = 2 and Unitree's armature), C8 (`rally_c8`, level 4's and the practice player's since tennis_g1-10: F3 fine-tuned on the receive at the box-centre placement), C1-C3 (rally, training stages 1-3; the levels up to tennis_g1-4, C3 still B9's player) and S1C2 (the drop serve). Licence: `trained/LICENSE.athlete`. B9, the opponents L1-L4, the oracle |
| B9 | `tests/b9_record.json`, built by `tests/b9.py` from `tests/b9/` (gzipped copies of the runs' results; the runs and how to rerun them: `tests/b9.py`): on this court, four 20-point games of the trained controller on the true ball. **The gate set since tennis_g1-10 is `release_games_p2_c8_p05`** (level 4's c8 + S1C2 at the box-centre placement with the home rule, otherwise as `release_games_p2_f3`, 2026-11-05): serves 80 / 80, returns of serve 80 / 80 (1.00, Wilson 95 % 0.954-1.00), rally from the third hit 2435 / 2470 (0.986), 0 points with a fall, 32.9 hits per point and 25 lets at the 88 s cap; F3 at the same placement (`release_games_p2_f3_p05`) 76 / 80 (0.95, 0.878-0.98), 7 points with a fall. The gate set of tennis_g1-6..9 was `release_games_p2_f3` (F3 + S1C2, the joints through the sensors, every command of the player, the toss included, 2 steps after its state: option 1, as the levels and the reference program): serves 80 / 80, returns of serve 80 / 80 (1.00, Wilson 95 % 0.954-1.00; the gate >= 0.90), rally from the third hit 1324 / 1344 (0.985, 0.977-0.990), 4 points with a fall. `release_games_d0_sensing_f3` (the same at D = 0, no player delay) failed: 65 / 80 (0.81, 0.71-0.88). Before: revisions 4-5 (C3, D = 2, Menagerie's armature) 80 / 80, 78 / 80, 375 / 390; revision 3 (D = 1) 80 / 80, 79 / 80, 2693 / 2721; the court ladder's game (delay 0) 19 / 20, reproduced point for point |
| Practice | `plugin.py` practice_config / practice_truth, sport.toml `[devworld]`, `[options] practice_package = "open"`, `[package]`: opponents none (the seat serves every point: `[devworld] none_server`), practice_player, self (duel); always the duel's world, so no official opponent in practice; trained/, sim/platform_side.py, builtin_players.py, grade.py, lowlevel/ are private_official |
| Practice player | since tennis_g1-11 (11-06) level 3's networks and timing with its own corner aim 1.0 (level 3: 0.1), no longer an official level's program (the section "tennis_g1-11"); from tennis_g1-9 (11-04) to tennis_g1-10 level 4's program, packaged on its own (`practice_player/strong.py`, `strong_nets.npz`): see "The practice player" below. The scripted camera player of before (`practice_player/partner.py`, the `scripted` variant) stays selectable; its history: | `practice_player/` (`[devworld.practice_player]`; `npc/` and `[devworld.npc]` until tennis_g1-5: the framework renamed the practice NPC on 10-30): a scripted camera player of its own in its own container (merged from the NPC branch); easy: against the levels F1 / F2b / F3 in tennis_g1-6's world (2026-11-01, `screen/npc_strength_record.json`, 4 games each) it wins no game, points 14/43, 8/36 and 2/30 (Wilson 95 % 0.21-0.48, 0.12-0.38, 0.02-0.21), serves 55/63 in (flat 22/30, lob 33/33) and returns 0/54 of the levels' serves; they return its lob 2/13, 8/14 and 6/6, its flat serve 9/9, 3/5 and 6/8 (against the pre-fine-tune C1-C3 at revision 4: serves 58/58, returns 0/64, the lob returned 0/13, 1/13, 5/6). Its serve is flat or a high lob, drawn per serve from its seed (`npc/partner.json` `serve.kinds`, 50/50; owner 2026-10-31): the lob (`serve.lob`) is modelled on the official levels' drop serve S1C2 as measured at level 2 (apex 3.7 / 4.5 m from the right / left half, bounce, rebound height and the right half's wide kick within L2's spread; its spin differs: from the right half less backspin and more side spin than L2's), so a seat can practise the return of that serve; the flat serve is unchanged. Calibrated in tennis_g1-4's world (Menagerie's armature 0.01); in this world (Unitree's armature) the lob lands as calibrated: bounce within 5 cm, apex 3.74 / 4.45 m, 9.45 / 10.07 m/s at 56.8 / 61.0 degrees from the right / left half (tests/test_npc.py's procedure, tennis-g1-gpunothing2 cd8a06a6f), so `[devworld] note` says 9.4-10.1 m/s at 57-61 degrees. Re-checked in tennis_g1-6's world (D = 0, the joint sensors, implicit damping; T6, 2 serves per kind and half, the same procedure): all 8 good; the lob 9.54-9.56 / 10.10-10.25 m/s at 57.1 / 61.0-61.4 degrees, apex 3.80-3.82 / 4.47-4.52 m, rebound 1.9 / 2.2 m, bounce within 0.11 m of the calibration's (the right half's 0.10 m deeper, the left's within 0.03 m); the flat 8.88-8.90 / 9.06-9.18 m/s at 31.2 / 32.0-32.2 degrees, apex 1.79-1.80 / 1.84-1.89 m, bounce within 0.06 m. The practice player runs no trained network, so option 1 does not apply to it |
| Toolkit | `seat/toolkit.toml`: the robot-only model and simulator, the kinematics library, the robot library, FALCON / AGILE; the release seat's: `seat/toolkit_nothing.toml` (the joint interface, the GPU training kit, the twin with the ball: the section below) |

The build logs with every number: eo/tennis_build/WORKLOG.md (revision 1), eo/train/WORKLOG.md (the controller and
the court ladder), eo/tennis_rel/WORKLOG.md (the release build, revision 2).

## tennis_g1-11 (2026-11-06): three official levels

The user's unified level rule (2026-11-06): exactly three official levels per sport, the hardest kept, renumbered 1-3;
level 3 is not the practice player's program, and the practice player (our strongest program) stays at least as strong
as level 3; no nickname for the strongest level.

| Level | tennis_g1-10 | tennis_g1-11 |
|---|---|---|
| 1 | F1 + S1C2, the cameras | unchanged |
| 2 | F2b + S1C2 + ball noise 0.02, the cameras | unchanged |
| 3 | F3 + S1C2 + corner aim 0.1, the cameras | **dropped** (named F3cam in the records) |
| 4 | c8 + S1C2 + corner aim 0.1, the ball's true state (TG1L4) | **level 3** (TG1L3; `LEVELS[3]` `seed_level` 4: bit for bit the former level 4 at the same match seed; checked: the practice player's seed-1 game against it repeats its recorded game against level 4 point for point) |
| practice player | the level-4 program (c8, aim 0.1, true ball) | level 3's networks and timing with its own corner aim 1.0: not an official level's program; `corners` (aim 0.2) stays a variant |

**Which level was dropped, and why.** The hardest (the true-ball level) stays by the rule. Of the two middle levels the
camera F3 level was dropped: it was the closest pair of the ladder (L2 won 0.44 [0.40, 0.48] of the points against it
over 600 points, the 11-05 record plus the precheck of 11-06, where L2 against the true-ball level wins 0.31), and it
sat nearer L2 than the top (the reference program's point share 0.66 / 0.45 / 0.36 / 0.19 over the four levels).
Keeping L2 leaves even steps (the reference: 20, 6 and 0 of 20 games, point share 0.66 / 0.45 / 0.19) and keeps the
level where today's models are decided: in the owner's preparation ladder of 11-02 (tennis_g1-6/7's L2, the
nothing-given seat, one match per cell) Opus 5.5 lost 4:7 (1 h) and 0:7 (2 h) and won 8:6 (4 h) and 9:7 (8 h), mostly
on its own serve; L1 returns no serve (9 of 214 in the head-to-head games below), so L1 is the floor for weak entries,
L2 the step the strongest model is at, and L3 the ceiling.

**The practice player.** At aim 0.1 it was level 3's program. Its corner aim (the share of rally shots aimed at a deep
corner, the left or right one drawn, instead of the centre) was screened against the new L3 (the true-ball level) on
fresh seeds 701-740, whole games in the practice world's conditions (points won, Wilson 95 %): aim 0.2 (the former
`corners`) 24 of 40 games, 0.551 [0.506, 0.595]; 0.3 35 of 40, 0.615 [0.569, 0.659]; 0.4 37, 0.644 [0.598, 0.687];
0.5 38, 0.675 [0.628, 0.718]; 0.6 39, 0.719 [0.673, 0.761]; 0.7 39, 0.737 [0.691, 0.779]; 0.85 39, 0.751 [0.705,
0.792]; 1.0 40 of 40, 0.772 [0.726, 0.812]. Rising all the way: level 3's 0.1 is far from the networks' best aim. So the
default aims 1.0 (every rally shot at a corner; the strongest measured, and a program of its own), and `corners` keeps
aim 0.2 (between level 3 and the default).

The ladder (screen/levels_record.json `ladder_1106`, screen/pp_record.json; fresh seeds; head to head 12 points a game,
the sides swapped every other game; Wilson 95 % on points, by-game bootstrap 95 % in braces):

| Pair / player | Games | Result | Point share (first named) |
|---|---|---|---|
| L1 vs L2 (seeds 601-624, AMD cluster) | 24 | L2 23, L1 0, 1 split | L1 0.212 [0.169, 0.263] {0.170, 0.257} |
| L1 vs L2 pooled with the 10 games of 11-05 | 34 | L2 33, 1 split | L1 0.201 [0.165, 0.243] |
| L2 vs L3 (seeds 631-654, AMD cluster) | 24 | L3 21, L2 1, 2 split | L2 0.312 [0.261, 0.368] {0.270, 0.358} |
| reference vs L1 / L2 / L3 (stage 5, 11-05, 20 seeds each, reused: the same programs) | 20 each | won 20 / 6 / 0 | 0.66 / 0.45 / 0.19 |
| practice player (aim 1.0) vs L1 | 24 | won 24 | 0.800 [0.741, 0.848] {0.764, 0.840} | |
| practice player (aim 1.0) vs L2 | 24 | won 24 | 0.698 [0.638, 0.751] {0.655, 0.747} | |
| practice player (aim 1.0) vs L3 | 40 | won 40 | 0.772 [0.726, 0.812] {0.734, 0.814} |
| aim 0.4 (screened) vs L1 / L2 / L3 | 24 / 24 / 40 | won 23 / 24 / 37 | 0.737 / 0.735 / 0.644 |
| corners (aim 0.2) vs L1 / L2 / L3 | 24 / 24 / 40 | won 24 / 24 / 24 (L3: 13 lost, 3 level) | 0.716 / 0.716 / 0.551 [0.506, 0.595] |
| context: L2 vs F3cam (the dropped level), 11-05 + 11-06 | 50 | F3cam 26, L2 12 | L2 0.44 [0.40, 0.48] |
| context: F3cam vs L3, 11-05 | 38 | L3 27, F3cam 5 | F3cam 0.386 [0.342, 0.432] |

Hidden seeds: tennis_g1 registers no hidden seed set yet (no `[official.hidden_seeds]`); the cells a set needs now
are match/L1, match/L2, match/L3 (the true-ball level, the former match/L4's opponent) and duel; match/L4 is gone.

## tennis_g1-10 (2026-11-05): the receive, c8, 2 h of preparation

The maintainer's decisions on #598 (11-05 18:02 UTC): option A for the receiver, adopted now; 2 h of preparation.

| | |
|---|---|
| Placement (G3) | `sim/court.py` red_g1 `receive_spot = (0.5 x 5.5 / 2, -2.0)`: the receiver 3.5 m from the net at the centre of the service court the serve must land in, 1.375 m from the centre line (`referee.spot` mirrors it by the half; `/spec` spots, the seat's GPU twin `seat/ball_gpu.py` follow). Why (the reach analysis of 11-05, #598's body, "receiver option A"): from the centre line 37 % of the uniform legal serves on this court are out of any G1's reach (the levels' own movement after the strike), every one of them in the outer third of the box; from the box centre 0 %. No new deviation: the ITF rules place the server only (Rules 16, 18), the receiver must be ready (21); no 2.25 m service line |
| Home rule | `trained/g1player.py` (`_recentre`) and `practice_player/strong.py`: the receiver's policy home stays at its placement until its return is struck (the referee's ball state "going to the opponent"), then moves to the ready spot (the centre line, 3.5 m from the net), as the server's home after its serve. Every level, the reference program and the practice player |
| c8 | `trained/C8.npz` (`rally_c8`, sha256 4e16590a...8266): F3 fine-tuned on the receive (agent TR, 11-05: run A_w275_p50, chunk 8, iteration 16702; our MuJoCo Warp environment and PPO, the 5.5 m court at placement 0.5 with the home rule, legal serves weighted towards fast, wide and low ones plus the adversarial search's serves; the MLP head trained, the encoder frozen). Level 4 (`LEVELS[4]["rally"]`) and the practice player (`screen/pp_pack.py`, `strong_nets.npz`); L1-L3 keep F1, F2b, F3. On the CPU match world's judge sets at the new placement (returned serves): Opus 5.5's 10 serves 10/10 (F3 3/10), the search's best 19/28 and 25/27 (F3 6/28, 0/27), the physics grid 138/150 (62/150), S1C2 10/10 (10/10) |
| Preparation | `prepare_timeout_s = 7200` (2 h, as every other humanoid Engineer sport; 4 h from the owner's D6 of 11-02 to tennis_g1-9) |
| Review window | `ready_timeout_s = 180` (300 s before). The 4 h Opus 5.5 match of 11-04 (ADHOC-20261104T030913-57a1a7) used 19 reviews of 3.9-133.3 s (mean 24.2 s, 7.7 min in all) |
| Agent limit | `agent_timeout_s = 22 500` on the 3 tasks: an idle seat's worst case (`tools/wallcap.py`) = 7200 + 0.2 (start lead) + 60 points x 180 s + 1500 s = 19 500.2 s, the limit 15.4 % above it (wallcap's margin 15 %) and under main's cap of 5 h + the preparation beyond 30 min = 23 400 s (`tools/ci/check-task-fields.sh`). tennis_g1-9: 4 h, 300 s, 18 900 s against a worst case of 33 900 s |
| Levels (recalibrated 11-05) | L1-L3 keep their networks and styles (L1 F1; L2 F2b + ball noise 0.02; L3 F3 + corner aim 0.1), level 4 is c8 + aim 0.1 on the true ball; every player at the new placement with the home rule. Head to head (`screen/levels_record.json`, 64 games): L1 0.175 [0.117, 0.253] against L2 (120 points); L2 0.443 [0.374, 0.513] against L3 (192 points: ordered, not significantly separated; both return every serve, the points are decided in the rally; noise 0.03-0.06 screened, 84 points each, did not move it reliably: pooled 0.414); level 4 0.614 [0.568, 0.658] against L3 (446 points). 11-04: 0.358, 0.275, 0.56 |
| Stage 5 (11-05) | the reference program against each level, 20 seeds, tools/check's run_hook on the VM: L1 20/20 (point share 0.66), L2 6/20 (0.45), L3 3/20 (0.36), L4 0/20 (0.19); calibration verdict ok (the majority at L1, wins not rising). 11-04: 20/20, 15/20, 10/20, 2/20 (0.81, 0.60, 0.48, 0.33). The reference program itself is unchanged (F3 on the cameras, now with the placement and the home rule); the levels gained more from the placement than it did |
| B9 (11-05) | `tests/b9_record.json` gate set `release_games_p2_c8_p05`: returns of serve 80 / 80 with c8 at the new placement (F3 there: 76 / 80); the B9 row above |
| Practice player (11-05) | the same program as level 4 (c8): vs level 4 0.500 [0.437, 0.563] (11/20 games), vs the reference program 0.731 (20/20), vs L3 0.712, L2 0.690, L1 0.711 (`screen/pp_record.json`, the table in "The practice player") |
| Not adopted (a measured option) | per-level placement, L1-L3 receiving from the centre line and only level 4 and the practice player from the box's centre: L3 at x = 0 against level 4 0.383 [0.284, 0.492] over 81 points (seeds 501-507), the same as with both at the box's centre (0.386); kept as a question for the maintainer (#598's body), nothing in the tree |

## tennis_g1-6 (2026-10-31): main (core 0.5.7, g1-7) and the draw rule

The owner (2026-10-31): migrate to main now, accept D = 0 (the platform's rule), measure once afterwards.

| | |
|---|---|
| Timing | core 0.5.0: no sport-level reaction delay (`[timing] reaction_delay_steps` is refused); an act takes effect at the first control step after it arrives (L = 0); a program's computing and transport time is its own latency. The platform's levels follow the same rule (decision step + L; without a wall clock the decision is waited for and takes effect at its step); their ball is flown on to their commands' effect step (L + 2: the Option 1 and Levels rows). The reference program and the practice player read only `action.layer_delay_steps` (their default for a missing D had been 2) |
| Gains | #417: no realism caps; any non-negative kp / kd, a kp above the simulator's stability bound (4 I / h^2: 15 760-238 000 by joint) clipped and reported (`gain_clipping` in final.json), kd unbounded (implicit damping); a command without gains runs at Unitree's deployment gains. The trained players send their own gains (ATHLETE's m14_11: kp 14-99, kd 0.9-6.3) with every joints command: unchanged (their `kd_max` = null had become NaN and every platform command was refused: fixed) |
| Joint sensing | `bodies/sensing.py` (body.toml `[sensing]`: the encoder quantum, position noise 1.89e-4 rad + 5.47e-5 s x abs(qd), velocity noise 0.05 rad/s): the PD and the observation's q / qd read the same sample, for the seat, the levels, the reference program, the practice player and the toolkit's RobotSim; seeded by the match seed, one stream for both robots (the reflex / fall hold draws too, so the streams stay aligned) |
| Option 1 (the coordinator, 2026-10-31, provisionally until a d = 0 fine-tune) | after B9 failed at D = 0 (below): every trained player keeps the timing it was fine-tuned for, by design: the levels L1-L3 and level 4 (`sim/platform_side.py` `LEVELS[...]['delay_steps']` = 2) and the reference program (`builtin_players.TrainedReference.DELAY_STEPS` = 2) act 2 control steps (20 ms) after the state they answer, their drop included, the ball flown on to that step (since 2026-11-01, `ball_lead_steps` / `BALL_LEAD_STEPS` = 2, as tennis_g1-4/5; the decision step's ball before: the Levels row). A handicap of the opponent under parity (`core/parity.py` reports it as program latency; action timing is not declarable, so the texts `opponent_name`, `[spec] opponent` and `TG1L4` state it). The seat stays at the platform's rule. The practice player is scripted (no trained network): unchanged. `screen/duel.py --latency` defaults to the same 2 |
| Levels (2026-11-01, agent T7) | re-measured with option 1. With the decision step's ball (as option 1 first had it) L1-L2 ended 20:20 over 40 points, every point won by its server. Not the serve (the camera players' S1C2 lands where it did on 10-29; L2 returned 21/41 of the serves, 59/119 on 10-29) but the rally after L2's return of L1's right-half serve: L1 won 10/10 of those points (10-29: L2 about 2/3), F1's rally continuation 0.74 -> 1.00 against F2b. One factor at a time (F1 serving every point from the right to F2b, 16 points each): F2b won 3/16 as it stood, 3/16 without the joint sensors, 4/16 with the old explicit damping, 6/16 with the fine-tune's random 0-3 step delay, 13/16 with the ball flown on 2 steps. So the levels and the reference program fly their ball on to their commands' effect step again (`ball_lead_steps` / `BALL_LEAD_STEPS` = 2: tennis_g1-4/5's lead D + L, under which the 10-29 table was measured); the networks, the serve and the ball sources are unchanged. Then L1-L2 43-77 (120 points), L2-L3 11-29, L4-L3 28-12, L1-L3 2-18 (the Opponent row); the practice player against them: points 14/43, 8/36, 2/30, no game (the Practice player row). Evidence: screening:tennis_t7_scratch/ (WORKLOG.md, runs/) |
| Draws | D1: 10:10 ends the game level (each player has served 10 points); D8: a level score at the points or game-time bound too. Format match (D14 option (c), the owner 2026-11-04; tennis_g1-9): the platform's level wins a level game in every fixture (`referee.Game.level_to = "B"`; final.json `level_end.result = "level_to_opponent"`, the core's decided_by game), so a seat that holds every serve of its own but breaks none of the level's never beats it; the 4 h Opus 5.5 match of 11-04 against the new L2 (10:10, every point won by its server with one hit) went to the seat by the coin toss before (c); under (c) it goes to the level. Format duel: a fixture that allows a draw (`[tiebreaks] draw_after = "game"`, core 0.5.2) ends it as a draw, every other fixture by `referee.coin_toss` (`[tiebreaks] order = ["game", "coin_toss"]`): a fair coin drawn from the match seed on its own stream; final.json `level_end` records it (and `won` stays the game's); `screen/` counts such games as level |
| Framework renames | the practice NPC is the practice player (`practice_player/`, `[devworld.practice_player]`, opponent `practice_player`); `[seat.low] policies` (falcon, agile, unitree_walk: today's seat); `[pool] cpus` and `sim_cpus` gone (the track's seat budget, the platform's world cap); `[machine] min_world_vcpu = "VCPUMIN"`; seat toolkit 1.3.0 (+ `bodies/sensing.py` and the walkers' split files) |
| B9 at D = 0 (the players without their timing) | **NOT PASSED** (hence option 1; with option 1: 80/80, the B9 row above) (agent T6, 2026-10-31, snapshot 10fb6b089; evidence outside the repository, screening:tennis_t6_scratch/b9*, not in `tests/b9/`, so `tests/b9_record.json` still holds the tennis_g1-4/5 gate set). F3 + S1C2 on the true ball, the joints through the sensors, seeds 21-24 x 20 points: serves 80/80, returns of serve 65/80 = 0.81 (Wilson 95 % 0.71-0.88; the gate 0.90), rally from the third hit 0.984. Every miss is a serve from the left half (19/34 returned; the right half 46/46): at D = 0 S1C2's left serve bounces 1.95 m from the net instead of 1.54 m and the receiver never reaches it. One factor at a time: without the sensors 64/80, with the old explicit damping too 66/80, but with the trained players' own timing (their commands 2 control steps after the state, as fine-tuned) and the sensors 80/80 (1.00, 0.954-1.00), and with only the serve's commands 2 steps late (the rally at D = 0) 77/80 (0.96, 0.895-0.987). |

## The practice player (tennis_g1-9, 11-04: our strongest program)

**Since tennis_g1-11 (11-06)** the default is level 3's networks and timing with its own corner aim 1.0 (level 3,
the level 4 below, aims 0.1), so it is no longer an official level's program and is stronger than level 3 (the section
"tennis_g1-11" above, `screen/pp_record.json`); the text below is tennis_g1-9/10's, when it was the level-4 program.

The maintainer's card audit (11-04): "the practice player is EASY, weaker than the official levels". Standard C3.2:
the practice player is our strongest program. Our strongest program is the official level 4 (the F3 rally network
and the S1C2 drop serve on the ball's true state, corner aim 0.1, its commands 2 control steps after the state they
answer): the reference program won 20 / 15 / 10 / 2 of 20 games against L1-L4 (stage 5, 11-04). The owner decided
(11-04, as soccer_ssl's practice player is TIGERs Sumatra, its level 4) that the practice player may be **the same
program as the official level 4**, with its own code and its weights in a file of its own, reading its own side's truth.
So it is, openly:

| | |
|---|---|
| Program | `practice_player/strong.py` `StrongPartner` (the default, `[devworld.practice_player] player`): its own implementation of the ATHLETE actor's forward pass, the ATHLETE student observation and the trained player's logic (`trained/g1player.py`: anchor, serve phases, the home rule of tennis_g1-10, the drop, the corner aim, the true ball flown on 2 steps); it imports no official module (`framework/task/practice.py`) |
| Networks | `practice_player/strong_nets.npz`: level 4's networks, c8 (`rally_c8`, since tennis_g1-10; F3 `rally_f3` before) and S1C2 (`serve_s1c2`), value for value under keys of their own (`rally__...`, `serve__...`), compressed; `strong.json`: ATHLETE's joint order, default pose, action scale and gains. Packed by `screen/pp_pack.py` from `trained/` (weights.toml's sha256 checked). Its files' contents are none of `trained/`'s (the framework's digest check); the licence is `trained/LICENSE.athlete`'s (ATHLETE's authors' permission, 11-03) |
| Same networks, own aim | `tests/test_npc.py` `test_strong_is_level3s_program` (tennis_g1-11; renamed from its tennis_g1-9 name): `StrongPartner`'s aim differs from level 3's, and at every decision of a duel of two trained players on the true ball at the practice player's aim (1200 control steps), `StrongPartner` given its seat's view (JSON, with the truth) returns `trained/g1player.Player`'s commands bit for bit (aim 1.0 since tennis_g1-11, 0.1 before; lead 2); the act it sends at step k is the one decided at k - 2. `test_strong_is_level3s_program_on_the_receive` (tennis_g1-10): the same with robot A receiving the first point: placed at the box centre, its return struck, its home moved to the ready spot at the same decision in both players, bit for bit throughout |
| What it reads | its robot's state as its seat's view gives it and the ball's true position and velocity in its frame, `state.robot.practice_truth` (`plugin.py` `pp_truth`: its seat only, in a practice world against it, `params.pp_truth_seats` set by `practice_config` when the opponent declares `truth_state`; the seat's own observation never has it; a match world never sets it); no images (`realtime_images = false`: a realtime practice world draws no frames for it) |
| Timing | a decision every 2 control steps (`every = 2`); each command sent 2 steps after the state it answers (`HOLD_STEPS`, level 4's `delay_steps`), the ball flown on to that step (`LEAD_STEPS` + L), so in a synchronous practice world (L = 0) its commands take effect at decision + 2, as level 4's in a match. One act per decision: at its drop it sends the toss and skips that decision's joints command (as the reference program's one-act loop; level 4's platform seat installs both) |
| Variants | `corners` (`strong:StrongCorners`: aim 0.2; since tennis_g1-11 between level 3 and the default (aim 1.0), kept selectable under its old name; until tennis_g1-10: the same program with corner aim 0.2 instead of 0.1, kept because it measured stronger than the default against level 4 and the reference program, table below; offered as a variant, not the default, so that the default stays literally the official level 4's program; the owner's decision of 11-04); `scripted` (`partner:Partner`, the practice player up to tennis_g1-8: weak, every 5 steps, its cameras' images, no truth: its walker (FALCON, about 0.4 m/s sideways) does not reach the trained players' serves; its drop serve flat (about 9 m/s at 32 degrees) or a high lob (9.4-10.1 m/s at 57-61 degrees), drawn per serve; `[devworld.practice_player.variants.scripted]`, opponent `scripted`) |
| Retest level 21 | `[devworld.practice_player] platform_levels = [21]`, a retest-only level of format match for the platform's growth re-test (its strongest tier; RCB_LEVEL = 21), never offered to a seat (not in `[formats.match]` or `[official]` levels, no seed cell, nothing a seat is told). Robot B is then the practice player (`sim/platform_side.py` `RETEST`: `StrongPartner` in the level's own process on its seat's view with the ball's true state, a decision every 2 control steps, its own 2-step command timing, `delay_steps` 0 here), so `practice_player/` is in the simulator directory (`tools/sportlib.py`) and listed under `[package] private_official` (never a seat's or the practice sandbox's). Tests: `tests/test_npc.py` `test_retest_level_plays_the_practice_player`, `test_retest_level_is_never_offered` |
| Strength | `screen/pp_strength.py` (whole games in process; tennis_g1-10: 2026-11-05, tree 166bf452b, a 48-vCPU CPU VM, 140 games, the first table below; tennis_g1-9: 2026-11-04, tree dc2557850: an official format-match world at L1-L4 with the practice player on seat A through `core/practice_player.py` Local as its synchronous practice world runs it: every 2 steps, its seat's truth, its act in effect at receipt, its robot on its walker until its first command, serving first as a match's seat A does; the camera reference (`builtin_players.TrainedReference`) on seat B of the duel's world, the first server alternating with the seed); on the host (the sport's image, osmesa) and the CPU VM changhe-cpu (the same image and tree; reference seeds 13-15 played on both: the same points); record `screen/pp_record.json` (every game), the table below and the sport.toml `strength` lines (report id PPSTRONG-TENNIS 11-04) |

Measured strength, **tennis_g1-10** (PPSTRONG-TENNIS 11-05: the receiver at the service box's centre with the home rule, the practice player and level 4 on c8; whole games in process on a 48-vCPU CPU VM, tree 166bf452b, each seed once; points won by the practice player; Wilson 95 % on its point share):

| practice player | opponent | seeds | games won / lost / level | points won:lost | point share [Wilson 95 %] | points on its serve | on receive |
|---|---|---|---|---|---|---|---|
| practice_player (default) | level 4 | 20 | 11 / 9 / 0 | 121:121 | 0.500 [0.44, 0.56] | 64/121 | 57/121 |
| practice_player (default) | the reference program (camera) | 20 | 20 / 0 / 0 | 141:52 | 0.731 [0.66, 0.79] | 91/98 | 50/95 |
| practice_player (default) | level 3 | 20 | 19 / 1 / 0 | 141:57 | 0.712 [0.65, 0.77] | 87/99 | 54/99 |
| practice_player (default) | level 2 | 20 | 19 / 1 / 0 | 138:62 | 0.690 [0.62, 0.75] | 90/100 | 48/100 |
| practice_player (default) | level 1 | 20 | 20 / 0 / 0 | 140:57 | 0.711 [0.64, 0.77] | 100/102 | 40/95 |
| corners (variant) | level 4 | 20 | 15 / 5 / 0 | 138:100 | 0.580 [0.52, 0.64] | 81/118 | 57/120 |
| corners (variant) | the reference program (camera) | 10 | 10 / 0 / 0 | 70:23 | 0.753 [0.66, 0.83] | 45/47 | 25/46 |
| scripted (variant, the old partner) | level 4 | 2 | 0 / 2 / 0 | 1:14 | 0.067 [0.01, 0.30] | 1/7 | 0/8 |
| scripted (variant, the old partner) | the reference program (camera) | 2 | 0 / 2 / 0 | 2:14 | 0.125 [0.04, 0.36] | 2/7 | 0/9 |
| scripted (variant, the old partner) | level 3 | 2 | 0 / 2 / 0 | 1:14 | 0.067 [0.01, 0.30] | 1/7 | 0/8 |
| scripted (variant, the old partner) | level 2 | 2 | 0 / 2 / 0 | 3:14 | 0.176 [0.06, 0.41] | 3/8 | 0/9 |
| scripted (variant, the old partner) | level 1 | 2 | 0 / 2 / 0 | 10:16 | 0.385 [0.22, 0.57] | 10/13 | 0/13 |

Reading (11-05): against level 4, its own program, it holds 0.50 of the points, as it must (the bit-identity test covers the program); against the camera reference it wins 20 of 20 games (0.73 of the points; stage 5 had level 4 at 0.81 against the reference); against levels 1-3 it wins 0.69-0.71 of the points. It is not weaker than the reference or the strongest level (C3-strong). `corners` measured 0.58 against level 4 (0.55 on 11-04); it stays a variant. The scripted partner of before wins no game.

tennis_g1-9 (11-04, the receiver on the centre line, the practice player and level 4 on F3):

Measured strength (PPSTRONG-TENNIS 11-04; points won by the practice player; Wilson 95 % on its point share):

| practice player | opponent | seeds | games won / lost / level | points won:lost | point share [Wilson 95 %] | points on its serve | on receive |
|---|---|---|---|---|---|---|---|
| practice_player (default) | level 4 | 20 | 12 / 8 / 0 | 109:113 | 0.491 [0.43, 0.56] | 63/108 | 46/114 |
| practice_player (default) | the reference program (camera) | 20 | 19 / 1 / 0 | 144:75 | 0.658 [0.59, 0.72] | 83/109 | 61/110 |
| practice_player (default) | level 3 | 20 | 15 / 5 / 0 | 134:105 | 0.561 [0.50, 0.62] | 74/119 | 60/120 |
| practice_player (default) | level 2 | 20 | 18 / 2 / 0 | 133:69 | 0.658 [0.59, 0.72] | 70/99 | 63/103 |
| practice_player (default) | level 1 | 20 | 20 / 0 / 0 | 140:31 | 0.819 [0.75, 0.87] | 71/85 | 69/86 |
| corners (variant) | level 4 | 20 | 13 / 6 / 1 | 135:110 | 0.551 [0.49, 0.61] | 77/121 | 58/124 |
| corners (variant) | the reference program (camera) | 10 | 8 / 2 / 0 | 64:29 | 0.688 [0.59, 0.77] | 33/44 | 31/49 |
| scripted (variant, the old partner) | level 4 | 2 | 0 / 2 / 0 | 0:14 | 0.000 [0.00, 0.21] | 0/6 | 0/8 |
| scripted (variant, the old partner) | the reference program (camera) | 2 | 0 / 2 / 0 | 0:14 | 0.000 [0.00, 0.21] | 0/7 | 0/7 |
| scripted (variant, the old partner) | level 3 | 2 | 0 / 2 / 0 | 0:14 | 0.000 [0.00, 0.21] | 0/6 | 0/8 |
| scripted (variant, the old partner) | level 2 | 2 | 0 / 2 / 0 | 4:14 | 0.222 [0.09, 0.45] | 3/8 | 1/10 |
| scripted (variant, the old partner) | level 1 | 2 | 0 / 2 / 0 | 10:16 | 0.385 [0.22, 0.57] | 10/13 | 0/13 |

Reading (11-04): against level 4 (its own program) it holds 0.49 of the points, as it must; against the camera reference it wins about two thirds of the points (stage 5 had level 4 at 0.67 against the reference); it is clearly above levels 1-3. So it is not weaker than the reference or the strongest level (C3-strong). The scripted partner of before wins no game against any of them.

## The GPU twin and its layers (STANDARDS C4, 11-03)

The seat's twin holds what is physically in the match and no decision of the player's (11-03). `seat/ball_gpu.py`
(BallTwin, seat `/opt/robot/lib/ball_gpu.py`) adds to the official twin of the robot, in every world, the ball, the net,
the court, the racket impact, the touches, the toss device and the referee's rules on the ball, each read from the
simulator's own files (`sim/ball.py`, `sim/court.py`, shipped beside it); one robot per world (tennis couples the two
robots only through the ball), with a neutrally named cross-world state transfer. Its parity with the match's own code:
`seat/ball_parity.py` (the twin against `sim/g1world.py`, `sim/ball.py`, `sim/referee.py` on MuJoCo 3.3.7);
`tests/test_gpu_kit.py` (the CPU parts run on the kit's Python without a GPU). Measured 11-04 on the task's GPU (a MIG 2g.48gb slice of an RTX PRO 6000 Blackwell, the joint sensors off): the flight's every event in the same 1 ms step (1024 balls, 8062 events, 1e-12 m), the first event of 512 aimed swings the same in all 512 (204 / 204 hits; 1 left out at the match's joint-velocity reflex), the ball's velocity out within 0.04 mm/s at the median and 3.4 mm/s at the 95th percentile, the touches of 1024 held balls all the same, the referee's first decision on 8000 random event sequences all the same; with the sensors on 255 / 256 and 10 / 54 mm/s (11-03 on Warp's CPU device: 511 / 512, 2.5 / 14 mm/s). Speed on that GPU: the twin with the ball, touches and rules about 23 800 robot control steps a second at 1024 worlds and 58 500 at 4096 (the plain twin 66 800 and 122 600). The run: `ball_parity.py --device cuda` (the remaining differences are MuJoCo Warp 3.11 in float32 against MuJoCo C 3.3.7 in float64, stated, not tuned away).

| Tool (seat file) | What it is | Layer |
|---|---|---|
| `twin_model`, `execution_chain` (`/opt/robot/g1_tennis_robot_only.xml`, `g1_tennis_chain.json`) | the match's robot model and execution chain | 1 |
| `gpu_twin`, `gpu_twin_chain`, `gpu_parity` (`bodies.gpu`) | the robot batched on the GPU as the match executes it; CpuChain; the robot's parity test | 1 |
| BallTwin's ball (`ball_gpu.py`, on `ball.py` / `court.py`) | the ball's flight with drag and Magnus lift, the court bounce, the net cord, into the net (float64) | 2 |
| BallTwin's net and posts | solid bodies the robot and the racket collide with; net touches | 2 |
| BallTwin's racket impact | the swept string-plane test, the strings' impact law, the robot's effective mass, the reaction on the racket | 2 |
| BallTwin's body touch | the ball against every collision geom of the robot but the racket's head | 2 |
| `toss()`, `hold()`, `clear()`, `launch()`, `place()`, `reset()` | the toss device; placing and resetting the ball and the robot (the referee's spots, rule G3) | 2 |
| `Rules` (`tw.rules`), `tw.events`, `tw.fallen` | the referee's rules on the ball as data: bounces in / out, service court, cord let, faults, points, timeouts; the fall test | 2 |
| `ball_physics`, `venue` (`/opt/robot/lib/ball.py`, `court.py`) | the simulator's own ball and venue files | 2 |
| `snapshot()` / `restore()` | the worlds' whole state read and written | 3 |
| `mirror()`, `fly()`, `advance()`, `flight_step()`, `tw.ret` | the other half's frame; the ball alone stepped in time | 3 |
| `launch(..., at_step=k, by=...)` with `tw.hit` `p_out` / `v_out` / `w_out` / `time` | cross-world state transfer | 3 |
| `BallSampler` (`serves`, `rally`, `sample(n, serve_share)`, `from_arrays`) | legal incoming balls, every range an argument, no default mix | 3 |
| `gpu_rl`, `gpu_mjlab`, `gpu_training_env` (`/opt/train`) | general libraries: rsl_rl's environment interface on the twin, mjlab's configs, PyTorch / Warp / MuJoCo Warp / mjlab / rsl_rl | library |

Nothing of layer 4 (self-play schedulers, opponent pools, pairing wrappers, rewards, curricula, training loops,
example policies) is in the seat. Not in the twin: the score and the sequence of points, the serve clock, the camera
images, and the real-limit rules G2 (the reflexes, the hold of a fallen robot; the fall test is reported).


## Moved from sport.toml and the seat's files (BLACKBOX, the maintainer 11-04; tennis_g1-9)

sport.toml goes into every seat as it is (the practice tree; /spec and RULES.md are built from its texts), and
sim/court.py, plugin.py and the toolkits are in the seat too. Since tennis_g1-9 they describe the platform's
players (the opponent's levels, the reference program, the practice player) only by what they see, how they act
and which level they are. Below, verbatim, every text and comment they held until then that said more (the
levels' networks and styles, the act delay, the reference program's loop, the revisions' history); the seat
texts that replace them are in the files. The practice player's own table ([devworld.practice_player]) and its
section of this README are TP's (the stronger practice player, tennis-g1-9-pp).
(tennis_g1-11, 11-06: the old nickname of level 4 in these quotes now reads "level 4", and its asymmetry id TG1L4;
the levels they name are those of their revision, before the renumbering of tennis_g1-11.)

### header comment (sport.toml)

```
# tennis_g1: robot tennis on the Unitree G1 humanoid, real time, Engineer track only (the release of 2026-10-21: the G1
# is the common body; tennis is one of the 16 core sports). Built on the structure of tabletennis_g1 (PR #293) and the
# ball physics, referee and cameras of tennis_h1. The venue (sim/court.py VENUE_ID "red_g1") is the owner's decision of
# 2026-10-27 (option A): 11.0 x 5.5 m (inside the ITF red court's range), the net 0.80 m flat, the yellow ball, the
# drop serve (D13) on: the court on which our trained controller (an RL fine-tune of ATHLETE's G1 tennis policy on
# this body; trained/, licence trained/LICENSE.athlete) passed the court ladder and B9 (tests/b9_record.json). The red, orange,
# athlete and full courts are switches. Revision 3: the official opponents are the trained players
# (sim/platform_side.py, trained/g1player.py): L1-L3 at a seat's parity (cameras, D, joints), level 4 on the true ball.

```

### revision comment (sport.toml)

```
revision = "tennis_g1-9+core-0.5.25"  # tennis_g1-9 (2026-11-04: D14 option (c), the owner: in format match a level game
                                      # goes to the platform's level; core 0.5.25); tennis_g1-8 (2026-11-03, the recalibration under D13: lever 0 (stage 5's reference sees
                                      # its frames as a match delivers them), L2 + ball noise 0.02, L3 and level 4 + corner
                                      # aim 0.1; STANDARDS C4: the kit text names no method, the twin with the match's ball);
                                      # tennis_g1-7 (2026-11-03, the owner's D10 = C: real time, x1; main merged, core
                                      # 0.5.19): slowdown 1; the cameras without MSAA (the owner 11-02); the seat's tiles
                                      # drawn at capture (sim/tilepool.py); the platform level's report never waits under
                                      # the world lock; the reference program's observer in its own process and its loop
                                      # at 2 requests per decision (D12: the request limit stated in the instruction).
                                      # Levels, reference and goldens re-measured on the new pixels (see their records).
                                      # tennis_g1-6 (2026-10-31, the owner: move to main now, measure once; option 1,
                                      # the coordinator 2026-10-31 after B9 failed at D = 0: every trained player, the
                                      # levels and the reference program, schedules its commands 2 control steps after the
                                      # state it answers, the timing it was fine-tuned for, its ball flown on to that
                                      # step as in tennis_g1-4/5 (since 2026-11-01: with the decision step's ball L1-L2
                                      # levelled out); the seat stays at 0): main merged
                                      # (core 0.5.7): no reaction delay D (e = r + L, L = 0; was D = 2), the robot library
                                      # g1-7 (#417: any non-negative gains with the simulator's stability bound, the
                                      # trained players' own gains kept explicitly; the joint sensors' noise in the PD and
                                      # the observation, seeded by the match; the PD's damping implicit), the practice
                                      # NPC renamed the practice player, the seat's preset policies listed; the owner's
                                      # draw rule: a tie-break level at 10:10, or level at a D8 bound, is a draw where the
                                      # fixture allows one ([tiebreaks] draw_after = "game"), else a seeded fair coin toss.
                                      # tennis_g1-5 (2026-10-31): the official levels are the fine-tuned rally networks
                                      # (L1 F1, L2 F2b, L3 F3, level 4 F3 on the true ball; the owner 2026-10-29) and the
                                      # reference program plays F3; the robot is the library's g1-5 (Unitree's armature
                                      # per motor: #403's draft 693c0f75b, merged with tennis-g1-ft) and the seat's
                                      # toolkit follows it (bodies/realism.py, the robot-only model; toolkit 1.2.0); the
                                      # practice partner serves flat or lob (50/50; practice only). The rules, the timing
                                      # (D = 2) and the termination are tennis_g1-4's (at 10:10 the next point wins).
                                      # tennis_g1-4 (2026-10-27, the owner after the maintainer's realism rule): the
                                      # standard tie-break game (D1: to 7, lead 2, 11 at most; D8 60 points / 1500 s), the
                                      # reaction delay D = 2 steps (20 ms; the players' fly-forward lead = D), G2's reflexes
                                      # kept (the library does not clamp joint speed), the C-layer table ([realism]).
                                      # tennis_g1-3 (2026-10-27): the official opponents are the trained players
                                      # (sim/platform_side.py: L1-L3 on the cameras at the seat's parity, level 4 on the
                                      # true ball; the reference program the same player on the seat's side) and the
                                      # side camera sees both baselines (plugin CAMS). tennis_g1-2 (2026-10-27, the
                                      # owner's option A): the court ladder's court is the
                                      # default (court.VENUE_ID "red_g1": 11.0 x 5.5 m, net 0.80 m flat, the yellow
                                      # ball, the receiver placed 3.5 m from the net) and the drop serve is on
                                      # (referee.DROP_SERVE, D13): the world on which the trained controller passed B9,
                                      # so the game changed (new goldens). tennis_g1-1 (2026-10-21): the first build: red
                                      # court and ball, toss serve, the ATHLETE racket, two G1s on OpenArbiter, the ITF
                                      # referee (sim/referee.py), the scripted baseline as the placeholder opponent
```

### publish comment (sport.toml)

```
publish = true                        # the release (tennis_g1-7, 11-03): the release tasks are published in tasks/
                                      # (B5). The trained weights (trained/*.npz, fine-tuned from ATHLETE's m14_11) ship
                                      # with the repository: ATHLETE's authors gave written permission on 2026-11-03,
                                      # no further conditions (D5; trained/LICENSE.athlete, cite arXiv 2610.13572). Was
                                      # false until then: "not until the real opponents, the practice player and the
                                      # weights' licence"
```

### G0 rationale (sport.toml)

```
within its range the court is as large as a controller of this body has shown it can play. The court ladder (our controller: C3 rally + S1C2 drop serve, an RL fine-tune of ATHLETE's G1 tennis policy on this body, trained/; eo/train/harness/sweep.sh, results eo/train/eval/sweep/, copies in tests/b9/): 11.0 x 5.5 m with this net passes (one robot rallying in this world's ball model 305/308 = 0.990 of its shots in from the third on; drop serves 160/160 in the box; a 20-point referee game of two such robots: serves 20/20, returns of serve 19/20, rally shots from the third hit 585/590 in, 31.5 hits a point, 1 fall; rerun on this revision's world at the seat's reaction delay 1, four 20-point games: serves 80/80, returns of serve 79/80 (Wilson 95 % 0.93-1.00), rally shots 2693/2721 in, 36 hits a point, 43 of 80 points replayed at the 88 s cap of D9, 5 points with a fall: B9, tests/b9_record.json); 12.8 x 6.1 m with a 0.838 m net (the red court's largest) fails ONLY in the game (returns 10/20, 6 falls, all by the server running 3.3 m forward after its serve to the rally policy's fixed ready spot 3.5 m from the net) while its one-robot rally (306/308) and serves (160/160) pass: the limit is the current controller's, not the body's. OPEN: the court grows (12.8 x 6.1 m, then orange) when a controller passes the gate there. Why the yellow ball: our controller is trained on it; ATHLETE's released policy m14_11 measured on a red-court size loses 10 points at the second shot (0.88 -> 0.78) and 12 in steady rallies (0.47 -> 0.35) with the red ball alone (eo/wbc/COURT_STUDY.md section 3).
```

### D13 rationale (sport.toml)

```
our controller is trained for the drop serve only (S1C2: released 1.3 m high, 0.30 m ahead and 0.50 m right of the pelvis, at least 0.05 m behind the baseline; 160/160 in the box on this court, 20/20 in the referee game). The toss device's limits (D2) admit that drop.
```

### G2 trained players (sport.toml)

```
with the trained players it never triggered (0 in 80 B9 points)
```

### G3 ready spot (sport.toml)

```
2.0 m inside its baseline: the court ladder's placement, where the trained rally policy waits)
```
(tennis_g1-9's text. Since tennis_g1-10 the receiver is placed at the centre of the serve's service court and the
trained players' home rule moves the receiver's policy home back to this ready spot once its return is struck.)

### opponent_name (sport.toml)

```
opponent_name = "a G1 driven by the platform (the same robot, racket, joint interface and cameras as yours, its commands 2 control steps after the state they answer by design; levels 1-4: see `opponent` below)"
```

### levels comment (sport.toml)

```
levels = [1, 2, 3, 4]                 # 1-3: the trained players on the cameras (L1 F1, L2 F2b, L3 F3; tennis_g1-5); 4: level 4 (F3 on truth);
                                      # tennis_g1-8: L2 + ball noise 0.02, L3 and level 4 + corner aim 0.1 (sim/platform_side.py LEVELS)
```

### oracle comment (sport.toml)

```
oracle_class = "builtin_players:TrainedReference"   # our reference program: the trained controller (F3 + S1C2 since
                                      # tennis_g1-5; C3 + S1C2 before) on the seat's camera images (the program of level
                                      # 3, on the seat's side); since tennis_g1-6 it schedules each command 2 control steps
                                      # after the state it decided on (TrainedReference.DELAY_STEPS: its own program's
                                      # choice, the timing the networks were fine-tuned for; the seat's timing stays the
                                      # platform's: an act takes effect at the first control step after it arrives) and
                                      # flies its ball on to that step (BALL_LEAD_STEPS = 2, as level 3)
```

### reference comment (sport.toml)

```
reference = "trained"                 # the library the oracle uses (solution/skill): the weights and the player code
```

### live_note reference loop (sport.toml)

```
 Our reference program decides every 2 control steps with 2 requests (a `wait` to the next step, then its command with wait=True, whose reply is the next decision's state) and decodes and searches the camera images in a separate process (one observation at a time)."
```

### termination derivation (sport.toml)

```
                                      # 60 points), derived from the trained players' measured points (eo/tennis_rel
                                      # WORKLOG, stage 4): the longest score line was 11:10 = 21 decided points (since
                                      # tennis_g1-6 at most 20: 11:9 or level at 10:10; the bounds kept); the slowest
                                      # measured decided point averages 31 s (C3 vs C3 on the true ball; camera levels
                                      # 16-28 s; the fine-tuned levels of tennis_g1-5: 6-30 s per game, F3 vs F3 21-29 s,
                                      # the levels record's games and eo/ft/eval f3_*) and a replay (D9) lasts 88 s +
                                      # placement.
```

### [spec] opponent (sport.toml)

```
opponent = "format match: your opponent is a G1 like yours in the world, driven by the platform through the same joint interface, limits and joint sensors, a slower act timing by design (every command of it, its drop included, takes effect 2 control steps, 20 ms, after the state it answers: the timing its networks were fine-tuned for, its ball estimate flown on to that step; yours take effect at the first control step after they arrive: a handicap of the opponent, never an advantage) and, at levels 1-3, the same information: its robot's state as you read yours and its own two cameras' frames as your observe delivers them (the newest 6 control steps old). It is our trained controller (an RL fine-tune of ATHLETE's G1 tennis policy on this body), each level's rally network fine-tuned for this world's timing (a random command delay of 0-3 extra control steps) on this robot (Unitree's armature per motor): level 1 F1 (from training stage 1); level 2 F2b (from early in training stage 3) misjudging each incoming ball a little (its ball estimate off by a bias drawn once per ball, about 2 cm); level 3 F3 (from training stage 3) aiming about one rally shot in ten at a corner of your court instead of its centre; each with the trained drop serve (S1C2); level 4 is F3 reading the ball's true state instead of the cameras (declared asymmetry TG1L4), aiming like level 3. Neither the misjudged ball nor the aim changes its timing or its information. Measured against each other with this timing (screen/levels_record.json, 2026-11-04; decided points, Wilson 95 %): L1 won 43 of 120 against L2 (0.36 [0.28, 0.45]); L2 won 33 of 120 against L3 (0.28 [0.20, 0.36]); level 4 won 255 of 455 against L3 (0.56 [0.52, 0.61]). L1 returned 0 of 59 serves, L2 36 of 60, L3 278 of 284, level 4 219 of 232; our reference program (the L3 program on a seat, without the aim) won 20 of 20 games against L1, 15 of 20 against L2, 10 of 20 against L3 and 2 of 20 against level 4"
```

### execution_scatter (sport.toml)

```
(the trained players and your program move the joints;
```

### gains: trained players (sport.toml)

```
 The trained players send their own gains with every command (ATHLETE's m14_11: kp = armature x (2 pi 10 Hz)^2, 14-99 N m/rad; kd 0.9-6.3 N m s/rad), unchanged"
```

### gains source (sport.toml)

```
; the trained gains: trained/meta.json (ATHLETE's ONNX metadata)"
```

### gains where (sport.toml)

```
where = "bodies/control/opencontrol.py, bodies/servo.py Actuators; trained/g1player.py"
```

### [devworld] note practice player (sport.toml)

```
opponent practice_player: the practice partner, a player program of its own (not the official opponent at any of its levels, not the reference player), plays the other robot from its own observation (its state and the two cameras' images) through the same joint interface and act timing: a tie-break game to 7 under the duel's rules (both robots serve; /new first: you | opponent); its drop serve is one of two kinds, drawn per serve from your /new seed, about half each: flat (about 9 m/s at 32 degrees: its top about 1.8 m, bouncing up to about 1 m) or a high lob (9.4-10.1 m/s at 57-61 degrees: its top about 3.7 m from the right half and 4.5 m from the left; with backspin from the left half, side spin from the right; it bounces steeply up to about 1.9-2.2 m, and from the right half it kicks wide past the singles sideline); self (format duel): both robots yours.
```

### private_official comment (sport.toml)

```
   # the official opponents (sim/platform_side.py and the trained players, trained/: L1-L4), the reference player (builtin_players.py, the oracle: trained/ too) and the scripted baseline, the grader
```

### parity comment (sport.toml)

```
# Platform parity (core 0.4.7, core/parity.py; 10-24; core 0.5.0: no D): the platform's G1 decides on the state of
# step k and its commands take effect at the boundary where the core receives them + L (L = 0; sim/platform_side.py:
# decided_step, info_steps), as a seat's act does: its own computing time is its program latency. By design (tennis_g1-6,
# option 1 of 2026-10-31: the coordinator, provisionally until a d = 0 fine-tune) each level hands its command over 2
# steps after its decision (sim/platform_side.py LEVELS delay_steps: the timing its networks were fine-tuned for), so
# in effect at k + 2: a handicap (core/parity.py compare reports it as the side's program latency, direction
# program_latency; action timing is never declarable, what = action_delay, so it has no [[asymmetry]] entry: the texts
# opponent_name, [spec] opponent and TG1L4 state it). The seat stays at the platform's rule (in effect at the first
# control step after an act arrives). Levels 1-3 read what a seat reads: its robot's
# state (latency 0, the joint sensors' reading) and its two cameras' frames, the newest taken camera_latency_steps
# before the decision. The only declared difference is level 4's information (core/testkit t_parity).
```

### asymmetry (sport.toml)

```
id = "TG1L4"
```

### asymmetry text (sport.toml)

```
text = "level 4 reads the ball's true position and velocity at each decision instead of your two cameras (no camera latency, no detection or fit error); everything else as levels 1-3: its robot's state at latency 0 (as yours), its commands in effect 2 control steps after the state they answer (by design, as levels 1-3; yours at the first control step after they arrive), the same joints, gains and drop serve"
```

### sim/court.py

```
court of the court ladder that the trained controller passed (sport.toml G0, B9 record)
```

### sim/court.py

```
# EXACTLY the court of the court ladder the trained controller passed (eo/train/harness/sweep.sh court
```

### sim/court.py

```
# net (the trained rally policy's ready spot; the ladder's placement)
```

### sim/court.py

```
# Appendix I type 2 (the controller is trained on it; deviation G0)
```

### plugin.py

```
(unrounded, as
    level 4 reads them)
```

### seat/toolkit_nothing.toml

```
the trained players of the platform's opponents and our reference program (trained/: the weights, the policy, the camera ball estimator): not given
```

### seat/toolkit.toml

```
the trained players of the platform's opponents and our reference program (trained/: the weights, the policy, the camera ball estimator): not given
```
