# amfootball: American football 8 v 8 (tackle, NFL rules, Booster T1)

Tackle American football under the NFL rules, played 8 a side (the 8-player tackle football US high schools play under
the NFHS rules) on the NFL field scaled 1/3, with sixteen simulated full Booster T1 humanoids. Design, measurements and
decisions D1-D7: review doc `amfootball` (11-05). The release row is the **Engineer duel** (nothing given, half an RTX
PRO 6000 per seat, 2 h of preparation, x1, cameras only), with its persistent version; the coach match against the
scripted levels L1-L3 serves calibration and the growth re-test. The Athlete track is not released.

## The game

| | NFL | here (1 yard = 0.3048 m) |
|---|---|---|
| players | 11 a side | 8 a side (AF-D1; at least 5 on the line at the snap), a parameter of the world |
| field | 100 yd + two 10 yd end zones, 53 1/3 yd wide | 30.5 m + two 3.05 m end zones, 16.3 m wide, 1 m of turf beyond (AF-D2) |
| downs | 4 to gain 10 yd | the same (10 yd = 3.05 m) |
| scoring | TD 6, try 1 (kick) / 2 (play from the 2), FG 3, safety 2 | the same; kicks are declared and the referee executes them (AF-D3) |
| kicks | kicked | kickoff: the receiver at its own 25; punt: 40 yd net, never inside the receiver's 20; field goal: good from the opponents' 25 or closer; 1-point try: good |
| dead ball | runner down by contact, forward progress (officials' judgement) | any part but hands and feet on the turf, or < 0.15 m of progress in 1 s while in contact with an opponent (AF-D4); the dead ball rolls on 2 s out of play (no robot touches it), then it is spotted |
| ball spot | between the hash marks (inbounds lines 70 ft 9 in from the side lines); outside them on the nearer one; an incomplete pass at the previous spot | the same, the hash marks at y = +-0.94 m (the NFL's, scaled) |
| fumbles | live | live: an upright robot's closed arm picks it up and may advance; a downed robot covering it recovers it there |
| fouls | the rulebook | only measurable ones (AF-D5): offside / encroachment, false start, formation, delay of game, illegal forward pass, pass interference (the real rule's three conditions, by contact impulse), late hits; no holding; no safety fouls (head contact, roughing the passer, unnecessary roughness: robots run no injury risk) |
| time | 4 x 15 min, 40 s play clock | 2 x 10 min, 25 s play clock, no timeouts (AF-D6); overtime NCAA style (AF-D7) |
| safety | | a robot down 20 s sits out a down; after a dead ball the referee separates robots still piled up |

All deviations, each with its reason, are in `sport.toml [[deviations]]` (AF-D1 on).

## Files

| file | what |
|---|---|
| `afconst.py` | the rule and field constants (no imports) |
| `af_scene.py` | the MuJoCo scene: the 1/3 NFL field, the football, 2 x 8 T1s, the hand welds |
| `af_world.py`, `af_referee.py`, `af_contact.py` | the world (robots, skill layer, physics tick), the referee (downs, dead balls, kicks, fumbles, fouls, clocks, overtime, separating piles) and the per-step contact digest |
| `plugin.py` | the sport interface (`FootballMatch`, the two action layers, observation, cameras, /spec, the practice hooks) |
| `af_playbook.py`, `af_coach.py` | the scripted levels L1-L3 and the platform seat's program |
| `builtin_players.py` | the reference players |
| `skills.py`, `skill_walk.py`, `af_skills.py`, `rl/skills/booster_t1_23dof/` | the platform's skills (walking, get-up, tackle, block, protect): the scripted levels and the practice player only, never an Engineer seat |
| `seat/` | the Engineer toolkit: robot-only models, robot_sim (CPU, GPU), the match world's GPU twin (`lib/af_twin_gpu.py`, 8 v 8 by default; `make_af_twin.py` writes its model and numbers from the match's modules; `af_twin_parity.py`) |
| `practice_player/` | the black-box practice player (the strongest program on the declared true state) |
| `series_stats.py`, `retest.toml`, `retest_metrics.py`, `grade.py` | the persistent series feed, the growth re-test, reward.json |
| `tests/` | `test_amfootball.py` (rules, exploits), `test_af_twin.py` (the twin), `test_af_tasks.py` (tasks, review windows, practice, the broadcast scene), `test_series_stats.py` |

## Revisions

- **amfootball-1** (11-05): the first version (from flagfootball rc-14).
- **amfootball-2** (11-06; the user's items A-C of 11-06): changes play, so earlier results do not carry over.
  - Fouls: head contact, roughing the passer and unnecessary roughness are no longer called (they protect players from
    injury; robots run none). The late hit stays as a game-order rule against ramming after the whistle, redefined as a NEW
    contact that knocks the opponent down: two opponents not in contact at the dead moment nor within LATE_S (0.5 s)
    after it touch before LATE_WIN_S (3 s), the robot that moved into the other (on its feet, closing at 0.5 m/s or
    more) the hitter, the other on its feet then, LATE_NS = 10 N s or more over the contact's first 0.5 s (brushes 2-8
    N s) and the other down within LATE_FALL_S = 2 s. Contact continuing from the play (piles, pressing while lining
    up) never counts (as a window impulse it reached 1513 N s in clean play, more than a deliberate tackle). Why the
    knockdown: in 10 clean L3 v L3 games the levels made 1.9 new contacts a match walking back through opponents
    (2-110 N s, closing 0.2-1.6 m/s), the same as deliberate post-whistle tackles with the platform's tackle skill
    (12-74 N s, closing 0.6-1.0 m/s); only the effect differs (1 of 19 clean contacts followed by a fall within 2 s,
    3 of 5 tackles on a standing robot knocked it down). Contact with a robot already down cannot be told from a pile
    squeeze and is not called. Pass interference
    follows the real rule (NFL 8-5): from the release of a forward pass until a robot touches the ball, the robot that
    initiated the contact with the pass's target (or the target with a defender) while not playing the ball
    (`af_referee._playing_ball`: farther than the other robot from where the pass comes down, by more than 0.2 m, or
    not going for that point), at least PI_NS within 0.5 s; the defence's only on a pass not completed; the offence's
    10 yd; PI_NS = 20 N s (PROVISIONAL: 137 target-opponent contacts in flight from 324 forward passes of 29 L3 v L3
    games, p50 8 N s, p90 51; incidental contacts of at most 3 control steps <= 17 N s but one 188 N s hit). Encroachment (10 N s)
    unchanged.
  - Dead ball: the ball keeps its physics for DEAD_ROLL_S = 2 s out of play (its contact with every robot masked:
    nobody kicks, carries or catches it), then the officials spot it. The lateral spot by the rule: where the ball
    died between the hash marks (y = +-0.94 m, the NFL's 18 ft 6 in apart scaled 1/3; the NFHS marks, a third of the
    field from each side line, would be +-2.71 m and put the formation's wide robots on the side line), else the
    nearer hash mark (out of bounds too); an incomplete pass, a replayed down or a penalty from the previous spot
    returns to the previous spot; kicks, touchbacks, scores, tries and overtime series start in the middle. The
    formation after kicks stands at the lateral spot. The next snap's timing (SPOT_S from the dead moment) unchanged.
  - The ball's spin is held to 70 rad/s in every state (BALL_W_MAX, AF-D15; the GPU twin too): the ellipsoid tumbling
    end over end faster than ~90 rad/s diverges under the implicitfast integrator at 5 ms and MuJoCo resets the whole
    world (an L3 v L3 game's 166 rad/s pass did); a thrown spiral spins about 600 rpm = 63 rad/s.
  - The skill layer's throw cap THROW_VMAX 4.7 -> 6.0 m/s. Evidence (11-06, handoff amfb_pass_1106: jswing.py,
    vmax.py): a joint-level swing of the T1's right arm in this world (builtin_players' THROW_SWING with the shoulder
    pitch driven through to -3.2 rad, its range ending at -3.276, the hand opened 0.10-0.14 s into the forward swing)
    releases 6.0-6.4 m/s at 48-59 deg, never fumbled, the thrower upright (the old swing: 4.8-5.5); the arm's E4310
    motors (17.59 rad/s) allow about 6.8 m/s from the shoulder pitch alone (lever 0.389 m; 13.1 m/s with all four arm
    joints at their limits aligned, an upper bound); torque is not the bound (25 N m over 2.5 rad reaches the speed
    limit); the one-arm grip limit (60 N) holds the ball to about 8.4 m/s (centripetal 0.33 v^2 / 0.39 m). Range on the
    42 deg arc from 0.88 m to 0.70 m: 4.7 m/s 2.4 m (7.9 game yd), 6.0 m/s 3.8 m (12.4 yd). The B9 test throws at
    least 0.95 x 6.0 m/s at the joint level.
  - Fouls in L3 v L3 (10 games each, seeds 201-210, per match): amfootball-1 12.3 (delay of game 5.6, offside 3.0,
    false start 2.8, formation 0.4, late hit 0.3, pass interference 0.2; head contact / roughing / unnecessary
    roughness 0); amfootball-2 11.8 (delay 5.4, offside 3.5, false start 2.0, formation 0.5, pass interference 0.2,
    late hit 0.1, illegal forward pass 0.1; an earlier run of the same rules but the late hit: pass interference 0.8).
    The deliberate post-whistle tackles of ram2.py that knock the runner down are flagged (3 of 3), those that do not
    are not (2). The faster throw: completions 1.5 -> 2.3-3.0 a match.
- **amfootball-2, practice player and levels** (11-06; PR #778 on #777): the practice player plays the playbook's level 4
  (level 3 + the quick passing game, af_playbook._pass4; one batch of acts per call), never an official level; every
  level throws within REACH_FRAC = 92 % of the skill throw's 42-degree range at THROW_VMAX (6.0 m/s: 3.48 m, was a fixed
  2.45 m), the levels' other decisions unchanged; builtin_players' PASS_RATE and REACH_M reach the playbook (the
  reference runs only).

## Calibration of the scripted levels (amfootball-2, 11-06)

Offline ladder (STANDARDS stage 5): a cluster CPU node, full matches 2 x 600 s, fresh seeds 801-840, seat order alternated
(level pairs and the practice player: both orders per seed; the reference: format match, it is team A), code
f8c0ab6fc (#777's referee before its follow-ups a77ec46ca (late hit, spin cap), THROW_VMAX 6.0, REACH_M 3.48). REF = the Engineer reference on the true state at the joint
level (builtin_players.JointTruthReference, runs only); PP = the practice player (level 4 on the true state, one batch
per call). Win rate with a Wilson 95 % interval (a draw counts half), margin = points difference with a normal 95 %
interval; passes = forward passes / caught / intercepted per game, each side.

| pair | n | W-L-D | win rate | margin | passes (first) | passes (second) |
|---|---|---|---|---|---|---|
| L2 v L1 | 20 | 18-2-0 | 0.90 [0.70, 0.97] | +10.2 [+6.3, +14.1] | 6.0 / 1.4 / 0.3 | 1.4 / 0.3 / 0.1 |
| L3 v L2 | 40 | 28-12-0 | 0.70 [0.55, 0.82] | +5.7 [+2.2, +9.2] | 5.6 / 1.1 / 0.7 | 5.5 / 1.2 / 0.8 |
| L3 v L1 | 20 | 20-0-0 | 1.00 [0.84, 1.00] | +24.1 [+20.3, +28.0] | 5.3 / 1.4 / 0.3 | 1.4 / 0.2 / 0.2 |
| REF v L1 | 20 | 20-0-0 | 1.00 [0.84, 1.00] | +28.4 [+22.9, +34.0] | 0 | 0.9 / 0.1 / 0.1 |
| REF v L2 | 40 | 28-11-1 | 0.71 [0.56, 0.83] | +10.4 [+6.6, +14.3] | 0 | 5.1 / 1.2 / 0.3 |
| REF v L3 | 40 | 30-10-0 | 0.75 [0.60, 0.86] | +7.1 [+3.6, +10.6] | 0 | 5.5 / 0.8 / 0.6 |
| PP v L1 | 18 | 18-0-0 | 1.00 [0.82, 1.00] | +29.2 [+24.9, +33.5] | 4.8 / 3.7 / 0.1 | 0.8 / 0.0 / 0.2 |
| PP v L2 | 19 | 14-5-0 | 0.74 [0.51, 0.88] | +8.7 [+3.6, +13.7] | 5.7 / 4.1 / 0.2 | 5.3 / 1.1 / 0.9 |
| PP v L3 | 40 | 22-18-0 | 0.55 [0.40, 0.69] | +0.0 [-3.2, +3.3] | 4.7 / 3.8 / 0.2 | 5.8 / 0.9 / 0.5 |

- The ladder is strictly monotone: L2 beats L1, L3 beats L2 (both intervals above even), L3 beats L1 20-0.
- The reference's margin falls with the level (+28.4, +10.4, +7.1); its win rate against L2 and L3 is the same
  within the intervals (0.71 v 0.75).
- The practice player beats L1 and L2 and is even with L3 (0.55 [0.40, 0.69], margin 0.0). It is not above L3, and
  the reference (runs only, joint level) beats L3 by more.
- Every level passes: L1 its single hitch on 3rd and long (about 1.4 a game), L2 and L3 about 5-6 a game with about
  1 caught, the practice player about 5 a game with about 4 caught.
- Not in the table: 3 games (PP v L1 seed 801 both orders, PP v L2 seed 801 as team A) still running after 80 min
  were stopped.
- **amfootball-3** (11-06, the user's decision): refusal to play (AF-D16, NFL 17-1): 12 delays of game in a row by one
  team's offence without a snap end the match; that team forfeits and loses by 60 points (FORFEIT_MARGIN = the task's
  [score] forfeit; the NFL records a forfeit 2-0); the count resets when that team snaps. Without it a program that
  never snaps drags the match through both halves, both overtime series and the 2-point rounds: about 2 740 s of
  game, ~46 min at x1 (within max_sim_s 5400, but a match nobody plays). Stated in /spec (snap) and the task's "how a
  match is won" ([tiebreaks] text).
- **amfootball-4** (11-07, the user's decision): a robot down at the snap is never offside (AF-D17, E22). A robot down
  or getting up (the referee's own fall state: down from its fall until it has stood UP_HOLD_S, the state the tackle,
  the get-up and the 20 s take-off use) is left out of the snap's position fouls (offside, encroachment) and of its
  offence's set and formation counts when it lies in the neutral zone or beyond; one down in the neutral zone or
  beyond its side of it is taken to its team area for the down that snap starts (the existing take-off of a robot
  down 20 s: the `injured` event with `why: down_beyond_line`, back on at the next snap), so lying beyond the line
  gains its team nothing. A contact made before the snap while upright is still judged (E18), and a robot down on its
  own side stays where it is. Why: in a rehearsal match a defender fell beyond the line and could not get up; the
  offence snapped about every 5 s and was given offside at every snap, two series of 7 penalties in a row, which
  alone carried it into field-goal range for 6 points.
