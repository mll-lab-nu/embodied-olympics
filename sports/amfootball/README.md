# amfootball: American football 8 v 8 (tackle, NFL rules, Booster T1)

Tackle American football under the NFL Official Playing Rules 2025, played 8 a side (the 8-player tackle football US
high schools play under the NFHS rules) on the NFL field scaled 1/3, with sixteen simulated full Booster T1 humanoids
(23 joints; the vendor's model, joint ranges and motor curves). The released Tasks are on the Engineer track: the
**duel** (fresh and persistent; nothing given, half an RTX PRO 6000 per seat, 2 h of preparation, x1, head cameras
only) and the coach **match** against the scripted levels, which serves calibration and the growth re-test. All
deviations from the rulebook, each with its reason, are in `sport.toml [[deviations]]` (AF-D1 to AF-D17).

| task | format | seats |
|---|---|---|
| `amfootball-duel-engineer-standard` | `duel` | A (team A) against B (team B); `FIRST_PLAYER`'s team receives the opening kickoff |
| `amfootball-duel-engineer-persistent-standard` | `duel` | the persistent release (the seat's workspace carries over) |
| `amfootball-match-engineer-standard` | `match` | A against the scripted team B (`RCB_LEVEL` 1-3, default 2; levels 2 and 3 official, level 1 a warm-up) |

## Tasks

The committed Tasks of this sport, all on the Engineer track, and the board each one is ranked on (README,
"The 18 sports"). An unranked variant plays the same way, but no board ranks it.

| Task (directory under `tasks/`) | Task key | Board |
|---|---|---|
| `amfootball-duel-engineer-persistent-standard` | `amfootball-duel-engineer-persistent` | Continual board |
| `amfootball-duel-engineer-standard` | `amfootball-duel-engineer` | Episodic board |
| `amfootball-match-engineer-standard` | `amfootball-match-engineer` | unranked variant |

One match with the built-in reference player in every seat (Docker; machine and images: docs/QUICKSTART.md):

```bash
./eo run --task amfootball-duel-engineer --entry oracle
```

A Continual series on a persistent Task: `./eo series` (tools/continual/README.md). Athlete-track Tasks
(the skill layer, unranked) are not committed; `python3 tools/generate.py ensure <task key>` writes one into
`build/tasks/` on demand.

## The game

| | NFL | here (1 yard = 0.3048 m) |
|---|---|---|
| players | 11 a side | 8 a side (AF-D1; at least 5 on the line at the snap), a parameter of the world |
| field | 100 yd + two 10 yd end zones, 53 1/3 yd wide | 30.5 m + two 3.05 m end zones, 16.3 m wide, 1 m of turf beyond (AF-D2) |
| downs | 4 to gain 10 yd | the same (10 yd = 3.05 m) |
| scoring | TD 6, try 1 (kick) / 2 (play from the 2), FG 3, safety 2 | the same; kicks are declared and the referee executes them (AF-D3) |
| kicks | kicked | kickoff: the receiver at its own 25; punt: 40 yd net, never inside the receiver's 20; field goal: good from the opponents' 25 or closer; 1-point try: good |
| dead ball | runner down by contact, forward progress (officials' judgement) | any part but hands and feet on the turf, or < 0.15 m of progress in 1 s while in contact with an opponent (AF-D4); the dead ball rolls on 2 s out of play (no robot touches it), then it is spotted |
| ball spot | between the hash marks; outside them on the nearer one; an incomplete pass at the previous spot | the same, the hash marks at y = +-0.94 m (the NFL's 18 ft 6 in apart, scaled) |
| fumbles | live | live: an upright robot's closed arm picks it up and may advance; a downed robot covering it recovers it there (AF-D10) |
| fouls | the rulebook | only measurable ones (AF-D5): offside / encroachment, false start, formation, delay of game, illegal forward pass, pass interference, late hits; no holding; no safety fouls (head contact, roughing the passer, unnecessary roughness: robots run no injury risk) |
| time | 4 x 15 min, 40 s play clock | 2 x 10 min, 25 s play clock, no timeouts (AF-D6); overtime NCAA style (AF-D7) |
| safety | | a robot down 20 s sits out a down; after a dead ball the referee separates robots still piled up (AF-D11) |

**Fouls measured by contact.**

- *Late hit*: a new contact after the dead ball that knocks the opponent down. Two opponents not in contact at the
  dead moment nor within `LATE_S` (0.5 s) after it touch before `LATE_WIN_S` (3 s); the robot that moved into the
  other (on its feet, closing at 0.5 m/s or more) is the hitter; the other is on its feet, the contact carries
  `LATE_NS` = 10 N s or more over its first 0.5 s, and the other is down within `LATE_FALL_S` = 2 s. Contact continuing
  from the play (piles, pressing while lining up) and contact with a robot already down are not called.
- *Pass interference* (NFL 8-5): from the release of a forward pass until a robot touches the ball, the robot that
  initiates contact with the pass's target (or the target with a defender) while not playing the ball
  (`af_referee._playing_ball`: farther than the other robot from where the pass comes down by more than 0.2 m, or not
  going for that point), at least `PI_NS` = 20 N s within 0.5 s; the defence's only on a pass not completed; the
  offence's costs 10 yd. Encroachment needs 10 N s.
- *Refusal to play* (AF-D16, NFL 17-1): 12 delays of game in a row by one team's offence without a snap end the match;
  that team forfeits and loses by 60 points (`[score] forfeit`); the count resets when the team snaps.
- *A robot down at the snap* (AF-D17, E22): a robot down or getting up (the referee's fall state, until it has stood
  `UP_HOLD_S`) is left out of the snap's offside and encroachment calls and of its offence's set and formation counts
  when it lies in the neutral zone or beyond; one down in the neutral zone or beyond its side of it is taken to its
  team area for that down (event `injured`, `why: down_beyond_line`) and returns at the next snap. A contact made
  before the snap while upright is still judged (E18).

Tiebreaks: more points after two halves; level in a fixture that allows a draw is a draw, otherwise overtime (one
series each from the opponents' 25-yard line, then at most 3 rounds of 2-point tries), then a coin toss drawn from the
seed. The continuous score is the point difference, overtime included (`[score]`, range -60 to 60).

## Interface

- **Engineer track** (action level `low`, the release track): a target for every joint of each robot every 20 ms
  control step, with the rule-level ball declarations; a batch takes effect at the first control step after it
  arrives and the world does not wait. The platform's PD acts every 5 ms behind a 20 ms action latency. If the program
  sends nothing, each robot holds its last row; a robot down for 20 s is taken to its team area for a down. The skill
  layer's actions (walk, stand, throw, tackle, block) are never given at this level (`[modes.low] forbidden`).
- **Observation** (`[observation]`): each own robot's head camera (25 Hz, a frame every 2nd control step, delivered
  2 steps (40 ms) late), the own robots' state, the referee and the unit's events. No ground truth.
- **Toolkit** (`seat/toolkit.toml`, at `/opt/robot` in the seat; `[seat.low]`): the robot-only models, `robot_sim`
  (CPU and GPU), and the match world's GPU twin `lib/af_twin_gpu.py` (8 v 8 by default; its model and rule numbers
  written from the match's modules by `make_af_twin.py`; parity in `af_twin_parity.py`). No platform skill or weights.
- **Practice world** (`[devworld]`): the match's world with opponent `none`, `practice_player` or `self`.
- **Practice player** (`practice_player/`, `[devworld.practice_player]`): the playbook's level 4 (level 3 plus the
  quick passing game) on the declared true state, one batch of acts every 5 control steps; never an official level. At
  the retest-only platform level 21 it plays team B of the match format.

Rule constants and texts: `sport.toml [spec]`; the constants in code: `afconst.py`.

## Measured facts

**Throw.** The skill layer's throw cap `THROW_VMAX` is 6.0 m/s. A joint-level swing of the T1's right arm (shoulder
pitch driven through to -3.2 rad, its range ending at -3.276; the hand opened 0.10-0.14 s into the forward swing)
releases 6.0-6.4 m/s at 48-59 deg, never fumbled, the thrower upright. The arm's E4310 motors (17.59 rad/s) allow about
6.8 m/s from the shoulder pitch alone (lever 0.389 m; 13.1 m/s with all four arm joints at their limits aligned, an
upper bound); torque is not the bound (25 N m over 2.5 rad reaches the speed limit); the one-arm grip limit (60 N)
holds the ball to about 8.4 m/s. Range on the 42 deg arc from 0.88 m to 0.70 m: 4.7 m/s 2.4 m (7.9 game yd), 6.0 m/s
3.8 m (12.4 yd). Every level throws within `REACH_FRAC` = 92 % of that range (3.48 m). The B9 test throws at least
0.95 x 6.0 m/s at the joint level.

**Ball spin** is held to 70 rad/s in every state (`BALL_W_MAX`, AF-D15; the GPU twin too): an ellipsoid tumbling end
over end faster than about 90 rad/s diverges under the implicitfast integrator at 5 ms and MuJoCo resets the world; a
thrown spiral spins about 600 rpm = 63 rad/s.

**Fouls per match** in L3 v L3 (10 games, seeds 201-210): 11.8 (delay 5.4, offside 3.5, false start 2.0, formation
0.5, pass interference 0.2, late hit 0.1, illegal forward pass 0.1). Pass interference contacts in flight (137 from 324
forward passes of 29 L3 v L3 games): p50 8 N s, p90 51 N s; `PI_NS` = 20 N s is provisional.

**Machine** (`[machine.format_size]`): duel seat 12 vCPU, world 20 vCPU (12 + 12 + 20 + 2 system + 2 practice players
on a 48-vCPU machine); match seat 16 vCPU, world 20 vCPU.

## Calibration of the scripted levels

Full matches 2 x 600 s on a cluster CPU node, fresh seeds 801-840, seat order alternated (level pairs and the practice
player: both orders per seed; the reference: format match, it is team A), on the amfootball-2 world with
`THROW_VMAX` 6.0 and `REACH_M` 3.48. REF = the Engineer reference on the true state at the joint level
(`builtin_players.JointTruthReference`, runs only); PP = the practice player. Win rate with a Wilson 95 % interval (a
draw counts half); margin = points difference with a normal 95 % interval; passes = forward passes / caught /
intercepted per game, each side.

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
- The reference's margin falls with the level (+28.4, +10.4, +7.1); its win rate against L2 and L3 is the same within
  the intervals (0.71 v 0.75).
- The practice player beats L1 and L2 and is even with L3; the reference (runs only, joint level) beats L3 by more.
- Every level passes: L1 its single hitch on 3rd and long (about 1.4 a game), L2 and L3 about 5-6 a game with about
  1 caught, the practice player about 5 a game with about 4 caught.
- Three games (PP v L1 seed 801 both orders, PP v L2 seed 801 as team A) still running after 80 min were stopped and
  are not in the table.

## Files

| file | what |
|---|---|
| `sport.toml` | rulebook and deviations AF-D1 to AF-D17, formats, modes, platform seat, timing, practice world and practice player, package, Engineer toolkit, termination, observation, rule texts (`[spec]`), tiebreaks, exploits, players, fairness, seeds, score, tasks, capabilities, machine sizes |
| `afconst.py` | the rule and field constants (no imports) |
| `af_scene.py` | the MuJoCo scene: the 1/3 NFL field, the football, 2 x 8 T1s, the hand welds |
| `af_world.py`, `af_referee.py`, `af_contact.py` | the world (robots, skill layer, physics tick), the referee (downs, dead balls, kicks, fumbles, fouls, clocks, overtime, separating piles) and the per-step contact digest |
| `af_perf.py` | the batched per-step paths for x1 speed, bit-identical to the per-robot code |
| `plugin.py` | the sport interface (`FootballMatch`, the two action layers, observation, cameras, /spec, the practice hooks) |
| `af_playbook.py`, `af_coach.py`, `af_stub.py` | the scripted levels' decisions, the platform seat's program, stub teams for tests |
| `builtin_players.py` | the reference players |
| `skills.py`, `skill_walk.py`, `af_skills.py`, `rl/skills/booster_t1_23dof/`, `SKILLS.md` | the platform's skills (walking, get-up, tackle, block, protect): the scripted levels and the practice player only, never an Engineer seat |
| `seat/` | the Engineer toolkit (above) |
| `practice_player/` | the black-box practice player (`team.py`) with its own copies of the playbook and rule constants (`af_plays.py`, `afrules.py`, regenerated by `sync.py`) |
| `models/` | camera-only decimated robot meshes for the players' images (`camera_lod/`, `NOTICE.md`) |
| `golden/` | golden replays: `duel-ref-s1-A`, `match-L2-stand-s202` |
| `screen/` | the reference check's match hook (`reference.py`) and screening hooks |
| `grade.py` | reward fields |
| `series_stats.py`, `retest.toml`, `retest_metrics.py` | the persistent series feed and the growth re-test |
| `seed_commitments.json`, `fullload.json` | public commitments of the hidden seeds; the full-load test rows |
| `tests/` | `test_amfootball.py` (rules, exploits, B9), `test_af_twin.py` (the twin), `test_af_tasks.py` (tasks, review windows, practice, the broadcast scene), `test_af_ws2.py` (contact skills), `test_af_ws3.py` (playbook on the kinematic arena `af_kinesim.py`), `test_af_perf.py` (fast paths), `test_series_stats.py`; `scenes.py` measures skill success rates by hand |

## Running the checks

```bash
python3 -m core.testkit tests sports/amfootball/plugin.py      # the sport's tests, in the sport's image
PYTHON=python3.12 tools/check amfootball --stages 1,2,3
python3 tools/golden.py replay amfootball
python3 sports/amfootball/tests/scenes.py tackle 2             # skill success rates (slow)
```

## Revision history

- amfootball-4 (2026-11-07): a robot down at the snap is never offside (AF-D17, E22); one down beyond its side of the
  line sits the down out in its team area.
- amfootball-3 (2026-11-06): refusal to play (12 delays of game in a row without a snap) forfeits (AF-D16).
- amfootball-2 (2026-11-06): no safety fouls; pass interference by the real rule; the late hit redefined as a
  knockdown; the dead ball rolls 2 s out of play, then is spotted between the hash marks; ball spin capped at 70 rad/s
  (AF-D15); throw cap 4.7 -> 6.0 m/s; the practice player plays level 4 with one batch per call; every level throws
  within 92 % of the throw's range. Earlier results do not carry over.
- amfootball-1 (2026-11-05): the first version (built from flagfootball rc-14).
