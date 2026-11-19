# curling_g1

Curling with a Unitree G1 delivering every stone (revision curling_g1-18; design:
`progress/reports/14-curling-g1-impl/design.md`; the v0.1 release card: `cards/curling_g1/card.md` in the release site's repository). The game is `sports/curling` (curling-4, origin/main 73180bab0):
same rules, formats, ends, stones, scripted levels, scoring, timing, cameras, hidden ice kd and fairness. What changed
is the delivery. Not published (`publish = false`); no hidden seeds yet.

**The delivery** (`delivery.py`, MuJoCo, 1 ms steps): the full G1 of `bodies/unitree_g1` in a curler's slide pose (left
foot sliding, right leg trailing on its toe, left palm on a slider pad, right hand on a floating grip), legs locked at
`body.toml`'s gain caps, waist and arms on the library's open control (the plan's gains and torques), the ice's Coulomb friction applied by the sport. The
thrower's push rows (one acceleration per 20 ms, 0-9.1 m/s^2: elite curlers' mean push-off acceleration, Bi et al.
2026) push robot and stone together along the delivery angle (D7, at most 3.45 m/s); the grip opens at the
thrower's release time, which must come before the stone's front edge reaches the near hog line (R5(e), D4: else the
stone leaves play); the stone's state there starts its FCV1 path. A fall before the release is a delivery fault (the
stone leaves play). The plan goes on after the release: the hand off the handle is the thrower's, and a touch of
the moving stone in the 1 s after it removes the stone (R9(a)(I), D12). The cameras draw a grip adapter on the right wrist and a stabiliser under the left palm (D15). The spin is the handle's turn at the release (D10).

**Two action levels.** High (Agent as Athlete): `{"type": "throw", speed, angle, spin}` at the release line; the
platform's skill (`skill.py`) lowers it to the deliver command (a push at 9.1 m/s^2, delivery angle, start offset
and the handle's standard turn as 20 ms rows with their gravity torques, then the hand lifted; noiseless within 0.001 m/s, 0.035 deg, 2 mm). Low (Agent as Robotics Engineer):
`{"type": "deliver", accel, angle, release_s, start_x, plan: {k0, rows, kp, kd, tau}}`: the push, one acceleration per
20 ms, and 17 upper-body joint targets per 20 ms with their gains and feed-forward torques. The episode
keeps the deliver command; the execution noise acts on the push's speed and the angle. Each reply carries the robot's
sensors up to `sensors_until_s` (the commanded release, before the grip opens, E7/E14). Tasks (Engineer only, 2026-10-22):
`curling_g1-{match,duel}-engineer-standard` and `curling_g1-{match,duel}-engineer-persistent-standard` (low). The high level has no task in this release; its code stays
(the reference, the scripted team's delivery, the fairness check, the golden cases), and its skill is private. Game
clocks: 3600 s per side in both formats; core's watchdog enforces the task's wall-clock cap (D13). The low tasks are open robot control
(`[modes.low] official = "open"`, curling_g1-5, E21): the player's program sends its own deliver commands on its turn
(the push a declared platform force on the thrower's accelerations, D7; no throw skill, no skill container); the oracle is
`builtin_players.OpenReference` (the reference's decisions lowered by our toolkit-only skill `lowlevel/reference`).
The throw contract (`skill_api.py`, `lowlevel/`, `[modes.low]` deliverable and cases) is an optional diagnostic.

| File | What it is |
|---|---|
| `sport.toml` | declarations: deviations D1-D14, `[body]`, `[modes]` (high, low), rule constants (`[spec]` robot, throw, deliver, sensors, delays), exploits E1-E24, the practice world (`[devworld]`: opponents none, practice_player and self, `[devworld.practice_player]`; `[package]`: the public files), the bounds (`[termination]`, `[timing]` failure_rule), tasks |
| `plugin.py` | `CurlingMatch` around `curling.Match` / `duel_core.Duel`; `make_deliver` (every real throw is the G1's, one model per process); `ThrowLayer` (high, the skill) and `DeliverLayer` (low, `parse_deliver`); `robot_record` (the sensors cut before the release); the practice world (`practice_config`: opponent none = `EmptySheet`, self and practice_player = a duel world; `place_stones`; `practice_truth`) |
| `practice_player/` | the black-box practice player (its own container, never in a seat; mode by /new scene `{"practice_player": MODE}`): mode strong (default) `strong.py`, the reference player's planner (`refplan.py`, from `builtin_players.py`) on its own true state (`truth_state`: the ice, the stones, its own execution scatter's draw, which it cancels); mode l1 `player.py` `L1`: `see.py` the stones from the house camera, a one-step greedy choice of draws and takeouts on `curling.py`'s ice and rules (kd learnt from its own throws), `lower.py` its deliver commands with a handle turn from the seat's toolkit, `data.json` its release model (`make_data.py`, the toolkit's rehearsal); strength: `screen/practice_player_strength.py` |
| `delivery.py` | the G1's delivery: model, settle (`python3 delivery.py pose` writes `slide_pose.json`'s settled block), `Delivery.run` / `deliver`, `check_plan`, the declared slide (`time_to_y`, `planned_release_s`, `hog_s`, `cut_s`) |
| `skill.py`, `calibration.json` | the platform's skill: `command(speed, angle, spin)` -> deliver command; `python3 skill.py calibrate` (side gains, tables, off-grid check); private (`[package] private_official`): never in a seat or a practice tree |
| `slide_pose.json` | the slide pose and its settled state, turn, lift and side tables; private (the side table is the skill's): a practice tree builds the same delivery from `seat/` (`delivery.seat_pose`, bit for bit) |
| `curling.py` | FCV1 ice times kd, collisions, rules, `Match` (`deliver(team, command, noise)`, the ideal stub for curling.py alone; `Match(level, kd)` builds the scripted team, `Match(None, kd)` has none) |
| `curling_opponent.py`, `deep.py` | the official scripted team, levels 1-3 (curling_g1-17: one search, one knob): every level plays the deep search (`deep.py`) through the skill, and the levels differ only in the execution error of their own throws (the player's is DigitalCurling3's 0.0076 m/s, 0.1031 deg): level 1 at 3x the player's (`LEVELS[1]` `noise_scale`, `curling.Match._noise`), level 2 at the player's, level 3 cancels its own scatter's draw (D11, `cancels_noise`); no level reads the player's commands; private (`[package] private_official`): never in the practice sandbox or a practice world |
| `duel_core.py` | `Duel(curling.Match)`: two seats, each its own noise stream |
| `render.py` | the MJCF sheet and stones, the two arena cameras' poses, the G1 and its head camera (drawn only: it waits standing in the hack, below the hack camera's view, its head camera the real G1's D435i where Unitree's URDF mounts it, curling_g1-11; the hack camera only in the replay videos; the replay videos show each delivery in a chase view, `Recorder`, from `delivery.py`'s `frames_every`, and the stone's travel in a travel view); two scenes: the match's (the players' images, the core's replay video) and `Renderer`'s (its replay videos: the same, the ice reflecting the hall) |
| `scenery.py`, `scenery_tex.py`, `scene/` | the venue round the sheet (drawing only), laid out as a televised championship: five sheets A-E (dividers, lettered end boards), the rink's dasher boards, a scoreboard over each end of every sheet (a static layout), end video boards and a centre-hung scoreboard, broadcast camera positions, the officials' table, stands with spectators, a truss ceiling with LED lamp rows; "CURLING" its only word, no emblem or sponsor; `python3 scenery_tex.py` writes the textures `scene/*.png` |
| `builtin_players.py` | `Reference` (camera-only, learns kd; since 2026-10-21 it searches its shots on its own model of the sheet, valued by the match's win chance, in place of the original's `tactics()` below; ideal release: wins L1 100 % (seeds 1-100), L2 84.8 %, L3 65.5 % (seeds 1-400); the G1's deliveries (stage 5's path): L2 78.0 %, L3 66.0 % (seeds 1-400)), `Random`; at the low level they send the throw's deliver command without a plan (no spin); `OpenReference` (the low tasks' oracle) |
| `grade.py`, `refcheck.py` | reward fields (with delivery faults); the reference check (high level) |
| `screen/` | screening hooks (high level) and the C stepping loop; `platform_time.py`, the platform's wall time per act (`[termination] max_platform_s`) |
| `golden/` | golden replays (stage 3; `tools/golden.py record`, a lab workstation, curling_g1-3): high level `duel-s1-A`, `duel-s5-B`, `duel-random-s3-A`, `match-L1-s7212`, `match-L2-s7303`, `match-L3-s7424`; low level (the built-in players' deliver command, no plan) `duel-low-s2-A`, `match-low-L2-s7313` (curling_g1-16: the match cases renamed with their levels' new numbers, the same recordings; `match-L1-s1`, the warm-up level's, removed) |
| `tests/test_curling_g1.py`, `tests/test_delivery.py`, `tests/test_feasibility.py`, `tests/test_lowlevel.py`, `tests/test_practice.py` | one test per exploit; the delivery and the skill; the B9 feasibility rate ([modes] b9_test); the low level (toolkit, cases, open robot control); the practice world and its practice player, the bounds and the failure rule (E22-E24) |

Run: `PYTHON=python3.12 tools/check curling_g1`; alone: `python3 -m core.testkit tests sports/curling_g1/plugin.py`
(about 50 matches of real deliveries: tens of minutes). A match of 41 deliveries takes about 36 s of wall time.

**v0.1 (curling_g1-12, 2026-11-01; docs/UPDATE_v0.1.md, the user's decisions of 10-31):** the ice's kd is drawn
from 0.80-1.10 (was 0.97-1.03; real sheets' deceleration 0.057-0.076 m/s^2, Paulley 2026); a stone released without
spin curls a random way, drawn per throw (was straight); every thrower's execution error is DigitalCurling3's default
player's (0.0076 m/s, 0.1031 deg; was 0.004, 0.03, and each scripted level its own); levels 1-3 differ only in their
decisions; the robot library's joint sensing (its own stream per throw) and implicit PD; gains above the stability
bound are clipped, not refused; the platform skill and the low-level reference send their own gains (the body's servo
gains); the Engineer seat gets no platform policy, no GPU (a CPU sport, `[pool] gpus = 0`) and 2 h of preparation.

**curling_g1-13 (2026-11-01):** level 3 was no harder than level 2 (the reference won 68 % and 69 %, 600
seeds each). Level 3 now plays the BOSS's search (`boss=True`, `top=6`, `budget=800`) without `cancels_noise` and
`reads_commands`: the BOSS's search over the same noisy world any level sees. Levels 1, 2 and 4 and the world are bit
for bit as in curling_g1-12 (the 7 golden cases without level 3 record the same states).

## Revision history

What each `sport.toml` revision changed (moved here from sport.toml's header comments on 11-04,
BLACKBOX: the seats' practice trees carry sport.toml, so it names no detail of how the platform's players decide).

- curling_g1: curling with a Unitree G1 delivering the stones (a clone of sports/curling at origin/main 73180bab0,
  curling-4).
- curling_g1-2 (2026-10-20): the G1's slide delivery in MuJoCo (delivery.py), the throw at a fixed release line (y =
  8.5 m), two action levels: high = the throw lowered by the platform's skill (skill.py), low = the robot's push-off
  and upper-body plan.
- curling_g1-3 (2026-10-21): the held stone is solid to the robot (all but the gripping hand), the sensor log without
  `fallen`, toolkit 1.1.0.
- curling_g1-4 (2026-10-21): the low tasks play with the skill in the loop ([modes.low.inloop]), toolkit 1.1.1 (every
  tool's licence).
- curling_g1-5 (2026-10-21): the low tasks are open robot control ([modes.low] official = "open": the program sends
  its own deliver commands; no skill in the loop).
- curling_g1-6 (2026-10-21, scripted opponents and rules review): levels 2 and 3 play centre guards without the hammer
  (the takeout-only program won ~46% of level 2), level 4 is the BOSS (boss.py, deviation D11); official levels 2-4.
- curling_g1-7 (2026-10-22): Engineer-only release (the platform skill private, no high tasks); the duel clock 2400 s
  (D13); the reference check on 120 seeds per level; level 3's execution error is the player's (0.004 m/s, 0.03 deg;
  was 0.006, 0.035: with the G1's deliveries levels 2 and 3 were 6.5 pp apart, seeds 1-400, and level 3 above level 2
  on the check's seeds 1-120).
- curling_g1-8 (2026-10-22, the user's decision: every sport gives the player the G1's head camera): the observation
  adds the robot's head camera (head_left, 480 x 360, 58 deg, mount tilt 0.2 rad) where it waits, in the hack; the
  arena cameras stay (the skip's view of the far house).
- curling_g1-10 (2026-10-24, the user's decision via the coordinator): the thrower chooses the release (deliver
  release_s) before the stone reaches the near hog line (R5(e), D4: a stone still held there is removed); the
  platform's skill lets go at y = 8.5 m; the grip adapter and the stabiliser are drawn (D15); toolkit 1.2.0.
- curling_g1-11 (2026-10-29, the user's decision via the coordinator, 10-28): open low-level control of the delivery:
  the push is the thrower's (deliver accel: one acceleration per 20 ms, 0-9.1 m/s^2, elite curlers' mean push-off
  acceleration, Bi et al. 2026), the hand off the handle after the release is the thrower's (no platform lift; a touch
  of the moving stone is a burned stone, R9(a)(I)), the plan takes gains and feed-forward torques (the robot library's
  OpenArbiter); toolkit 1.3.0.
- curling_g1-13 (2026-11-01): level 3 is the BOSS's search without its privileges (was level 2's planner two plies
  deep, which the reference beat as often as level 2 over seeds 1-600: 69 % / 68 %; now 60 %, seeds 1-200).
- curling_g1-12 (2026-11-01, the v0.1 release, docs/UPDATE_v0.1.md; the user's decisions of 10-31): the ice's kd
  0.80-1.10 (was 0.97-1.03), a stone released without spin curls a random way (was straight), every thrower's
  execution error DigitalCurling3's default player's (0.0076 m/s, 0.1031 deg; was 0.004, 0.03, and the scripted levels
  their own), levels 1-3 differ only in their decisions (level 2: level 3's planner one ply deep), the joint sensing
  (the PD and the sensor log's joints read it; the IMU keeps its own noise) and the implicit PD of the robot library,
  gains above the stability bound clipped (not refused), a release faster than 3.35 m/s a delivery fault, the seat's
  GPU training kit (seat/g1_twin.xml, seat/g1_chain.json: [seat.low.train_kit]); the Engineer seat gets no platform
  policy ([seat.low] policies = []), a GPU and 2 h of preparation.
- curling_g1-14 (2026-11-06, the pre-release review of 11-05): the match plays as in
  curling_g1-13 (the golden cases replay unchanged); what a seat gets changed: a CPU sport, `[pool] gpus = 0` (the
  seat has no GPU; the training kit stays and runs on the CPU, lib/curling_gpu.py, toolkit 1.4.1); the duel,
  persistent, added for the Championship (`curling_g1-duel-engineer-persistent-standard`, the duel's seed
  set); D13 states the game clock and core's wall-clock watchdog; CP2 names the two cameras.
- curling_g1-18: retest-only scripted levels 11 and 13, levels 1 and 3 as evaluated before revision 17
  ("Retest-only levels" below). Levels 1-3, the practice player, the duel and every task's play are curling_g1-17's unchanged.
- curling_g1-17 (2026-11-13, the level ladder fix, LADDERFIX-CURLING; review handoff `screening/ladderfix_1113/curling/`):
  the frozen model-built programs scored the same share against levels 1 and 2 (drop 0.001, 95 % CI -0.036 to 0.042)
  and against level 3 and the practice player, although the levels beat each other head to head: the entrants' score
  share follows the opponent's execution error far more than its decisions (scripted stand-ins of several accuracies:
  level 1 (situation planner) and level 2 (deep search) gave them the same share, the same search at 0x / 1x / 2.5x /
  4x the player's error gave clearly different shares). The levels now play ONE search (level 2's deep search) and
  differ in ONE knob, the execution error of their own throws: level 1 at 3x the player's (`noise_scale`), level 2 at
  the player's (unchanged), level 3 cancels its own scatter's draw (D11); level 3 no longer reads the player's commands
  (the spin read). The `/spec` match_format, D11 and CP3 say so. Golden cases `match-L1-s7212` and `match-L3-s7424`
  re-recorded; level 2's (`match-L2-s7303`, `match-low-L2-s7313`) replay unchanged. Measurements: "Level ladder
  (curling_g1-17)" below.
- curling_g1-16 (2026-11-06, the unified level rule of the user's 11-06 decision; follows #772's curling_g1-15, the
  per-turn cameras): three official levels L1 < L2 < L3 and no warm-up level. The warm-up level 1 (a one-step greedy
  plan) is gone; levels 2, 3 and 4 are renumbered 1, 2 and 3, each the same program as before (its default seed too:
  7202, 7303, 7404); the strongest, privileged level (D11, deep.py, was boss.py) is level 3 and is never the practice
  player. `[formats.match]` and `[official]` levels = [1, 2, 3]; the public match seeds keep their values (72xx now
  level 1, 73xx level 2, 74xx level 3). The match cells of the hidden seed set map old -> new as match/L2 -> L1,
  match/L3 -> L2, match/L4 -> L3 (registered by the release batch). The golden match cases replay unchanged under
  their levels' new numbers; `match-L1-s1` (the warm-up level) is removed. The offline ladder: "Level ladder" below.
- 2026-10-26 (the user, via the coordinator): both formats keep [timing] clock_s = 3600 s, as main's turn sports do
  (no per-format clock).
- curling_g1-15 (2026-11-06, after curling_g1-14): the cameras declared per turn (`[observation] camera_rate =
  "per_turn"`): the TaskSpec's house and head cameras carry `rate = "per_turn"` (`rate_hz` null, latency 0) and
  the lock lists them as declared, not as gaps, so the Tasks freeze. The match, the instruction and the golden
  cases are unchanged.
- 2026-10-22 (the user, via the coordinator): the duel's chess clock is 2400 s (D13); an Engineer-only release (no
  Athlete task; the platform's throw skill, skill.py with its tables, is private: never in a seat or a practice tree).
- Design: progress/reports/14-curling-g1-impl/design.md.
- curling (CONTRIBUTING.md "Legacy sports", docs/ARCHITECTURE.md §2): migrated from the legacy tree (tools/olympiad/curling/). Two
  formats: `match` (one seat against the scripted red team, levels 1-3) and `duel` (seat A yellow against seat B red).
- curling-3 (2026-10-11): the ice's deceleration scale kd is hidden and drawn per seed, scripted level 3; the golden
  cases were re-recorded (the legacy recordings no longer replay since curling-2).
- curling-4 (2026-10-12, step-5 review C4): level 2 is level 3's planner with a larger execution error (a takeout-only
  program beat the old level 2), level 1 is a warm-up level (not official), the reference never takes out through a
  protected guard.

## Retest-only levels

Format match takes three levels that are never offered to a seat (`sport.toml [devworld.practice_player]
platform_levels`; not in `[formats.match]` or `[official]` levels, no hidden seed cells); only the growth re-test
sets them (`RCB_LEVEL`):

- **21**: the practice player (mode strong) as the red team (`plugin.RetestMatch`).
- **11**: level 1 as evaluated before revision 17; re-test only, never a practice or official opponent. It is
  curling_g1-16's level 1 verbatim (`curling_opponent.LEVELS[11]`): the situation planner one ply deep at the
  player's execution error. The seat is told `opponent_level` 1, as it was in the matches it replays.
- **13**: level 3 as evaluated before revision 17; reads the player's deliver commands; re-test only, never a
  practice or official opponent. It is curling_g1-16's level 3 verbatim (`curling_opponent.LEVELS[13]`): the deep
  search with its own execution scatter's draw cancelled (D11) that also reads the player's issued deliver commands
  and, after 5 of the player's stones, answers only in the spins the player uses. It exists so that the Checkpoint
  Evaluation rows played against curling_g1-16's level 3 can be replayed; the seat is told `opponent_level` 3, as it
  was in those matches (`plugin.SCRIPTED_RETEST_LEVELS`). The match's records (final.json `level`) say 11 or 13.

## Level ladder (curling_g1-17, 2026-11-13)

One search, one knob: every level plays level 2's deep search; level 1 throws at 3x the player's execution error,
level 2 at the player's, level 3 cancels its own (D11). Measured with the G1's deliveries (the world's skill and
robot, the seed's ice, each team's own noise stream), both teams scripted, one CPU core a match, one lab host;
the review handoff `screening/ladderfix_1113/curling/` (ladder_sim.py, raw/, summary.json).

Head to head, held-out seeds 9401-9440 (L3 v L1: 9401-9420), colour x hammer of end 1 balanced in blocks of 4:

| pair | games | the higher level wins | Wilson 95 % | points (higher : lower) | ties |
|---|---|---|---|---|---|
| L2 v L1 | 40 | 35 (87.5 %) | [0.739, 0.945] | 223 : 59 | 0 |
| L3 v L2 | 40 | 37 (92.5 %) | [0.801, 0.974] | 220 : 55 | 0 |
| L3 v L1 | 20 | 20 (100 %) | [0.839, 1.000] | 155 : 12 | 0 |

Why one knob: scripted stand-ins of the entrants (the situation planner at 1x / 2.5x / 5x the player's error and the
deep search at 1x; tuning seeds 9301-9312, about 11 matches a cell) scored the same share against curling_g1-16's
level 1 (situation planner) and level 2 (deep search), 0.377 and 0.376 on average, while the same deep search at 3x /
1x / 0x the player's error gave 0.614 / 0.376 / 0.186, every stand-in falling step by step; curling_g1-16's level 3
(cancel + the spin read) gave 0.190, the cancel alone 0.186. The opponents' decisions use a fixed budget (at most 800
model throws a plan), so their computing time cannot change their throws (about 1.9 s a throw with the delivery on a
loaded host). The frozen model-built programs against these levels: the handoff above (entrant_x1/).

## Level ladder (curling_g1-16, 2026-11-06)

The offline calibration record of the unified level rule (three official levels, L2 beats L1 and L3 beats L2 with
confidence intervals, the reference's wins fall with the level, the practice player measured against each). Code
curling_g1-16 (levels 1-3 = curling_g1-15's levels 2-4, the same programs: the golden cases replay identically);
HPC cluster CPU cores (one cluster for every row, one core a match, portable float mode);
fresh seeds outside the public official ones. Wilson 95 % intervals.

Head to head (`screen/levels_h2h.py`: both teams scripted, each level as it plays as the red team, privileges
included; the G1's deliveries; seeds 9001-9040 (L3 v L1: 9001-9020), colour x hammer of end 1 balanced in blocks of 4):

| pair | games | the higher level wins | Wilson 95 % | points (higher : lower) | ties |
|---|---|---|---|---|---|
| L2 v L1 | 40 | 29 (72.5 %) | [0.572, 0.839] | 139 : 95 | 0 |
| L3 v L2 | 40 | 38 (95.0 %) | [0.835, 0.986] | 236 : 49 | 0 |
| L3 v L1 | 20 | 19 (95.0 %) | [0.764, 0.991] | 97 : 22 | 0 |

Against each level (seat A; one match per seed):

| player | L1 | L2 | L3 |
|---|---|---|---|
| the reference, true state, high level (tools/check stage 5's path, `refcheck.reference_match`; seeds 9101-9220) | 92/120 [0.683, 0.833], points 441 : 265 | 73/120 [0.519, 0.691], 435 : 325 | 14/120 [0.071, 0.186], 254 : 485 |
| the low tasks' oracle, cameras (`screen/practice_player_strength.py l1-l3`; seeds 9001-9040) | 28/40 [0.546, 0.819] | 24/40 [0.446, 0.737] | 5/40 [0.055, 0.261] |
| the practice player, mode strong (`vs1-vs3`, its own truth; seeds 9001-9040) | 39/40 [0.871, 0.996] | 38/40 [0.835, 0.986] | 22/40 [0.398, 0.693] |

The reference's wins fall with the level; paired on the same 120 seeds, L1 minus L2 is +0.158 wins a match
[+0.050, +0.267] (point share +0.050 [+0.003, +0.096]) and L2 minus L3 +0.492 [+0.383, +0.600] (point share +0.236
[+0.191, +0.282]); bootstrap 95 %. The practice player is no level: it beats L3 in 22 of 40. Data and scripts:
the release review's handoff `levels_b_1106/curling_g1/` (ladder.json, raw/).

The growth re-test (no revision change, the official levels and tasks play as before):
`retest.toml` (the capability tree, the opponents L2 and L3 (curling_g1-15's L3 and BOSS) and the practice player) and `retest_metrics.py`;
`[devworld.practice_player] platform_levels = [21]`, a retest-only level of format match at which the red team is the
practice player in mode strong (`plugin.RetestMatch`), so `practice_player/` is also in the official world's
simulator directory (`[package] private_official`). The drills draw and takeout are not available yet.

The practice player's modes (`[devworld.practice_player]`, moved here from sport.toml on 11-04): strong (default)
strong.py, the reference player's planner (refplan.py: builtin_players.py's, as badminton_g1's practice player takes
its Engineer reference: a search valued by the match's win chance, the other team's best reply under the execution
scatter) on its own true state, its own scatter's draw cancelled; l1 player.py L1, see.py the stones from the house
camera and a one-step greedy choice of draws and takeouts (the shot that would score best if the end ended now) on
curling.py's public ice and rules; both deliver by lower.py from the seat's toolkit with its release model data.json
(make_data.py, the toolkit's rehearsal). Never the official scripted team (curling_opponent.py, deep.py). Mode l1 is
named after curling_g1-15's warm-up level 1, which it is about as strong as; it is weaker than today's level 1.

The scripted team's levels as the seat saw them before 11-04 (`[spec] match_format`; numbered as until curling_g1-15): level 1 draws to the button and
takes out your stones, choosing the shot that would score best if the end ended now; levels 2 and 3 choose among
draws, takeouts (also off-centre and firm), centre and corner guards, peels of your guards once the free guard zone
allows and, with the last stone, throw-aways, by a positional value and look one reply of yours ahead; level 3 also
tries freezes, come-arounds and taps and answers each of its best shots with your best reply under your execution
error; level 4, the BOSS (D11), plays as level 3 and also cancels its own execution error, searches on a model of the
laws on the true ice and replays your issued commands without the scatter to learn your spins, replying in your spins
once you have thrown 5 stones.

The sections below describe the original sport (`sports/curling`) and its history.

## What changed from the legacy tasks

- **Level 2 rebuilt, level 1 a warm-up level, the reference's guard check** (revision curling-4, 2026-10-12; step-5
  review finding C4, the internal screening notes):
  - *The finding*: a ten-line takeout-only program (their stone nearest the tee within the house + 0.6 m hit at
    2.0 m/s, else a draw to the button; documented ice, ccw) beat curling-3's level 2 in 16 of 20 matches (true
    stones, seeds 1-20, D6 coin toss), more than the reference (11 of 20): level 2 chose the shot that would score
    best if the end ended now, so it drew into the house while the program hit and stayed, and it hardly played a
    guard (8 of 410 stones against the program, 2 of 420 against the reference).
  - *Level 2* is now level 3's planner (`plan_l3`: positional value with the hammer, guards, peels and throw-aways,
    one reply of the player looked ahead) with a larger execution error, 0.010 m/s and 0.05 degrees (level 3: 0.006,
    0.035; level 1: 0.020, 0.08). The guard candidates are there, but against these players it seldom guards: the
    value of a draw into the house beats a guard nearly always (forcing a lead centre guard without the hammer held
    every program to 2.5-30% and the reference to 27.5-42.5%; research numbers in the report).
  - *Level 1 is a warm-up level* (`[official] levels = [2, 3]`): the takeout-only program and curling-2's reference
    plan (`screen/hooks.py` `legacy_basic`) win 75% and 62.5% of it (seeds 1-40), as many as the reference (62.5%);
    it stays playable (`RCB_LEVEL=1`) and is not scheduled or calibrated.
  - *The reference never takes out through a protected guard*: the takeout path check stopped where the stone was
    0.15 m/s faster than at its target, 3-5 m short of it, so a guard in front of the house was not seen and a firm
    hit through it was a free guard zone violation (30 of 111 "keep it clean" takeouts against a guarding level); the
    path is now checked against the guards the free guard zone protects all the way to the target (the Season-1
    check is kept for the other stones: a double through stones near the target stays allowed). With the hammer and
    no stone of its own in the house it comes around an opposition centre guard instead of playing a corner guard.
  - *Calibration* (true stones, seeds 1-40, one match per seed with the D6 coin toss, research code with the C
    stepping loop on an HPC cluster; in brackets seeds 1-80): the reference 62.5% / 57.5% (52.5%) / 45% (46.2%) against levels
    1 / 2 / 3; takeout-only 75% / 40% (45%) / 37.5% (32.5%); curling-2's plan 62.5% / 45% (47.5%) / 32.5% (37.5%);
    takeout-only on the learnt ice 75% / 37.5% / 42.5%; one rule 45% / 5% / 5%; fixed draw 17.5% / 2.5% / 2.5%; the
    reference's throws of another seed 2.5% / 0% / 0%. Every simple baseline loses the majority at levels 2 and 3;
    the reference wins the majority of level 2 and its wins fall with the level. The margin at level 2 is small:
    over seeds 1-80 the reference is 7.5 points better than the takeout-only program, and on seeds 41-80 alone
    they are level (the reference is not much stronger than the simple programs at any level tried).
  - *Fairness* (duel, the reference on both seats; the stage-4 matches in 16 seed shards on an HPC cluster, the C stepping
    loop): N = 1600, first player -2.0 +- 2.45 pp, seat A 0.0 +- 2.45 pp: pass. Seeds 1-400 alone give -6.25 pp (the
    coin toss of those seeds), so `[fairness] matches_per_order` is 800.
  - *Golden cases* (recorded on the official machine, commit 7b5cd6d1): new `match-L2-s7212`; `duel-s1-A`, `duel-s5-B`,
    `match-L1-s1`, `match-L3-s7303` re-recorded under curling-4; the laptop replays all six identically.
  - *Model trials* (step 5 on curling-4, 2026-10-13, all eight official seeds of levels 2 and 3, both hammer orders):
    GPT-6 Luna 0/8, GPT-6.1 SOL 7/8, GPT-6 Astra 8/8; SOL's and Astra's camera-only wins are registered in
    `[[reference.camera_wins]]`. The scripted team's two free guard zone violations in those matches (about 480 of
    its throws) come from its execution scatter on a nominally clear takeout, not from a blind spot of its planner,
    which simulates every candidate with the free guard zone rule.
- **Hidden ice and scripted level 3** (revision curling-3, 2026-10-11; screening internal screening report):
  - *The ice*: the deceleration law is multiplied by the ice's scale kd, one number per match for both teams, drawn
    from the seed's own named stream (`core.rng` stream `ice`, `plugin.ice_kd`) uniformly in 0.97-1.03 (the range of
    the validity pilot's hidden-ice condition: about +-1.1 m on a draw to the tee, ten times the length scatter of
    the execution noise). `[spec] ice` gives the law with kd and the range, not kd; the numbers worked out on the
    documented ice (a draw to the tee "about 2.39 m/s, aim about 3.1 degrees") are gone from the spec and the
    prompt. Neither the observation nor the replies hold kd or a quantity it can be read off (no coordinates, no
    throw durations, no actual release): exploit E7, `test_exploit_hidden_ice`. kd is in final.json (`ice_kd`, after
    the match) and in the state hash. kd = 1 replays curling-2 exactly (checked on whole matches of levels 1 and 2).
  - *The scripted team plays on the true ice* (deviation D8, its privilege, like a home team on its own ice): its
    aim and its planning copies use kd. Reasons: it is part of the environment, so its strength does not depend on
    how fast it would learn the ice (the levels stay comparable across seeds and the A2 measurement is the
    player's alone); a learning scripted team would be a second hidden quantity to calibrate. The master paths
    (`curling.master`) are cached per (spin, kd).
  - *Reply image* (`CurlingMatch.reply_views`, `[observation] reply_images`): the reply to each throw shows the
    house camera right after that stone (and every stone it moved) came to rest, before any other stone. In the
    match format the scripted team's reply runs inside the same action, so without it a player whose stone the
    reply moves never sees where it stopped and cannot learn the ice (the legacy service let the player look before
    the scripted team threw). Exploit E8, `test_reply_image_is_own_throw_at_rest`.
  - *The reference player learns kd* (`builtin_players.IceFit`, the validity pilot's method on camera data): after
    each of its throws that touched nothing it finds, in the reply image, the kd under which that release stops at
    the distance it sees (without a reply image: the next observation, if no later stone touched anything), and
    plays with the mean of these fits and one prior fit at kd = 1. A path for any kd is the documented path
    transformed (`Path.scaled`: distance and turned heading between two speeds scale by 1/kd).
  - *The reference player plays the hammer and the guards* (`builtin_players.tactics`, from the observation's score,
    end, hammer and stones left; the basic Season-1 plan is the fallback): last stone: a draw for one more point
    inside their best stone, else throw it away and keep the points; an empty house is blanked when keeping the
    hammer is worth more than a point (`wp`, the match's win chance under the match format's tie rule); when they
    sit shot, hit and stay. With the hammer: keep the end clean (their stones in the house hit, their centre guards
    peeled once the free guard zone allows, corner guards while it holds and the house is empty). Without it and
    trailing: centre guards in the free guard zone, then draws behind them. Guards also when level or ahead cost
    the reference about 15-35 points of win rate (research/rerun/curling_v3, 80 matches per level), so it guards
    only when trailing.
  - *Level 3* (`LEVELS[3]`, `curling.plan_l3`, the execution noise of level 2): its candidates are level 2's plus
    more draws, centre and corner guards, peels of the player's guards once the free guard zone allows, and, with
    the hammer at the last stone, throw-aways to blank the end. It values a finished end by its chance to win the
    match (`wp_scripted`: score, ends left, hammer, the match format's tie rule) and a position mid-end by the score
    if the end ended now and its closest stones, discounted early in the end (phi0 = 0.3 after the first stone, 1 at
    the last), plus the hammer's tactics (without the hammer its centre guards count; with it the player's centre
    guards and stones in the house count against it). It looks one reply ahead: its three best distinct shots,
    each against the player's greedy reply (the best end score for the player if the end ended then) among draws
    around the button, takeouts and peels. Its planning copies use a fast free flight (`Sheet.throw(fast=True)`:
    the stone follows the master path up to 0.1 m before any possible contact, then the 1 ms steps); real throws
    are always stepped in full. It decides in about 0.6 s per stone (official Python code, max 1.1 s).
  - *Continuous score*: the stone share, points for / (points for + points against), 0.5 when nobody scored
    (`plugin.stone_share`; final.json `stone_share`, reward.json `stone_share` / `<seat>_stone_share`).
  - *Calibration* (research/rerun/curling_v3, 2026-10-11; match format, both hammer orders per seed; "official
    order" = the scripted team has the hammer in end 1, D6): the reference plan() on the true stones (with IceFit
    and the tactics; seeds 1-40, 80 matches per level) wins 65% / 61% / 45% against levels 1 / 2 / 3 (official
    order 60% / 52.5% / 22.5%; stone share 0.60 / 0.52 / 0.43); the camera-only reference (seeds 1-10, 20 per
    level) 75% / 55% / 40%. Simple baselines (seeds 1-20, 40 per level): the fixed draw 17.5% / 0% / 0%, the
    one-rule player 37.5% / 2.5% / 0%, the reference's throws replayed on another seed 0% / 2.5% / 0%. Level 3's
    weights were tuned against the basic plan: with centre-guard weight >= 0.5 it guards about twice a match and
    the basic plan wins ~12%; with the minimax reply and five lines ~26%; the setting kept ~51%.
  - *B9 at the ends of the range* (kd = 0.97 and 1.03, 200 situations each, the C stepping loop that replays the
    Python loop bit for bit; kd = 1 reproduces the curling-2 B9 file exactly): draws into the house 200/200,
    takeouts 200/200 (guarded 175/175), with noise >= 50% 200/200 and 199-200/200; every successful release
    2.35-3.64 m/s (within the Sone machine's 2-4 m/s).
  - *The noise draw* is written out in `[spec] execution_noise_1sigma.draw`. `duel_core.Duel._noise` now honours
    the `noiseless` flag of planning copies like `curling.Match._noise` (it ignored it).
  - *The hammer in end 1 of the match format* (deviation D6, user decision of 2026-10-12): a coin toss drawn from the
    seed (`plugin.match_hammer`, core.rng stream `coin_toss` as in the duel) gives it to the player or to the scripted
    team; until then the scripted team always had it, which with level 3's hammer play made the official order much
    harder than the other (the reference: 22.5% against 67.5% with the hammer). The official match seeds are four per
    level, balanced (the player has the hammer for 7131, 7151, 7212, 7232, 7303, 7323). `game spec` says who has it
    (`match.hammer_end_1`), final.json too.
  - *The throw's contract* (P6) is written out in `[spec] throw`: frame, units and ranges, rounding, no interruption
    after the release (the stones run to rest inside the action), the delivery machine's scatter and nothing else,
    and the refusals (400 / 409 / 429); the full table is section 5 of the internal screening notes.
  - *Official configurations* (curling-3; curling-4: levels 2 and 3): level 3 with seeds 7303, 7313, 7323, 7343. The golden cases were recorded on the
    official machine (2026-10-12) and replay identically on the laptop; `match-L3-s7303` (the reference
    against level 3) was recorded with the research helper `research/rerun/curling_v3/code/golden_level.py`, since
    `tools/golden.py record` cannot set the scripted level. The golden cases were re-recorded (every
    match now has kd != 1).
- **Independent noise streams** (revision curling-2, user decision of 2026-10-08): the n-th stone of a team in an
  end draws its execution noise from the team's own stream, `default_rng([seed, end, stream, n])` (match: the player
  1, the scripted team 2; duel: the player who throws the first stone of end 1 1, the other 2). Legacy (and
  curling-1): both teams' n-th stones drew the same numbers (`default_rng([seed, end, n])`), so the team throwing
  later could read its coming error off the other team's stone and aim against it (the loophole the models used in
  darts). The duel is a pair of matches on the same seed with the first player swapped: the coin toss's result swaps
  with it, so the two players swap the streams and meet the same draws over the pair. The legacy records with throws
  no longer replay and are retired; the golden cases were re-recorded. Exploit probe and fairness:
  internal design notes (a scripted team that aims against the other team's n-th error won 69 of
  100 matches under curling-1, 46 under curling-2). Fairness under curling-2 (the reference on both seats, seeds
  1-400 x both first orders, N = 800, the stage-4 computation in shards): first player +0.5 pp (95% CI +-3.46), seat
  A 0.0 pp (+-3.46): pass; the two orders of every seed are exact mirror images (the streams follow the role).

- **Duel, hammer in end 1**: a seeded coin toss (WCF R5(a); `core.rng` stream `coin_toss`) decides who throws the
  first stone of end 1: FIRST_PLAYER if it falls 0, else the other seat. Legacy: FIRST_PLAYER always threw first. The
  hammer is worth about 14 pp of win rate between the reference players, which failed the first-order fairness
  check; the toss falls 0 for the official seeds 1-3, so those configurations (and the golden records) are unchanged.
- **Match, the scripted team's reply**: it throws inside the player's action (the reply to `act` already holds its
  stones); legacy: after the review. A match that ended during a review (clock) would differ; none of the records does.
- **Observation**: the throws since your last one (`throws_since_your_last`, pure) instead of the legacy
  "since your last call" news queue; one PNG of tiles (`house`, `hack`; since curling_g1-8 also `head`, the G1's head camera) instead of two PNGs.
- **Action**: `{"type": "throw", "speed", "angle", "spin"}` checked by the core's schema (numbers rounded to 6
  digits; `spin` exactly `ccw` / `cw`); the chess clocks ride along in the logged command (`clock_left_s`) for the tie
  rule. There is no `game throw` shortcut (core/game.py shortcuts take numbers only): `game act JSON`.
- **Start timeout**: in core 0.2.1 an incomplete match (no winner); legacy: a start forfeit, the present seat won.
  Core 0.2.2 (a duel seat that never starts loses) brings the legacy outcome back: the converted `nop-B` record
  then expects winner A (an intended rule change of the core, not of this sport).
- **Default seed of `match`**: `RCB_SEED` default 1 (legacy: the level's first official seed, 7101 / 7202).

## Pattern for duel_core sports

Curling and billiards share the legacy duel design: a pure simulator module (`curling.py`, `eightball.py`), a
`duel_core.py` with a `Duel` class (the match as a pure function of the seed, the first player and the commands, with
`play(seat, dec)`, `turn`, `done`, `winner`, `state_sha()`), and the generic `server_duel.py` + `sport.py` adapter
(validate, observation, spec, shot texts). To migrate such a sport:

1. `git mv` the simulator files and `duel_core.py` (and the single-player `Match` if the sport has one) into
   `sports/<sport>/`, **unchanged**. `server_duel.py`, `sport.py`, `replay.py`, `launch.py`, the metering copies, the
   prompts and the task sources are replaced by the core and are deleted (each sport had its own copies).
2. `plugin.py`: a `MatchBase` subclass that holds the `Duel` (or the single-player `Match`): `state_digest()` =
   `state_sha()` (this is what makes the legacy records replay bit-exactly), `apply()` = `play()`, `to_move()` =
   `turn`, `phase()` from `done`, `scores()` by side, `tiebreaks()` = the legacy winner rule split into named steps.
   Port `sport.py`'s validate into a `schema()` + a `SchemaLayer` (copy the clocks with `ctx_keys=("clock_left_s",)`
   if a legacy rule reads them, and apply that rule inside `apply()` so the state hash holds it as before), its
   observation into a pure `observe()` (no news queue: compute "since your last action" from the log) and its
   cameras into `cameras()` + `render_state()` + `Sport.scene()` (the legacy render.py's scene XML and camera poses).
   Clock and start forfeits are core decisions (`forfeit` rows): leave `forfeit()` at the default when the legacy
   server did not change the world on a forfeit, so the hash stays the legacy one.
3. Keep the legacy RNG draws where they are fair (moving them to `core.rng` changes every match); new randomness (here
   the coin toss) comes from `core.rng.stream`. But an execution draw shared by both players (the n-th stone of each
   team, the n-th shot of each player) is not fair: a player who acts later reads its own coming error off the
   opponent's. Give each player its own stream, keyed by its role in the pair of matches (curling-2, billiards keeps
   one draw per shot of the game, which only one player ever uses).
4. `golden/convert.py`: map each legacy command to the new command format, add the forfeit row from the raw
   episode's end row (the commands file has no forfeits), expected = manifest `final_sha`, scores (renamed to the new
   sides), the live winner, the number of commands. Check per-command hashes against `trace.json` too.
5. The reference player runs in the sim image for the checks (no SciPy there): numpy + Pillow only, and it reads its
   camera from the observation's tiles.
6. Fairness: a structural first-mover advantage (the hammer here, the break in 8-ball) fails the check; find what the
   rulebook says about who starts (a toss, a lag) and draw it from the seed, keeping the official seeds' order.
