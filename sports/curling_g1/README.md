# curling_g1

Curling in which a Unitree G1 delivers every stone of a team: two teams slide granite stones down a sheet of ice
towards the house, 4 ends of 5 stones per team, and the player skips one team while its G1 slides from the hack and
lets go of each stone before the near hog line. The game (rules, formats, ends, stones, scoring, timing, cameras,
hidden ice, fairness) is set out below and in `sport.toml`; it comes from an earlier curling sport of the project
(revision curling-4, not part of this release). What this sport adds is the delivery. Released Tasks
(Engineer track, the low action level): `curling_g1-match-engineer-standard`, `curling_g1-match-engineer-persistent-standard`,
`curling_g1-duel-engineer-standard` and `curling_g1-duel-engineer-persistent-standard`. Rules: World Curling, The
Rules of Curling and Rules of Competition, with the deviations D1-D15 and the declared asymmetries CP1-CP3 of
`sport.toml`. Revision `curling_g1-18`.

## Tasks

The committed Tasks of this sport, all on the Engineer track, and the board each one is ranked on (README,
"The 18 sports"). An unranked variant plays the same way, but no board ranks it.

| Task (directory under `tasks/`) | Task key | Board |
|---|---|---|
| `curling_g1-duel-engineer-persistent-standard` | `curling-g1-duel-engineer-persistent` | Continual board |
| `curling_g1-duel-engineer-standard` | `curling-g1-duel-engineer` | Episodic board |
| `curling_g1-match-engineer-persistent-standard` | `curling-g1-match-engineer-persistent` | unranked variant |
| `curling_g1-match-engineer-standard` | `curling-g1-match-engineer` | unranked variant |

One match with the built-in reference player in every seat (Docker; machine and images: docs/QUICKSTART.md):

```bash
./eo run --task curling-g1-duel-engineer --entry oracle
```

A Continual series on a persistent Task: `./eo series` (tools/continual/README.md). Athlete-track Tasks
(the skill layer, unranked) are not committed; `python3 tools/generate.py ensure <task key>` writes one into
`build/tasks/` on demand.

## The delivery

`delivery.py` (MuJoCo, 1 ms steps): the full G1 of `bodies/unitree_g1` in a curler's slide pose (left foot sliding,
right leg trailing on its toe, left palm on a slider pad, right hand on a floating grip), the legs locked at
`body.toml`'s gain caps, waist and arms on the library's open control (the plan's gains and torques), the ice's
Coulomb friction applied by the sport. The thrower's push rows (one acceleration per 20 ms, 0-9.1 m/s^2: elite
curlers' mean push-off acceleration, Bi et al. 2026) push robot and stone together along the delivery angle (D7, at
most 3.45 m/s); the grip opens at the thrower's release time, which must come before the stone's front edge reaches
the near hog line (R5(e), D4: else the stone leaves play); the stone's state there starts its FCV1 path. A fall before
the release is a delivery fault. The plan goes on after the release: the hand off the handle is the thrower's, and a
touch of the moving stone in the 1 s after it removes the stone (R9(a)(I), D12). The cameras draw a grip adapter on
the right wrist and a stabiliser under the left palm (D15). The spin is the handle's turn at the release (D10).

## Rules and formats

| | |
|---|---|
| Game (D1, D2, D3, D5) | 4 ends of 5 stones per team; the higher total wins; at most 3 extra ends while tied, then the player with more chess-clock time left (the scripted team's clock never runs, so a tie in format match goes to it); no sweeping; no no-tick rule |
| Hammer (D6) | the team with the hammer in end 1 is decided by a coin toss drawn from the seed (`core.rng` stream `coin_toss`); the official match seeds are balanced (per level, half give the player the hammer) |
| Ice (D8, D10) | the FCV1 ice model times a deceleration scale kd, hidden, drawn per match from 0.80-1.10 (real sheets: 0.057-0.076 m/s^2, Paulley 2026), the same for both teams; kd is in final.json `ice_kd` after the match. A stone turned at 0.5 rad/s or more at the release gets pi/2 rad/s in the turn's direction; a slower one is released without spin and curls a random way, drawn per throw from the seed |
| Execution error | every thrower's is DigitalCurling3's default player's (0.0076 m/s, 0.1031 deg), on the push's speed and the angle; each team draws from its own stream (`default_rng([seed, end, stream, n])`), so no team can read its coming error off the other's |
| Delivery faults (D4, D12) | a delivery fault removes the delivered stone and moves nothing else: a fall before the release, the stone still held at the hog line, a release faster than 3.35 m/s, or a touch of the moving stone after the release |
| Clock (D13) | each side's game clock covers the whole match, extra ends included: 3600 s in both formats; core's watchdog enforces the task's wall-clock cap |
| Cameras (D14) | the G1's head camera (the real G1's D435i, 640 x 360, 42.5 deg, tilted 47.6 deg down as mounted) and an arena camera overhead the far house (600 x 1000); the reply to each throw shows the house right after that stone, and every stone it moved, came to rest. The cameras are declared per turn (`[observation] camera_rate`) |
| Formats | `match`: the player (yellow) against the scripted red team at levels 1-3; `duel`: seat A yellow against seat B red, both first orders |
| Score | success = winning the match; the continuous score is the stone share, points for / (points for + points against), 0.5 when nobody scored (`stone_share` in final.json and reward.json) |
| Seat | a CPU sport (`[pool] gpus = 0`); 2 h of preparation; no platform policy in the seat (`[seat.low] policies = []`) |

## Interface

- **Low level (the released tasks)**: open robot control (`[modes.low] official = "open"`). One act per turn,
  `{"type": "deliver", accel, angle, release_s, start_x, plan: {k0, rows, kp, kd, tau}}`: the push, one acceleration
  per 20 ms, and 17 upper-body joint targets per 20 ms with their gains and feed-forward torques. The episode keeps the
  deliver command. Each reply carries the robot's sensors up to `sensors_until_s` (the commanded release, before the
  grip opens). Gains above the stability bound are clipped. The oracle is `builtin_players.OpenReference` (the
  reference's decisions lowered by the toolkit-only skill `lowlevel/reference`). The throw contract (`skill_api.py`,
  `lowlevel/`, `[modes.low]` deliverable and cases) is an optional diagnostic.
- **High level** (no task in this release): `{"type": "throw", speed, angle, spin}` at the release line, lowered by the
  platform's skill (`skill.py`, private) to a deliver command (a push at 9.1 m/s^2, delivery angle, start offset and the
  handle's standard turn, then the hand lifted; noiseless within 0.001 m/s, 0.035 deg, 2 mm).
- **Toolkit** (`seat/toolkit.toml`): the delivery in the seat's own MuJoCo, bit for bit the match's
  (`seat/lib/slide.py`, `seat/delivery.xml`, `seat/slide.json`), and the training kit's twin (`seat/g1_twin.xml`,
  `seat/g1_chain.json`, `seat/lib/curling_gpu.py`: the delivery and the sheet batched; on the CPU in this sport). The
  full declaration: `sport.toml` `[spec]` (robot, throw, deliver, sensors), `[modes.low]`, `[seat.low]`.

## The scripted team and the practice player (not given to seats)

**Levels 1-3** (`curling_opponent.py`, `deep.py`; private: never in the practice sandbox or a practice world). Every
level plays the same deep search through the skill and the G1's delivery; the levels differ only in the execution
error of their own throws: level 1 throws at 3 x the player's (`LEVELS[1]` `noise_scale`), level 2 at the player's,
level 3 cancels its own scatter's draw (D11, `cancels_noise`). Every level reads the true stone positions and the true
kd (CP2); no level reads the player's commands. The opponents' decisions use a fixed budget (at most 800 model throws a
plan), so computing time cannot change their throws (about 1.9 s a throw with the delivery on a loaded host).

**The reference player** (`builtin_players.Reference`, camera-only): it learns kd from its own throws (`IceFit`: after
each throw that touched nothing, the kd under which that release stops where the reply image shows it) and searches
its shots on its own model of the sheet, valued by the match's win chance. `Random` is the random built-in player.

**The practice player** (`practice_player/`, its own container; mode by /new scene `{"practice_player": MODE}`): mode
`strong` (default) is the reference player's planner (`refplan.py`) on its own true state (the ice, the stones and its
own execution scatter's draw, which it cancels); mode `l1` (`player.py`) reads the stones from the house camera
(`see.py`) and makes a one-step greedy choice of draws and takeouts on `curling.py`'s public ice and rules. Both
deliver through `lower.py` from the seat's toolkit with the release model `data.json` (`make_data.py`). It is never the
official scripted team. Strength: `screen/practice_player_strength.py`, the table below.

### Retest-only levels

Format match takes three levels that are never offered to a seat (`sport.toml [devworld.practice_player]
platform_levels`; not in `[formats.match]` or `[official]` levels, no hidden seed cells); only the growth re-test sets
them (`RCB_LEVEL`):

- **21**: the practice player (mode strong) as the red team (`plugin.RetestMatch`).
- **11**: level 1 as evaluated before revision 17 (`curling_opponent.LEVELS[11]`): the situation planner one ply deep
  at the player's execution error. The seat is told `opponent_level` 1.
- **13**: level 3 as evaluated before revision 17 (`curling_opponent.LEVELS[13]`): the deep search with its own
  execution scatter's draw cancelled (D11) that also reads the player's issued deliver commands and, after 5 of the
  player's stones, answers only in the spins the player uses. The seat is told `opponent_level` 3
  (`plugin.SCRIPTED_RETEST_LEVELS`). The match's records (final.json `level`) say 11 or 13.

The growth re-test's capability tree is `retest.toml`, its metrics `retest_metrics.py`. With level 21 declared,
`practice_player/` is also in the official world's simulator directory (`[package] private_official`).

## Level ladder

### Levels 1-3 (curling_g1-17 on)

Both teams scripted, with the G1's deliveries (the world's skill and robot, the seed's ice, each team's own noise
stream), one CPU core a match; held-out seeds 9401-9440 (L3 v L1: 9401-9420), colour x hammer of end 1 balanced in
blocks of 4:

| pair | games | the higher level wins | Wilson 95 % | points (higher : lower) | ties |
|---|---|---|---|---|---|
| L2 v L1 | 40 | 35 (87.5 %) | [0.739, 0.945] | 223 : 59 | 0 |
| L3 v L2 | 40 | 37 (92.5 %) | [0.801, 0.974] | 220 : 55 | 0 |
| L3 v L1 | 20 | 20 (100 %) | [0.839, 1.000] | 155 : 12 | 0 |

Why one knob: scripted stand-ins of the entrants (the situation planner at 1x / 2.5x / 5x the player's error and the
deep search at 1x; seeds 9301-9312, about 11 matches a cell) scored the same share against a situation-planner level
and a deep-search level at the same error (0.377 and 0.376 on average), while the same deep search at 3x / 1x / 0x the
player's error gave 0.614 / 0.376 / 0.186; the cancel plus the spin read gave 0.190, the cancel alone 0.186. The
entrants' score follows the opponent's execution error far more than its decisions.

### The levels of curling_g1-16 (today's retest levels 11, 2, 13)

Head to head (`screen/levels_h2h.py`; seeds 9001-9040, L3 v L1: 9001-9020; one HPC cluster, one core a match,
portable float mode):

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

Paired on the same 120 seeds, the reference's L1 minus L2 is +0.158 wins a match [+0.050, +0.267] (point share +0.050
[+0.003, +0.096]) and L2 minus L3 +0.492 [+0.383, +0.600] (point share +0.236 [+0.191, +0.282]); bootstrap 95 %.
Mode `l1` of the practice player is about as strong as a one-step greedy level and weaker than today's level 1.

## Files

The sport follows the duel-core design: a pure simulator module (`curling.py`), a `duel_core.py` with a `Duel` class
(the match as a pure function of the seed, the first player and the commands) and `plugin.py` around them.

| File | What it is |
|---|---|
| `sport.toml` | declarations: deviations D1-D15, CP1-CP3, `[body]`, `[modes]` (high, low), rule constants (`[spec]` robot, throw, deliver, sensors), exploits E1-E24, the practice world (`[devworld]`, `[devworld.practice_player]`), the package manifest, the bounds (`[termination]`, `[timing]` failure_rule), tasks |
| `plugin.py` | `CurlingMatch` around `curling.Match` / `duel_core.Duel`; `make_deliver`; `ThrowLayer` (high) and `DeliverLayer` (low, `parse_deliver`); `robot_record` (the sensors cut before the release); the practice world (`practice_config`, `place_stones`, `practice_truth`); `RetestMatch` |
| `delivery.py` | the G1's delivery: model, settle (`python3 delivery.py pose` writes `slide_pose.json`'s settled block), `Delivery.run` / `deliver`, `check_plan`, the declared slide (`time_to_y`, `planned_release_s`, `hog_s`, `cut_s`) |
| `skill.py`, `calibration.json` | the platform's skill: `command(speed, angle, spin)` -> deliver command; `python3 skill.py calibrate`; private |
| `slide_pose.json` | the slide pose and its settled state, turn, lift and side tables; private (a practice tree builds the same delivery from `seat/`) |
| `curling.py` | FCV1 ice times kd, collisions, rules, `Match` |
| `duel_core.py` | `Duel(curling.Match)`: two seats, each its own noise stream |
| `curling_opponent.py`, `deep.py` | the scripted team, levels 1-3 and retest levels 11 / 13; private |
| `builtin_players.py` | `Reference`, `Random`, `OpenReference` (the low tasks' oracle) |
| `skill_api.py` | the throw contract (an optional diagnostic) |
| `grade.py`, `refcheck.py` | reward fields (with delivery faults); the reference check |
| `render.py` | the MJCF sheet and stones, the cameras' poses, the G1 and its head camera; the replay videos (a chase view of each delivery, the stone's travel) |
| `scenery.py`, `scenery_tex.py`, `scene/` | the venue round the sheet (drawing only: five sheets, boards, scoreboards, stands, a truss ceiling); `python3 scenery_tex.py` writes `scene/*.png` |
| `practice_player/` | the practice player: `strong.py`, `refplan.py`, `player.py`, `see.py`, `lower.py`, `data.json`, `make_data.py` |
| `lowlevel/` | the low level: `reference/` (the toolkit-only reference skill and its calibration), `boundary/` (the toolkit used without developing a skill), `seat.py` (the toolkit files made from `delivery.py`), `evaluator.py`, `cases/public.jsonl`, `reference_results.json` |
| `seat/` | the seat's toolkit: `toolkit.toml`, `delivery.xml`, `slide.json`, `robot_only.xml`, `lib/slide.py`, `lib/g1_hold.py`, the twin (`make_twin.py`, `g1_twin.xml`, `g1_chain.json`, `curling_twin.xml`, `lib/curling_gpu.py`) and its parity test `curling_parity.py` |
| `screen/` | screening hooks (`hooks.py`) and the C stepping loop (`fastsim.c`, bit-identical to `curling.py`'s), `platform_time.py` (the platform's wall time per act), `levels_h2h.py`, `practice_player_strength.py`, `practice_player_video.py` |
| `golden/` | golden replays: high level `duel-s1-A`, `duel-s5-B`, `duel-random-s3-A`, `match-L1-s7212`, `match-L2-s7303`, `match-L3-s7424`; low level (the built-in players' deliver command, no plan) `duel-low-s2-A`, `match-low-L2-s7313` |
| `tests/` | `test_curling_g1.py` (one test per exploit), `test_delivery.py` (the delivery and the skill), `test_feasibility.py` (B9), `test_lowlevel.py`, `test_practice.py` (the practice world, the bounds, E22-E24), `test_gpu_kit.py`, `test_retest_level.py`, `test_series_stats.py`, `test_specleak.py` |
| `retest.toml`, `retest_metrics.py`, `series_stats.py` | the growth re-test; the persistent series' previous-match statistics |
| `seed_commitments.json`, `calibration_commitments.json` | public commitments of the hidden seed sets |

## How to run its checks

```
PYTHON=python3.12 tools/check curling_g1                     # every stage
python3 -m core.testkit tests sports/curling_g1/plugin.py    # stage 2 alone: about 50 matches of real deliveries, tens of minutes
python3 tools/golden.py replay curling_g1                    # the golden replays
python3 tools/play_local.py curling_g1                       # one match of the built-in players in this process
```

A match of 41 deliveries takes about 36 s of wall time.

## Revision history

- curling: migrated from the legacy tree; two formats, `match` (one seat against the scripted red team) and `duel`.
- curling-2 (2026-10-08): each team draws its execution noise from its own stream (before, both teams' n-th stones drew
  the same numbers); in the duel a seeded coin toss decides who throws the first stone of end 1.
- curling-3 (2026-10-11): the ice's scale kd hidden and drawn per seed; the reply image after each throw; the reference
  learns kd; scripted level 3; the hammer in end 1 of format match by a coin toss (D6); the continuous score
  `stone_share`.
- curling-4 (2026-10-12): level 2 is level 3's planner with a larger execution error, level 1 a warm-up level; the
  reference never takes out through a protected guard.
- curling_g1: curling with a Unitree G1 delivering the stones (a copy of curling-4).
- curling_g1-2 (2026-10-20): the G1's slide delivery in MuJoCo (`delivery.py`), the throw at a fixed release line (y =
  8.5 m), two action levels: high = the throw lowered by the platform's skill, low = the robot's push-off and
  upper-body plan.
- curling_g1-3 (2026-10-21): the held stone is solid to the robot (all but the gripping hand); the sensor log without
  `fallen`; toolkit 1.1.0.
- curling_g1-4 (2026-10-21): the low tasks play with the skill in the loop; toolkit 1.1.1.
- curling_g1-5 (2026-10-21): the low tasks are open robot control (the program sends its own deliver commands).
- curling_g1-6 (2026-10-21): levels 2 and 3 play centre guards without the hammer; level 4 is a privileged level (D11);
  official levels 2-4.
- curling_g1-7 (2026-10-22): Engineer-only release (the platform skill private, no high tasks); the reference check on
  120 seeds per level; level 3's execution error is the player's.
- curling_g1-8 (2026-10-22): the observation adds the G1's head camera.
- curling_g1-10 (2026-10-24): the thrower chooses the release (`release_s`) before the near hog line (D4); the grip
  adapter and the stabiliser are drawn (D15); toolkit 1.2.0.
- curling_g1-11 (2026-10-29): open low-level control of the delivery: the push is the thrower's (`accel`), the hand off
  the handle after the release is the thrower's, the plan takes gains and feed-forward torques; toolkit 1.3.0.
- curling_g1-12 (2026-11-01): kd drawn from 0.80-1.10 (was 0.97-1.03); a stone released without spin curls a random
  way; every thrower's execution error DigitalCurling3's default player's (0.0076 m/s, 0.1031 deg); the joint sensing
  and implicit PD of the robot library; gains above the stability bound clipped; a release faster than 3.35 m/s a
  delivery fault; the seat's training kit; no platform policy in the seat; 2 h of preparation.
- curling_g1-13 (2026-11-01): level 3 is the privileged level's search without its privileges.
- curling_g1-14 (2026-11-06): the match plays as in curling_g1-13; a CPU sport (`[pool] gpus = 0`, the training kit on
  the CPU, toolkit 1.4.1); the persistent duel added; D13 states the game clock and core's wall-clock watchdog.
- curling_g1-15 (2026-11-06): the cameras declared per turn (`[observation] camera_rate = "per_turn"`); play unchanged.
- curling_g1-16 (2026-11-06): three official levels L1 < L2 < L3 and no warm-up level: the warm-up level removed,
  levels 2-4 renumbered 1-3, each the same program (default seeds 7202, 7303, 7404); the public match seeds keep their
  values (72xx now level 1, 73xx level 2, 74xx level 3); hidden seed cells map match/L2 -> L1, L3 -> L2, L4 -> L3;
  golden `match-L1-s1` removed.
- curling_g1-17 (2026-11-13): one search, one knob: every level plays level 2's deep search and the levels differ only
  in their own execution error (level 1 at 3x the player's, level 2 at the player's, level 3 cancels its own); level 3
  no longer reads the player's commands; goldens `match-L1-s7212` and `match-L3-s7424` re-recorded.
- curling_g1-18: retest-only scripted levels 11 and 13 (levels 1 and 3 as evaluated before revision 17); levels 1-3,
  the practice player, the duel and every task's play unchanged.
