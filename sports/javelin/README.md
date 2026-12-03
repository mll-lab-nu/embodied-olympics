# javelin: the javelin throw by robots

A Unitree G1 humanoid (the robot library's `bodies/unitree_g1`, 29 motor joints) stands on the runway and throws a
500 g javelin six times, alone. The rules are World Athletics C2.1 (TR 25, 32, 38) with the deviations D1-D14 of
`sport.toml`. The sport is built from the shared throwing kit (`sports/_kit/throwing`): this directory holds the rules,
the constants and the declarations; the world, the actions, the referee and the observation are the kit's. The
released tasks are Engineer tasks (open robot control, a seat in GPU mode) in format `solo`, fresh and persistent.

## Tasks

The committed Tasks of this sport, all on the Engineer track, and the board each one is ranked on (README,
"The 18 sports"). An unranked variant plays the same way, but no board ranks it.

| Task (directory under `tasks/`) | Task key | Board |
|---|---|---|
| `javelin-solo-engineer-persistent-standard` | `javelin-solo-engineer-persistent` | both boards (Episodic: its first round; Continual: all rounds) |
| `javelin-solo-engineer-standard` | `javelin-solo-engineer` | unranked variant |

One match with the built-in reference player in every seat (Docker; machine and images: docs/QUICKSTART.md):

```bash
./eo run --task javelin-solo-engineer --entry oracle
```

A Continual series on a persistent Task: `./eo series` (tools/continual/README.md). Athlete-track Tasks
(the skill layer, unranked) are not committed; `python3 tools/generate.py ensure <task key>` writes one into
`build/tasks/` on demand.

## Rules

- The javelin is held at its grip in the right hand. Its centre of pressure sits behind the centre of mass, so the nose
  turns down along the path.
- A trial is valid only if the javelin is thrown over the shoulder (the hand at least shoulder-high as it lets go), the
  tip lands first inside the 28.96 deg sector, and the robot neither touches the arc or the ground beyond it (any part,
  any force) nor falls (D1: more than 82 N of the ground's load on the parts but the feet over 0.1 s, the torso tilted
  more than 60 deg, or the pelvis below 0.45 m). TR 38.3: the back is not towards the arc at the release (D14).
- The mark is measured from where the tip lands to the arc, rounded down to the centimetre. Where to stand and whether
  to run up is the athlete's choice.
- The wind changes every round and is read off two windsocks.
- The seat throws its six trials alone, one a round (D5). Its result is its best valid mark; there is no other athlete,
  no place and no winner. The continuous score (`[score]`, reward `continuous_score`) is that mark over the reference's
  mark in still air (`[spec] reference_m`, 14.30 m).
- The robot collides with itself and with the implement (the hand holding it excepted). Its whole-body power is
  enforced (`[spec] power`, D13): a trial over the cap, 2.7 kW peak (10 ms) or 1.0 kW sustained (1 s), is a foul;
  final.json `power` records each trial's values. The reference and the practice player keep under the cap.
- Real time (`[timing] slowdown = 1`), 2 h of preparation; a final is 6 units, at most 456 s simulated.

## Interface

- Engineer (low level): `game stance` (where the robot stands ready: x, y on the runway, facing), then plans of joint
  targets for all 29 joints (one row per 10 ms, as often as you like; your program reads the joint encoders and the
  pelvis IMU between them) with the release time. No throwing skill and no walking policy.
- Camera: the head camera only, the real G1's RealSense D435i colour camera (640 x 360, 42.5 deg vertical), mounted
  level on the trunk with both windsocks in view; no venue camera (`[observation]`).
- `/spec` gives the robot's joint table and its MJCF; the seat toolkit (`seat/toolkit.toml`) adds the robot models,
  MuJoCo, the IK library and the GPU training kit (`[seat.low.train_kit]`).
- Athlete (high level, no task in this release): `game throw SPEED ANGLE HEADING` (from standing, the nearest of the
  robot's throws in /spec `throws`, `sports/_kit/throwing/library.py`).
- Practice (`[devworld]`; `game practice` and the sandbox `/opt/practice` in the seat): opponent `none` (your final
  alone) or `practice_player` (a final of two with the practice player). The practice trees hold only the public files
  (`[package]`): no techniques and no library of throws, so the Athlete level has no practice world.

## Files

| File | Part | What it is |
|---|---|---|
| `sport.toml` | declarations | rule book and deviations, formats, modes, observation whitelist, the physics constants and their documentation, tiebreaks, exploit list, players, fairness, tasks |
| `plugin.py` | all four parts, from the kit | builds the event from `[spec]`: `kit.aero.Slender`, the runway and arc venue, `kit.throwing.robot.thrower("javelin_fist")`, the over-the-shoulder rule `kit.throwing.style.OverShoulder`, the reference's techniques |
| `techniques.json` | reference and high level | standing throws found by the kit's technique search (below) |
| `throws.json` | high level | the robot's throws: each technique with its release time shifted, and how often it is valid in a match's conditions, `valid_share` (`sports/_kit/throwing/library.py`) |
| `skill_api.py` | contracts | the throw skill's contract |
| `builtin_players.py` | built-in players | `Reference` (throws `standing`, turning its stance by its measured release heading), `Random` |
| `grade.py` | reward fields | best mark and valid trials per seat |
| `seat/` | the low seat | the robot's own model (`robot_only.xml`, `thrower.xml`), the GPU twins and their parity checks (`g1_twin.xml`, `g1_javelin_twin.xml`, `throw_gpu.py`, `throw_parity.py`, `make_twin.py`), `toolkit.toml` |
| `lowlevel/` | low level | the optional throw diagnostic: evaluator, reference and boundary throws, public cases, `reference_results.json` |
| `practice_player/` | practice player | the black-box practice player (`[devworld.practice_player]`): `partner.py`, `strong.json` and `technique.json` (its techniques); only its own container mounts it |
| `screen/` | screening | `hooks.py`; `practice_player.py` (`make`: the practice player's techniques from its own searches, then `pick`; `strength`: its marks in the official final) |
| `series_stats.py`, `retest.toml`, `retest_metrics.py` | persistent series | the previous-final feed; the Checkpoint Evaluation's metrics |
| `tests/` | tests | `test_javelin.py`: one test per `[[exploits]]` entry; the practice worlds and the partner, B9, the field, the GPU kit, the spec leak check |
| `golden/` | golden replays | recorded finals (`tools/golden.py record`) |
| `fullload.json`, `seed_commitments.json` | records | the full-load measurement; the hidden seed commitments |

`techniques.json` holds `level1`-`level3` (the first on the way to reach 60, 75, 90 % of the best found), each level's
`_bold` technique (`--bold`: the farthest on the way short of the next level, valid in at least 50 % of a match's
rounds) and `standing` (`--select`: the farthest of them that gives a valid mark in a 6-round final at least 95 % of
the time, each as valid as in 30 rounds of a match's wind and gripper timing error). B9 asks that the safest of them be
valid in at least 90 % of those rounds. Every technique keeps under the whole-body power cap and D1's fall rule (the
search's guard). `level2`, `level2_bold`, `level3` and `level3_bold` were each searched again from themselves
(`--start techniques.json:NAME --sigma 0.08` or `0.15 --way-only`, 6 seeds), each the valid one nearest its earlier
still-air mark. The `level*` names come from the scripted robots of earlier revisions; the techniques stay for
`standing` and the high level's library. The search is `python3 -m kit_offline.throwing.optimize
sports/javelin/plugin.py` (`sports/_kit_offline/`, whose `__init__.py` has the run line); `--library` alone rewrites
`throws.json`.

## Running its checks

```
PYTHON=python3.11 tools/check javelin
python3 tools/golden.py replay javelin
```

## The practice player (not shipped to seats)

The practice player is a black box to the seats: `sport.toml` goes into the seats' practice trees as it is, so its
texts say only what it sees and how it acts. How it decides is kept here. Its class is `partner:Partner` (core/local.py's
player interface); the mode is chosen by `/new scene {"practice_player": "strong" | "l1"}`, default strong.

**Mode strong** (`partner.Strong`, a strong program allowed in practice). On its own trials its robot reads its own
side's truth (truth_state, `body.practice_truth`: the round's true wind along and across the runway and its own gripper
timing error of the trial, which it cancels by sending its release that much earlier); the player's own robot never
carries either. It throws its own techniques (`practice_player/strong.json`: 18, each one's validity and mark by the
wind along and across the runway without timing error). In practice finals of two it threw e08 300 times from the
middle and either side (24.05 m in still air; from a search in a head wind of 2 m/s), t21 88 (-2 m/s down the runway),
t22 78 (-3), e05 75 (1), t02 41 (2) and f06 18 (5); all valid. Its choice: the technique that adds most to its best
mark, p x max(best, mark) + (1 - p) x best (p: the least valid of the four grid points around the wind, mark
bilinear). Over 100 finals its best mark is 25.34 m on average; a thrower of 14.3 m in still air out-threw it in none
of 100.

How its techniques were found: `screen/practice_player.py strong --prune` from far and safe (`technique.json`), an
earlier table's own techniques and 243 searches (the kit's exact search in a wind down and across the runway, restarted
from earlier techniques: t02, t21, t22; `screen/practice_player.py fine` around an earlier technique's exact key poses,
with key poses added around the release or not: e05, e08, f06), each but far and safe at the stance x -1.0 m (the
schema's nearest to the arc: the same throw 0.5 m farther) and also from y +-1.5 m aimed along the line from the arc's
centre (NAME.l, NAME.r); first all on a coarse grid of winds, then the survivors on the full one (-5 .. 5 m/s down the
runway by 0.25, across it by 0.5), only the techniques it would throw somewhere kept.

**Mode l1** (`partner.Windsock`, `practice_player/technique.json`): safe 12.25 m in still air (valid in 100 of 100
match draws), far 12.70 m (87). In practice finals of two it threw safe 467 times (463 valid), far 133 (116). It reads
the wind from its head camera's windsocks: off by 0.22 m/s on average (0.47 at the 90th percentile; 720 looks); its
choice as above, by the wind down the runway it read (far when it read none). A thrower of 14.3 m in still air
out-threw it in all 100 finals.

Stronger or weaker: which techniques `strong.json` (`technique.json`) holds. After a rule or robot change: the
searches, strong (make, pick, table), then measure again and record it here.

## Revision history

`sport.toml [sport] revision` (bump on any change that alters play):

- `javelin-12`: `skill_contract` in the spec, the indoor hall the players see, the deadlines in the instruction.
- `javelin-13`: the Engineer track is open robot control: no skill in the loop, the walking policy on the legs only
  and its use recorded.
- `javelin-14`: the throw along the javelin's axis (D10), the fist hold, every technique searched again, a privileged
  level 4 (D11), the practice worlds, the venue's new look (a stadium bowl, boards with the event's name; the open-air
  stadium by default, `[observation] scene`).
- `javelin-15`: the robot's head camera, a third tile of the images (`[observation] robot_cameras`).
- `javelin-16`: the fall rule (D1: ground load on the parts but the feet, the torso's tilt, the pelvis's height) and the
  whole-body power cap (2.7 kW peak, 1.0 kW sustained; a player's power recorded, final.json `power`); techniques
  searched again under both.
- `javelin-17`: the privileged level reads the player's commands (D11 (4)): it replays the player's last trial to know
  the mark to beat.
- `javelin-18`: the javelin's axial drag from wind-tunnel data (D12: k_axial 0.35 -> 0.15).
- `javelin-19` (2026-10-29): the players' cameras as the real G1's: the head camera only, the D435i's colour camera
  (640 x 360, 42.5 deg) at the URDF's place on the trunk, mounted level (both windsocks in view); no venue camera.
- `javelin-20` (2026-10-30): once let go, the robot cannot touch the javelin again (a push after the release gave
  marks its release speed cannot).
- `javelin-21` (2026-10-31): the throw over the shoulder (D6: the arm at least `release_arm_min_deg` above horizontal
  out to the side), D10's limit 30 -> 15 deg, a trial over the whole-body power cap a foul (D13); every technique
  searched again.
- `javelin-22` (2026-11-01): the scripted athletes a platform seat (their stance and plan through the act path, in
  effect L steps after receipt), the Engineer seat given no walking policy, no walk command and no handback of the
  legs (`[seat.low] policies = []`), the scripted levels set again (L1-L3 0.8 / 0.9 / 1.0 R).
- `javelin-23` (2026-11-01): TR 38.3, the back not towards the arc, judged at the release (D14: the chest at most
  `release_chest_max_deg` from the throw's direction), the stance's facing within +-90 deg; no technique changes.
- `javelin-24` (2026-11-05): the seat throws its 6 trials alone, the result its best valid mark; the 7 scripted
  robots, the levels L1-L4, the place and the winner are gone; a final is 6 units, at most 456 s simulated; 2 h of
  preparation (4 h before), `agent_timeout_s` 11300; the earlier hidden seed set dropped with its cells; no technique
  changes.
