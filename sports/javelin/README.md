# javelin: the javelin throw final by robots

A new sport on the v0.2 framework, built from the shared throwing kit (`sports/_kit/throwing`): this directory holds the
rules and constants; the world, the actions, the referee and the observation are the kit's.

**Rules** (World Athletics C2.1, TR 25, 32, 38, with the deviations D1-D7 of `sport.toml`). A Unitree G1 humanoid
(the robot library's `bodies/unitree_g1`, 29 motor joints) stands on the runway and throws a 500 g javelin held at its grip in its right
hand. The centre of pressure sits behind the centre of mass, so the nose turns down along the path; a trial is valid
only if the javelin is thrown over the shoulder (the hand at least shoulder-high as it lets go), the tip lands first,
inside the 28.96 deg sector, and the robot neither touches the arc or the ground beyond it (any part, any force)
nor falls (D1, the fall rule of our five sports: more than 82 N of the ground's load on the parts but the feet over
0.1 s, the torso tilted more than 60 deg, or the pelvis below 0.45 m). The mark is measured from where the tip lands to the arc, rounded down
to the centimetre. Where to stand and whether to run up is the athlete's choice. The wind changes every
round and is read off two windsocks. Six rounds (rounds 4-6 in the reverse ranking), best mark wins, ties by the next
best marks. Single: you and 7 scripted robots (level 1-3; from round 4 one that does not lead throws its level's bolder technique; level 4 is the BOSS, privileged: deviation D11), success = winning the final; the continuous score (`[score]`, reward `continuous_score`) is your best mark / the reference's mark in still air (`[spec] reference_m`). The robot collides with itself and with the implement (the robot library's self-collision; the hand holding it excepted). Its whole-body power is audited, not enforced (`[spec] power`: each trial's peak 10 ms and sustained 1 s positive mechanical power in final.json `power`); our own robots (the scripted levels, the BOSS, the reference, the practice player) keep under the cap, 2.7 kW peak and 1.0 kW sustained.

**Actions.** Real time (1/10 speed), on your trial. Low level: `game stance` (where the robot stands ready: x, y on the runway,
facing), then plans of joint targets for all 29 joints (one row per 10 ms, as often as you like; your program reads
the joint encoders and the pelvis IMU between them) with the release time. High level: `game throw SPEED ANGLE HEADING` (from standing, the nearest of the robot's throws in /spec `throws`,
`sports/_kit/throwing/library.py`). `/spec` gives the robot's joint table and
its MJCF; the player's container has MuJoCo for it.

**Practice** (`[devworld]`; the Engineer task: `game practice` and the sandbox `/opt/practice` in the seat). Opponent
`none`: your final alone (no scripted robot); opponent `practice_player`: a final of two with the practice player (`practice_player/`). The
scripted robots never enter practice (the kit's `practice_config`), and the practice trees hold only the public files
(`[package]`): no techniques, library of throws or BOSS data. The Athlete task has no practice world (its planner needs
the library).

| File | Part of contract ② | What it is |
|---|---|---|
| `sport.toml` | declarations | rule book and deviations, formats, modes, observation whitelist, the physics constants and their documentation, tiebreaks, exploit list, players, fairness, tasks |
| `plugin.py` | (all four, from the kit) | builds the event from `[spec]`: `kit.aero.Slender`, the runway and arc venue, `kit.throwing.robot.thrower("javelin_fist")`, the over-the-shoulder rule `kit.throwing.style.OverShoulder`, the scripted techniques |
| `techniques.json` | scripted athletes | standing throws found by `python3 -m kit_offline.throwing.optimize sports/javelin/plugin.py` (`sports/_kit_offline/`): `level1`-`level3` (the first on the way to reach 60, 75, 90 % of the best found), each level's `_bold` technique (`--bold`: the farthest on the way short of the next level, valid in at least 50 % of a match's rounds) and `standing` (`--select`: the farthest of them that gives a valid mark in a 6-round final at least 95 % of the time, each as valid as in 30 rounds of a match's wind and gripper timing error); B9 asks that the safest of them be valid in at least 90 % of those rounds. Every technique keeps under the whole-body power cap and D1's fall rule (the search's guard); 10-23: `level2`, `level2_bold`, `level3` and `level3_bold` searched again each from itself (`--start techniques.json:NAME --sigma 0.08` or `0.15 --way-only`, 6 seeds, cluster A), each the valid one nearest its earlier still-air mark (the searches went farther: kept to keep the levels' strength) |
| `throws.json` | high level | the robot's throws: each technique with its release time shifted, and how often the technique is valid in a match's conditions, `valid_share` (`sports/_kit/throwing/library.py`, written with `techniques.json`; `--library` alone) |
| `boss.json`, `boss_techniques.json` | the BOSS (level 4) | its table, every candidate's mark over a grid of winds, and its wind specialists (each the farthest valid technique of a search for one known wind, without robustness: `kit_offline.throwing.optimize --wind WX 0 --exact`); `python3 -m kit_offline.throwing.boss sports/javelin/plugin.py all --ways DIR` rewrites both (hours; `search NAME --ways DIR` runs one search apart, `table [--ways DIR]` only the table; `sports/_kit_offline/throwing/boss.py`). After a change of the techniques or the rules run `all`: `test_boss_table_is_the_simulators` fails until then |
| `builtin_players.py` | built-in players | `Reference` (throws `standing`, turning its stance by its measured release heading), `Random` |
| `grade.py` | reward fields | best mark, valid trials and rank per seat |
| `seat/robot_only.xml` | the low seat | the robot's own model for the player's container (`python3 -m kit.throwing.seat sports/javelin/plugin.py`) |
| `practice_player/` | practice player | the black-box practice player (`[devworld.practice_player]`): `partner.py` (reads the wind off the windsocks, picks its far or safe technique, aims by its measured release heading, sends stance and plans) and `technique.json` (its own two techniques); only its own container mounts it |
| `screen/practice_player.py` | practice player | `make`: its techniques from its own optimizer searches (then `pick`); `strength`: its record against the scripted levels |
| `tests/test_javelin.py` | exploit list | one test per `[[exploits]]` entry (`tests/test_javelin_practice.py`: the practice worlds and the partner) |
| `golden/` | golden replays | recorded matches (`tools/golden.py record`) |

Run everything: `PYTHON=python3.11 tools/check javelin`.
