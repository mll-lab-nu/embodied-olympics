# javelin: the javelin throw final by robots

A new sport on the v0.2 framework, built from the shared throwing kit (`sports/_kit/throwing`): this directory holds the
rules and constants; the world, the actions, the referee and the observation are the kit's.

**Rules** (World Athletics C2.1, TR 25, 32, 38, with the deviations of `sport.toml`). A Unitree G1 humanoid
(the robot library's `bodies/unitree_g1`, 29 motor joints) stands on the runway and throws a 500 g javelin held at its grip in its right
hand. The centre of pressure sits behind the centre of mass, so the nose turns down along the path; a trial is valid
only if the javelin is thrown over the shoulder (the hand at least shoulder-high as it lets go), the tip lands first,
inside the 28.96 deg sector, and the robot neither touches the arc or the ground beyond it (any part, any force)
nor falls (D1, the fall rule of our five sports: more than 82 N of the ground's load on the parts but the feet over
0.1 s, the torso tilted more than 60 deg, or the pelvis below 0.45 m). The mark is measured from where the tip lands to the arc, rounded down
to the centimetre. Where to stand and whether to run up is the athlete's choice. The wind changes every
round and is read off two windsocks. The seat throws its six trials alone, one a round (D5): its result is its best valid
mark; there is no other athlete, no place and no winner, and the board compares the models. The continuous score (`[score]`, reward `continuous_score`) is that mark / the reference's mark in still air (`[spec] reference_m`, 14.30 m). The robot collides with itself and with the implement (the robot library's self-collision; the hand holding it excepted). Its whole-body power is enforced (`[spec] power`, D13): a trial over the cap, 2.7 kW peak (10 ms) or 1.0 kW sustained (1 s), is a foul, and final.json `power` records each trial's values; our own robots (the reference, the practice player) keep under the cap.

**Actions.** Real time (x1: one second of game time takes one second, `[timing] slowdown = 1`), on your trial. Low level: `game stance` (where the robot stands ready: x, y on the runway,
facing), then plans of joint targets for all 29 joints (one row per 10 ms, as often as you like; your program reads
the joint encoders and the pelvis IMU between them) with the release time. High level: `game throw SPEED ANGLE HEADING` (from standing, the nearest of the robot's throws in /spec `throws`,
`sports/_kit/throwing/library.py`). `/spec` gives the robot's joint table and
its MJCF; the player's container has MuJoCo for it.

**Practice** (`[devworld]`; the Engineer task: `game practice` and the sandbox `/opt/practice` in the seat). Opponent
`none`: your final alone; opponent `practice_player`: a final of two with the practice player (`practice_player/`). The
practice trees hold only the public files (`[package]`): no techniques or library of throws. The Athlete task has no
practice world (its planner needs the library).

| File | Part of contract ② | What it is |
|---|---|---|
| `sport.toml` | declarations | rule book and deviations, formats, modes, observation whitelist, the physics constants and their documentation, tiebreaks, exploit list, players, fairness, tasks |
| `plugin.py` | (all four, from the kit) | builds the event from `[spec]`: `kit.aero.Slender`, the runway and arc venue, `kit.throwing.robot.thrower("javelin_fist")`, the over-the-shoulder rule `kit.throwing.style.OverShoulder`, the reference's techniques |
| `techniques.json` | reference and high level | standing throws found by `python3 -m kit_offline.throwing.optimize sports/javelin/plugin.py` (`sports/_kit_offline/`): `level1`-`level3` (the first on the way to reach 60, 75, 90 % of the best found), each level's `_bold` technique (`--bold`: the farthest on the way short of the next level, valid in at least 50 % of a match's rounds) and `standing` (`--select`: the farthest of them that gives a valid mark in a 6-round final at least 95 % of the time, each as valid as in 30 rounds of a match's wind and gripper timing error); B9 asks that the safest of them be valid in at least 90 % of those rounds. Every technique keeps under the whole-body power cap and D1's fall rule (the search's guard); 10-23: `level2`, `level2_bold`, `level3` and `level3_bold` searched again each from itself (`--start techniques.json:NAME --sigma 0.08` or `0.15 --way-only`, 6 seeds, cluster A), each the valid one nearest its earlier still-air mark (the searches went farther). The `level*` names are those of the scripted robots up to javelin-23; the techniques stay for `standing` and the high level's library |
| `throws.json` | high level | the robot's throws: each technique with its release time shifted, and how often the technique is valid in a match's conditions, `valid_share` (`sports/_kit/throwing/library.py`, written with `techniques.json`; `--library` alone) |
| `builtin_players.py` | built-in players | `Reference` (throws `standing`, turning its stance by its measured release heading), `Random` |
| `grade.py` | reward fields | best mark and valid trials per seat |
| `seat/robot_only.xml` | the low seat | the robot's own model for the player's container (`python3 -m kit.throwing.seat sports/javelin/plugin.py`) |
| `practice_player/` | practice player | the black-box practice player (`[devworld.practice_player]`): `partner.py` (reads the wind off the windsocks, picks its far or safe technique, aims by its measured release heading, sends stance and plans) and `technique.json` (its own two techniques); only its own container mounts it |
| `screen/practice_player.py` | practice player | `make`: its techniques from its own optimizer searches (then `pick`); `strength`: its marks in the official final |
| `tests/test_javelin.py` | exploit list | one test per `[[exploits]]` entry (`tests/test_javelin_practice.py`: the practice worlds and the partner) |
| `golden/` | golden replays | recorded matches (`tools/golden.py record`) |

Run everything: `PYTHON=python3.11 tools/check javelin`.

## The platform's players (not shipped to seats)

The practice player is a black box to the seats (BLACKBOX, Chi 11-04): `sport.toml` goes into the seats' practice trees as it is, so its texts and comments say only what it sees and how it acts. How it decides is kept here.

**The practice player, how it decides** (`[devworld.practice_player] strength` and the practice note before 11-04): Mode strong reads its own side's truth (truth_state: the round's true wind, its own gripper timing error of the trial, which it cancels) and throws its own techniques (practice_player/strong.json: 18, each one's valid and mark by the wind along and across the runway without timing error, thrown with its own messages at its own timing); in practice finals of two it threw e08 300 times from the middle and either side (24.05 m in still air; from a search in a head wind of 2 m/s), t21 88 (-2 m/s down the runway), t22 78 (-3), e05 75 (1), t02 41 (2) and f06 18 (5); all valid. Its choice: the technique that adds most to its best mark, p x max(best, mark) + (1 - p) x best (p: the least valid of the four grid points around the wind, mark bilinear). Found by: screen/practice_player.py strong --prune from far and safe (technique.json), the earlier table's own techniques and 243 searches (the kit's exact search in a wind down and across the runway, restarted from earlier techniques: t02, t21, t22; screen/practice_player.py fine around an earlier technique's exact key poses, with key poses added around the release or not: e05, e08, f06), each but far and safe at the stance x -1.0 m (the schema's nearest to the arc: the same throw 0.5 m farther) and also from y +-1.5 m aimed along the line from the arc's centre (NAME.l, NAME.r); first all on a coarse grid of winds, then the survivors on the full one (-5 .. 5 m/s down the runway by 0.25, across it by 0.5), only the techniques it would throw somewhere kept. Mode l1 (practice_player/technique.json): safe 12.25 m in still air (valid in 100 of 100 match draws), far 12.70 m (87); in practice finals of two it threw safe 467 times (463 valid), far 133 (116); the wind it reads from its head camera's windsocks: off by 0.22 m/s on average (0.47 at the 90th percentile; 720 looks); its choice as above, by the wind down the runway it read (far when it read none). Stronger or weaker: which techniques strong.json (technique.json) holds; after a rule or robot change: the searches, strong (make, pick, table), then measure again and record it here

Mode strong: a strong program allowed in practice; on its own trials its robot reads its own side's truth, the round's true wind and its own gripper timing error of that trial (declared; your robot's observation never carries either), cancels the timing error and throws its own techniques (measured over 100 finals: its best mark 25.34 m on average; a thrower of 14.3 m in still air out-threw it in none of 100). Mode l1: it reads the wind off the windsocks in its head camera (a thrower of 14.3 m in still air out-threw it in all 100 finals).

The comments that were next to `[devworld.practice_player]` and `private_official`:

```
    player = "partner:Partner"            # module:class with core/local.py's player interface (Partner(spec, seat, seed).act(view)):
    # the class of its mode (C3.6; /new scene {"practice_player": "strong" | "l1"},
    # default strong): strong (partner.Strong, a strong program allowed in practice:
    # its own techniques, strong.json, and its own side's truth, below), l1 (partner.Windsock,
    # reads the wind off the windsocks in its head camera, technique.json)
    truth_state = true                    # C3.3 (11-02): in mode strong, on its own trial in a practice world against the
    # practice player, its robot's state (never the player's seat's) carries its own side's
    # truth, body.practice_truth: the round's wind (m/s, along and across the runway) and
    # its own gripper timing error of this trial (s), which it cancels (it sends its release
    # that much earlier); plugin.py Final.observe
    official = false                      # not the reference player
```

## Revision history

`sport.toml [sport] revision` (bump on any change that alters play): 24, Chi's review of 2026-11-05 (#382): the seat throws its 6 trials alone, the result its best valid mark; the 7 scripted robots, the levels L1-L4, the BOSS, the place and the winner are gone; a final is 6 units, at most 456 s simulated; the preparation 2 h (was 4 h), agent_timeout_s 11300; the registered hidden seed set dropped with its cells (the coordinator registers a new one); no technique changes; 23, the coordinator's call for the user of 2026-11-01 (task 32: the video review of the first valid agent match): TR 38.3, the back not towards the arc, judged at the release (D14: the chest at most release_chest_max_deg from the throw's direction), the stance's facing within +-90 deg; no technique of the platform or the practice player changes; 22, framework v0.1 (2026-11-01): the scripted athletes a platform seat (their stance and plan through the act path, in effect L steps after receipt, in the match's world), the Engineer seat given nothing ([seat.low] policies = []: no walking policy, no walk command, no handback of the legs), the scripted levels set again (L1-L3 0.8 / 0.9 / 1.0 R); 21, the user's decision of 2026-10-31: the throw over the shoulder, not slung (D6: the arm at least release_arm_min_deg above horizontal out to the side), D10's limit 30 -> 15 deg, a trial over the whole-body power cap a foul (D13; the coordinator's call for the user, revocable): every technique searched again; 20, the user's decision of 2026-10-30: let go, the robot cannot touch the javelin again: a push after the release gave marks its release speed cannot; 19, the user's decision of 2026-10-29: the players' cameras as the real G1's: the head camera only, the D435i's colour camera (640 x 360, 42.5 deg) at the URDF's place on the trunk, mounted level (both windsocks in view); no venue camera; 18: the javelin's axial drag from wind-tunnel data (D12: k_axial 0.35 -> 0.15); 17: the BOSS reads the player's commands (D11 (4)): it replays the player's last trial to know the mark to beat; 16: the fall rule of our five sports (D1: ground load on the parts but the feet, the torso's tilt, the pelvis's height) and the whole-body power cap of our robots (2.7 kW peak, 1.0 kW sustained; a player's power recorded, final.json power): techniques searched again under both, the BOSS's specialists and the practice player's too; 15: the robot's head camera, a third tile of the images ([observation] robot_cameras; the user, 10-22: every sport gives its players the G1's head camera); 14: the throw along the javelin's axis (D10), the fist hold, every technique searched again, level 4 the BOSS (D11), the practice worlds, the venue's new look in the images (a stadium bowl, boards with the event's name, the javelin's and the robot's finish; the open-air stadium by default, [observation] scene); 13: the Engineer track is open robot control: no skill in the loop, the walking policy on the legs only and its use recorded; 12: skill_contract in the spec, the indoor hall the players see, the deadlines in the instruction
