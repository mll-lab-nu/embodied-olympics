# billiards_g1: 8-ball played by a Unitree G1

billiards (`sports/billiards`, revision billiards-3) with the cue in the hands of the robot library's Unitree G1,
released as an Engineer task: the player controls the robot's joints. The WPA 8-ball rules and deviations D1-D10, the
formats (`eightball` against the scripted opponent of levels 1-4, `duel`), the 60-shot limit, the scores, the clocks
and the fairness configuration are billiards'; the players see the table only through the robot's head camera.
Revision `billiards_g1-5` (-5: a third bridge, cloth: the left hand's closed bridge on the cloth, played from a player's stance with a pendulum stroke; -4: the right hand holds the cue loosely, a pivot, once the cue lies in the bridge, so the bridge aims it; -3: the head camera). Physics: MuJoCo 3.3.7 for the stroke and the camera, pooltool 0.6.0 for the table; image
`ghcr.io/mll-lab-nu/eai-olympiad-billiards-g1` (`tools/images/olympiad-billiards-g1`: both).

**The stroke (two physics).** Each shot the robot is teleported to a legal stance on the floor outside the table (no
walking, D12), bends and strokes in MuJoCo (`stage.py`). Where the cue tip meets the cue ball, the cue's state is
measured (speed, direction, elevation, tip offset: pooltool's V0, phi, theta, a, b) and pooltool plays the table from
it (`eightball.Game.shoot` through `Game.execute`). billiards' execution scatter is drawn on the measured state (D18).
A ball the robot, its cue or its bridge touches first is a foul (WPA 3.6, D15); no contact within 10 s is a shot-clock
foul (WPA 3.14, D16).

**The player's stroke (open joint control).** One act per turn, `stroke`: the stance (teleported), the bridge, and
the stroke as joint commands for the arbiter, at most 1000 rows at 10 ms (q targets, and optionally qd, tau, kp, kd),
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

**Opponents.** Levels 1-3 are the player's peers: each turn they make four looks with the same head camera (the
middle of each side and each end, facing the table's centre), find the balls with the platform's detector
(`lowlevel/reference/perceive.py`: each ball's centre fitted to its outline against the cloth, back-projected; per
ball the look where it is nearest and not occluded) and stroke at the table they see, under the robot's limits. Level 4, the BOSS, is
privileged: the true state, the platform's stroke skill, candidate strokes tried in the stroke stage before it
chooses, and the player's strokes read: after each shot its call and the cue direction its joint command produced give
the player's aim error (`eightball.read_error`), with which the BOSS judges the table it leaves. The reference program
with the true positions wins 80 % against level 1, 57 % level 2, 28 % level 3 (seeds 1-60) and 18 % against the BOSS
(11/60; 10/60 before the BOSS read strokes, `docs/screening/billiards_g1/boss/results.json`).

| Part | What |
|---|---|
| robot | the library's G1 (29 DOF, no fingers), driven only through its joint arbiter (`bodies/control/arbiter.py`) |
| cue | pooltool's (1.47 m, 0.567 kg), in the right hand: welded (`sports/_kit/grip.py`'s way) while carried, a pivot at the grip point (MuJoCo connect, `stage.PIVOT`) once it lies in the bridge's V; the bridge aims it |
| bridges (the player's choice) | `rest`: a mechanical bridge (WPA 1.4(c); 1.2 m, 0.25 kg, head friction 0.35 on the cloth); `hand`: a V-guide on the rail that closes over the cue like the finger of a closed bridge; both held by a cradle on the left wrist (no hands, D19) |
| reach | either bridge plays 72 % of (cue-ball position, direction) pairs on an empty table (61 % with 15 balls); the rest 62 %, the hand only near the cushion behind (0.08-0.33 m, 12 %); `/spec robot.bridges.reach` is the table |
| speed | 0.3-1.75 m/s: rest up to 1.3, hand up to 1.75 (the stance leans 0.25 rad), lower with a short backswing (D17); billiards: 0.3-7 |
| break | the hand from (W/2, 0.25) at 1.75 m/s: 26/40 racks break legally, 1/40 pots a ball (billiards at 6 m/s: 40/40, 26/40) |
| accuracy | 166/180 strokes land within 0.5 deg, 5 % speed, 0.15 tip offset (the platform's stroke; `docs/screening/billiards_g1/feasibility/lean.json`) |
| feasibility | 95.2 % of 7135 turns in play have a playable legal first hit (CI 94.7-95.7 %; `screen/b9.py`, `tests/b9_record.json`) |

| File | What |
|---|---|
| `stage.py` | the MuJoCo stroke stage: the scene (G1, cue, bridges, table, balls), `run()` (the stroke, the measurement at contact, touches, falls; an optional closed-loop `controller` every 30 ms on the robot's own sensors) |
| `skill.py` | the platform's stroke skill (the opponents, the reference): stance search on the reach models (`reach_*.npz`), the posture, the stroke and its closed loop; `stroke_calibration.json` |
| `plugin.py` | billiards' plugin plus the stroke: `StrokeLayer` (the player's act), `BilliardsMatch.execute`, the opponents' strokes (`platform_stroke`, the BOSS's trials), `perceived` (the peers' four looks to positions), the camera job and the looks (`camera_job`, `look_of`), the practice hooks |
| `headcam.py` | the players' head camera: the dressed scene, the kinematic pose, the drawing and the camera's pose and intrinsics |
| `eightball.py`, `duel_core.py`, `render.py` | billiards' simulator with the stroke hook, the opponent levels (`LEVELS`), their reach (`REACH`) and view (`PERCEIVE`), the robot's break; `render.py` the spectators' top view |
| `builtin_players.py` | billiards' players under the robot's limits (`bridge_for`, `robot_shot`, `speed_cap`), lowered to stroke commands (`Lowered`, `OpenReference`) |
| `stroke_codec.py` | the compact columns (zlib'd integer steps on a fixed grid) |
| `lowlevel/`, `seat/`, `skill_api.py` | the reference program (`lowlevel/reference/engineer.py`), the platform's ball detector (`lowlevel/reference/perceive.py`), the seat's toolkit, and an optional skill-contract diagnostic (not scored) |
| `screen/` | feasibility (`b9.py`), calibration hooks, fairness shards, the BOSS's evaluation, stroke measurements (not in the simulator) |

Run: `PYTHON=python3.12 tools/check billiards_g1` (stages 1-6; a match takes minutes, so run stages 2, 4 and 5 on a
cluster; stage 6 needs local Docker). Measurements: `python3 sports/billiards_g1/screen/measure_stroke.py --caps`. The
spectator scene: `docs/screening/billiards_g1/presentation/`.

Known limits: the robot rarely pots on the break and plays slower than a human (1.75 m/s); about a quarter of the table's
(position, direction) pairs cannot be played by either bridge, so players must choose other shots; each stroke costs
about 1.5 s of computation (not on the players' clocks); MuJoCo's default friction 1.0 made the rest's head stick and
jump (fixed with real values; a note for other implements); from the head camera a tight rack hides about half its
balls (`docs/screening/billiards_g1/headcam/results.json`).
