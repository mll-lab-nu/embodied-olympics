# billiards_g1: 8-ball played by a Unitree G1

billiards (`sports/billiards`, revision billiards-3) with the cue in the hands of the robot library's Unitree G1,
released as an Engineer task: the player controls the robot's joints. The WPA 8-ball rules and deviations D1-D10, the
formats (`eightball` against the scripted opponent of levels 1-4, `duel`), the 60-shot limit, the scores, the clocks,
the cameras and the fairness configuration are billiards'. Revision `billiards_g1-2`. Physics: MuJoCo 3.3.7 for the
stroke, pooltool 0.6.0 for the table; image `ghcr.io/mll-lab-nu/eai-olympiad-billiards-g1`
(`tools/images/olympiad-billiards-g1`: both).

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

**Opponents.** Levels 1-3 are the player's peers: they read the ball positions from the top camera image
(`builtin_players.perceive`) and stroke at the table they see, under the robot's limits. Level 4, the BOSS, is
privileged: the true state, the platform's stroke skill, and candidate strokes tried in the stroke stage before it
chooses. The reference program wins 66 % against level 1, 53 % level 2, 34 % level 3, 17 % the BOSS (seeds 1-60; `docs/screening/billiards_g1/boss/results.json`).

| Part | What |
|---|---|
| robot | the library's G1 (29 DOF, no fingers), driven only through its joint arbiter (`bodies/control/arbiter.py`) |
| cue | pooltool's (1.47 m, 0.567 kg), welded in the right hand (`sports/_kit/grip.py`'s way) |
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
| `plugin.py` | billiards' plugin plus the stroke: `StrokeLayer` (the player's act), `BilliardsMatch.execute`, the opponents' strokes (`platform_stroke`, the BOSS's trials), `perceived` (the top camera to positions), the practice hooks |
| `eightball.py`, `duel_core.py`, `render.py` | billiards' simulator with the stroke hook, the opponent levels (`LEVELS`), their reach (`REACH`) and view (`PERCEIVE`), the robot's break |
| `builtin_players.py` | billiards' players under the robot's limits (`bridge_for`, `robot_shot`, `speed_cap`), lowered to stroke commands (`Lowered`, `OpenReference`) |
| `stroke_codec.py` | the compact columns (zlib'd integer steps on a fixed grid) |
| `lowlevel/`, `seat/`, `skill_api.py` | the reference program (`lowlevel/reference/engineer.py`), the seat's toolkit, and an optional skill-contract diagnostic (not scored) |
| `screen/` | feasibility (`b9.py`), calibration hooks, fairness shards, the BOSS's evaluation, stroke measurements (not in the simulator) |

Run: `PYTHON=python3.12 tools/check billiards_g1` (stages 1-6; a match takes minutes, so run stages 2, 4 and 5 on a
cluster; stage 6 needs local Docker). Measurements: `python3 sports/billiards_g1/screen/measure_stroke.py --caps`. The
spectator scene: `docs/screening/billiards_g1/presentation/`.

Known limits: the robot rarely pots on the break and plays slower than a human (1.75 m/s); about a quarter of the table's
(position, direction) pairs cannot be played by either bridge, so players must choose other shots; each stroke costs
about 1.5 s of computation (not on the players' clocks); MuJoCo's default friction 1.0 made the rest's head stick and
jump (fixed with real values; a note for other implements).
