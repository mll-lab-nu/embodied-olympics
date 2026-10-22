# billiards_g1: 8-ball played by a Unitree G1

billiards (`sports/billiards`, revision billiards-3) with the cue in the hands of the robot library's Unitree G1. Everything
but the stroke is billiards': the WPA 8-ball rules and deviations D1-D10, the formats (`eightball` against the scripted
opponent of levels 1-3, `duel`), the 60-shot limit, the scores, the clocks, the cameras, the fairness configuration.
Revision `billiards_g1-1`. Physics: MuJoCo 3.3.7 for the stroke, pooltool 0.6.0 for the table; image
`ghcr.io/mll-lab-nu/eai-olympiad-billiards-g1` (`tools/images/olympiad-billiards-g1`: both).

**The stroke (two physics).** Each shot the robot is teleported to a legal stance on the floor outside the table (no
walking, D12), bends and strokes in MuJoCo (`stage.py`). Where the cue tip meets the cue ball, the cue's state is
measured (speed, direction, elevation, tip offset: pooltool's V0, phi, theta, a, b) and pooltool plays the table from
it (`eightball.Game.shoot` through `Game.execute`). billiards' execution scatter is drawn on the measured state (D18).
A ball the robot, its cue or its bridge touches first is a foul (WPA 3.6, D15); no contact within 10 s is a shot-clock
foul (WPA 3.14, D16).

| Part | What |
|---|---|
| robot | the library's G1 (29 DOF, no fingers), driven only through its joint arbiter (`bodies/control/arbiter.py`) |
| cue | pooltool's (1.47 m, 0.567 kg), welded in the right hand (`sports/_kit/grip.py`'s way) |
| bridges (the player's choice) | `rest`: a mechanical bridge (WPA 1.4(c); 1.2 m, 0.25 kg, head friction 0.35 on the cloth); `hand`: a V-guide on the rail that closes over the cue like the finger of a closed bridge; both held by a cradle on the left wrist (no hands, D19) |
| reach | either bridge plays 72 % of (cue-ball position, direction) pairs on an empty table (61 % with 15 balls); the rest 62 %, the hand only near the cushion behind (0.08-0.33 m, 12 %); `/spec robot.bridges.reach` is the table |
| speed | 0.3-1.75 m/s: rest up to 1.3, hand up to 1.75 (the stance leans 0.25 rad), lower with a short backswing (D17); billiards: 0.3-7 |
| break | the hand from (W/2, 0.25) at 1.75 m/s: 26/40 racks break legally, 1/40 pots a ball (billiards at 6 m/s: 40/40, 26/40) |
| accuracy | 166/180 strokes land within 0.5 deg, 5 % speed, 0.15 tip offset (the platform's stroke; `docs/screening/billiards_g1/feasibility/lean.json`) |
| feasibility | 95.1 % of 5446 turns in play have a playable legal first hit (CI 94.5-95.7 %; `screen/b9.py`, `tests/b9_record.json`) |

| File | What |
|---|---|
| `stage.py` | the MuJoCo stroke stage: the scene (G1, cue, bridges, table, balls), `run()` (the stroke, the measurement at contact, touches, falls; an optional closed-loop `controller` called every 30 ms with the robot's own sensors) |
| `skill.py` | the platform's stroke skill (high level, the scripted opponent): stance search on the reach models (`reach_*.npz`), the posture, the stroke with its closed-loop controller; `feasible()`, `max_speed()`, `speed_cap()`, `reach_table()`; `stroke_calibration.json` |
| `plugin.py` | billiards' plugin plus the stroke: `BilliardsMatch.execute`, the high level (`ShootLayer`: the shot and the bridge) and the low level (the player's own stroke skill in the loop) |
| `eightball.py`, `duel_core.py`, `render.py` | billiards' simulator with the stroke hook, the opponent's reach (`REACH`) and the robot's break |
| `builtin_players.py` | billiards' players, playing only strokes the robot can play (`bridge_for`, `robot_shot`) |
| `skill_api.py`, `lowlevel/`, `seat/` | the low level: the skill contract, the evaluator, the reference and boundary implementations, the toolkit |
| `screen/measure_stroke.py`, `screen/diag_y.py` | step-0 measurements and the rest's sway diagnosis (not in the simulator) |

Run: `PYTHON=python3.12 tools/check billiards_g1` (stages 1-6; stage 6 needs local Docker). Measurements:
`python3 sports/billiards_g1/screen/measure_stroke.py --caps` (see its `--help`).

Known limits: the robot rarely pots on the break and plays slower than a human (1.75 m/s); about a fifth of the table's
(position, direction) pairs cannot be played by either bridge, so players must choose other shots; each stroke costs
about 1.5 s of computation (not on the players' clocks); MuJoCo's default friction 1.0 made the rest's head stick and
jump (fixed with real values; a note for other implements).
