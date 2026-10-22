# baseball: robot baseball by Unitree G1 humanoids

Five of the robot library's Unitree G1 (`bodies/unitree_g1`: real joint, speed and motor limits through the library's
servo, self-collision on, AGILE walking) play baseball on a diamond scaled to the robot: the fielding side's pitcher
and three fielders (youth gloves, a Dex3-1 throwing hand) against the batting side's batter (a youth bat). MLB
Official Baseball Rules 2026 with the deviations D1-D12 of `sport.toml`; the innings rules (one inning, extra innings with
runners on first and second, 4 runs a half-inning) are PR #56's of robot_coding_bench; level after three extra innings,
more hits and then a lot decide.
Revision `baseball-g1-1` replaces the kinematic swing rig (`baseball-wallclock-3`, `duel-2`); its recordings no longer
replay. Revision `baseball-g1-2` makes the low level (the Engineer track) open robot control: a low-level player's
robots are on the library's OpenArbiter (every joint the player's at the platform's fixed gains, AGILE an optional
walking service, no skill: no pitch, swing, throw or reach); the high level is unchanged.

| File | Part | What it is |
|---|---|---|
| `sport.toml` | declarations | rules and deviations, formats, modes, timing, observation, spec, tiebreaks, exploits, players |
| `plugin.py` | contract | `SPORT`: the action layers (high: `skills.py`; low: `lowcmd.py`, open robot control), the scene, the players |
| `match.py` | world, referee | the stages of a pitch, the reviews between half-innings, observation, cameras, `apply` |
| `field.py` | world | the field's geometry (scaled diamond, plate, zone, boxes, fence; where fielders may stand: D11) |
| `robots.py`, `scene.py`, `scenery.py` | world | the five G1s with the bat, gloves and hands; the MJCF and its contact bits; the park's looks (visual only) |
| `world.py`, `g1team.py` | world | MuJoCo stepping (1 ms physics, 10 ms control), the arbiters (a low-level player's: OpenArbiter), falls |
| `ball.py`, `hands.py` | world | the ball's flight and the bat's impulse; the gloves' catches and holds, the transfer to the throwing hand, its releases |
| `walkplan.py`, `navigate.py`, `waiting.py` | world | walk_plan, goal navigation and k0 queueing (the same in every G1 sport) |
| `referee.py`, `innings.py` | referee | one pitch and its play, one rule per method (contact: D12); the count, outs, ghost runners, runs |
| `skills.py`, `lowcmd.py`, `avoid.py` | actions | the high level's skills and their lowering; the low level's commands; walking around the other robots |
| `batting.py`, `throwing.py`, `fielding.py` | actions | the platform's swing, throws (the pitcher's and a fielder's, from the set position) and fielding moves (reach, crouch and scoop; calibrated tables) |
| `calibrate.py`, `poses.py` | developer tools | the CMA-ES calibrations in the world (`swings.json`, `throws.json`, `throws_fielder.json`; the open reference's tables, `lowlevel/reference/tables.json.gz`); the ready, set and crouch poses |
| `scripted.py`, `tactics.py` | scripted team | the single format's opponent (levels 1-3) on the true state |
| `b9.py` | B9 | the upper-bound pitcher and batter (robot and mode rule 2); the match's pitch scatter (D9) |
| `skill_api.py` | contracts | the skills' contracts (`[modes.high]`; the low level implements `pitch` and `swing`) |
| `builtin_players.py`, `reference_check.py` | players | the camera-only reference (and the low level's oracle, `OpenReference`: its decisions as raw commands) and a random check player; tools/check stage 5's reference check (the reference with the cameras or the ball's true position) |
| `lowlevel/`, `seat/` | low level | the skill evaluator (an optional diagnostic) and its world (`practice_world.py`, simulator side), the reference and boundary skills, the hidden and public cases; the low seat's toolkit: the role models, robot-only physics (`seat/lib/robot_sim.py`), the manifest |
| `screen/` | step 4 | the model-free screening: the variants (`hooks.py`), their matches, results for `tools/screen/gates.py`, skill necessity |
| `grade.py` | reward fields | `evaluate(final)` |
| `tests/` | tests | the exploits, B9, the scatter, the glove (D7), stations and contact (D11, D12), `innings.py` |

Known limitations ([docs/screening/baseball.md](../../docs/screening/baseball.md) §1, §6): fielding does not pass
the skill-necessity gate (fielders at their stations catch line drives passively), and capabilities a2, a4 and b2 are
not kept (0/3, 1/3, 0/3 levels).
Stage 5's camera evidence is a registered model win (GPT-6.1 Sol, L1 3:1); the camera reference itself wins L1 2/5.
