# baseball: robot baseball by Unitree G1 humanoids

Five a side of the robot library's Unitree G1 (`bodies/unitree_g1`: real joint, speed and motor limits through the
library's servo, self-collision on; the players' robots walk on FALCON, the scripted team's on the platform's
runner) play baseball on Little League's diamond (bases 18.29 m, the fence 61 m; the
pitcher 6.5 m, by the pitch's flight time): the fielding side's pitcher, catcher, first baseman, shortstop and centre fielder (youth
gloves, a Dex3-1 throwing hand) against the batting side's lineup b1-b5 (the batter with a youth bat; the runners on
the bases are robots). Little League Majors rules over MLB's Official Baseball Rules 2026 (`rules.py`), the deviations
D1-D12 of `sport.toml`: two innings, a half-inning over at 3 outs, 5 runs, 32 pitches or 745 s of match time, up to 2 extra
innings each half begun with a runner on 2nd (Little League), then hits, then a lot. Revision `baseball-g1-4` (2026-10-22): the players' gains within the caps and feed-forward
torques, FALCON the players' walker, the batter, the pitcher and the catcher placed with their legs held, the catcher
crouched and forward, the support-based fall, the half-inning's time limit, slowdown 5, a power meter; `baseball-g1-3`
is the 5-a-side game (nine robot slots: five defence robots, four offence slots, the slots
not in the game parked); `baseball-g1-2` made the low level (the Engineer track) open robot control (a player's robots
on the library's OpenArbiter, AGILE an optional walking service, no skill); `baseball-g1-1` replaced the kinematic
swing rig.

| File | Part | What it is |
|---|---|---|
| `sport.toml` | declarations | rules and deviations, formats, modes, timing, observation, spec, tiebreaks, exploits, players |
| `plugin.py` | contract | `SPORT`: the action layers (high: `skills.py`; low: `lowcmd.py`, open robot control), the scene, the players |
| `match.py` | world, referee | the stages of a pitch, the robots' slots and placing, the rules engine's decisions acted on, the reviews between half-innings, observation, cameras, `apply` |
| `field.py` | world | the field's geometry (scaled diamond, plate, zone, boxes, fence, backstop, the infield, the play area; where fielders may stand: D11) |
| `robots.py`, `scene.py`, `scenery.py` | world | the nine G1 slots with the bat, gloves and hands; the MJCF and its contact bits; the park's looks (visual only) |
| `world.py`, `g1team.py` | world | MuJoCo stepping (1 ms physics, 10 ms control), the arbiters (a low-level player's: OpenArbiter), parked slots, the bat's slot, falls |
| `ball.py`, `hands.py` | world | the ball's flight and the bat's impulse; the gloves' catches and holds, the transfer to the throwing hand, its releases |
| `walkplan.py`, `navigate.py`, `waiting.py` | world | walk_plan, goal navigation and k0 queueing (the same in every G1 sport) |
| `referee.py`, `rules.py` | referee | the umpire: the world's physics as the rules engine's events (the pitch, the batted ball, the runners' bases, force, tag, contact, out of play, time); the rules engine (pure Python): counts, outs, runners, runs, the game |
| `skills.py`, `lowcmd.py`, `avoid.py` | actions | the high level's skills and their lowering; the low level's commands; walking around the other robots |
| `batting.py`, `throwing.py`, `fielding.py` | actions | the platform's swing, throws (the pitcher's and a fielder's, from the set position; the quick throw after fielding, `throwing.quick_throw`: the glove quick sling, aimed closed-loop, in the air or on one hop) and fielding moves (reach, crouch and scoop; calibrated tables) |
| `calibrate.py`, `poses.py` | developer tools | the CMA-ES calibrations in the world (`swings.json`, `throws.json`, `throws_fielder.json`; the quick throw's releases and the turf's hop, `throws_quick.json`; the open reference's tables, `lowlevel/reference/tables.json.gz`); the ready, set and crouch poses |
| `scripted.py`, `tactics.py` | official opponent | the single format's opponent (`scripted.make`): levels 1-3 peers (`PeerTeam`: the camera reference's sight, your interface; D13), level 4 the BOSS (`Boss`: privileged; D14); their tactics; `screen/opponents.py` (strength, integrity, power, videos), `screen/fit_sight.py` (the sight's fit) |
| `b9.py` | B9 | the upper-bound pitcher and batter (robot and mode rule 2); the match's pitch scatter (D9) |
| `skill_api.py` | contracts | the skills' contracts (`[modes.high]`; the low level implements `pitch` and `swing`) |
| `builtin_players.py`, `reference_check.py` | players | the camera-only reference (and the low level's oracle, `OpenReference`: its decisions as raw commands) and a random check player; tools/check stage 5's reference check (the reference with the cameras or the ball's true position) |
| `lowlevel/`, `seat/` | low level | the skill evaluator (an optional diagnostic) and its world (`practice_world.py`, simulator side), the reference and boundary skills, the hidden and public cases; the low seat's toolkit: the role models, robot-only physics (`seat/lib/robot_sim.py`), the manifest |
| `screen/` | step 4 | the model-free screening: the variants (`hooks.py`), their matches, results for `tools/screen/gates.py`, skill necessity |
| `grade.py` | reward fields | `evaluate(final)` |
| `tests/` | tests | the exploits, B9, the scatter, the glove (D7), stations and contact (D11, D12), the umpire's events, the slots; `rules.py` |

Known limitations ([docs/screening/baseball.md](../../docs/screening/baseball.md) §1, §6): fielding does not pass
the skill-necessity gate (fielders at their stations catch line drives passively), and capabilities a2, a4 and b2 are
not kept (0/3, 1/3, 0/3 levels).
Stage 5's camera evidence is a registered model win (GPT-6.1 Sol, L1 3:1); the camera reference itself wins L1 2/5.
