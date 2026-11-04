# beachvolleyball: 2 v 2 beach volleyball by Unitree G1 humanoids

A real-time sport on the v0.2 framework. Two Unitree G1s a side of the robot library (`bodies/unitree_g1`: Unitree's
motor curves and limits), each driven only through the library's joint-group arbiter with FALCON's released policy
walking its legs, on an 8.4 x 4.2 m court with a 1.56 m net and the official ball (0.27 kg). The official court is
16 x 8 m (net 2.43 m for men, 2.24 m for women, ball 260-280 g); receiving sets our court's size (D7): a G1 serves
legally on courts up to 16 x 8 m and attacks over 2.43 m, but under the official service rule (no apex minimum)
the upper-bound receivers receive 56 of 100 legal services on 0.7 x 12 x 6 m and 44 on 0.8 (task 27's bench): the
court is 0.7 x 12 x 6 = 8.4 x 4.2 m since revision 18. The net is scaled by standing reach, as basketball3x3's ring (D7): 2.24 m x 1.53 m (a G1) / 2.2-2.3 m
(a player) = 1.49-1.56 m, the top taken; a standing G1 reaches about its top, a jumping one (the low level) about
1.8-1.9 m by published estimates (no measured G1 vertical jump is public). The ball
(with drag, in the match's wind) meets palms and bodies (of their effective mass at the contact: 0.34-0.66 kg for a
palm in a stroke, 5-12 kg with a wrist on its stop; the robot gets the opposite impulse) and the net by an impulse law
outside MuJoCo (`impact.py`), and rests on the server's palm until it leaves it (`world.py` carry: the toss). The
scene is an outdoor centre court by the sea (`scenery.py`; an indoor arena for robustness tests). A seat sees its
robots' head cameras, the sideline camera (10 m off the court, 7.5 m up) and the end camera behind its half's end line
(5.5 m back, 7 m up, looking down the court: the ball's sideways position and the wind's drift), all fixed cameras'
poses and intrinsics in `/spec` (`cameras`, `end_cameras`); nothing of the venue hides the court from it (a sampled
line-of-sight test: only the net, seen through, in front of the far half). The images reach the seat 6 control steps
after they are taken (`[observation] latency_steps`, measured in live duels).

**Rules** (FIVB Official Beach Volleyball Rules 2025-2028, with the deviations D1-D13 of `sport.toml`). Three hits a
side, no double contact, no blocking the service, no reaching over before the opponent's attack hit, net touch, the
crossing space, in and out, the 5 s service from the service zone (one service a point: a fault loses it), the service
order; a service is legal as in the official rule (over the net inside the antennae, in the court: no apex minimum, no
service line; D12 a note). One set to 15 (2
ahead), sides switched every 5 points, at 16-all the next point wins (at most 17:16); a rally lasts at most 15 s
from the whistle (D6); after each rally a 25 s debrief (D13). Real time at slowdown 10. Falls (D11, the G1 fall rule:
the pelvis below 0.45 m, the trunk tilted over 60°, or over 82 N on the parts other than the feet over 0.1 s): no
fault; a robot not up within 3 s is stood up where it lies. Single: you command both robots against a scripted pair (levels
1-3, peers: sport.toml `peer_text`; level 4 the BOSS, non-peer: `boss_text`). Duel: two coaches. Team: one seat per robot with a team channel.

**Two modes** (skill API `hit`, `skill_api.py`). High (Agent as Athlete): `move`, `hit`, `toss`; the platform walks
the robot (`navigate.py`) and swings the arms (`plan.py`: previewed on a copy of its robot, then sent as one arm plan,
open loop, starting 0.2 s after the order: its walk_plan's k0; above 5 m/s a stroke of its library, `strokes.py`: the
fit study's strokes, optimised and mapped in the match's physics by `strokefit.py`; a still palm a block, the arm
straight and the wrist's yaw on its stop; the toss an arm plan that lifts the ball off the palm, previewed and aimed). Low (Agent as Robotics Engineer, open
robot control since 2026-10-18: `[modes.low] official = "open"`): the players' robots run on the robot library's
`OpenArbiter` (the platform's gains by default; a command's own `kp` / `kd` within the `[lowlevel]` caps and feed-forward
`tau`: option B, 10-22; the scripted pair's robots on the same interface) with FALCON on the legs only (`falcon_legs`), an
optional walking service;
the player's program sends `joints` (all 29 targets, or the 17 of waist and arms; `walk`), the arbiter's `walk`,
`plan` and `walk_plan` (walking rows `v`; a goal is refused); no `release` (revision 32); no skill is given (no `hit`, no kick, no
walking to a goal, no toss: the server's arm tosses the ball off its palm). FALCON is an optional service: its command clipped to the G1's joystick range, its use recorded
(`final.json` `walker_usage`), not scored. Toolkit (`seat/toolkit.toml`): the robot model, the robot library's
code, FALCON (of the walking policies only its files), the IK library, robot-only physics (`seat/lib/robot_sim.py`)
and the practice service's client (`seat/lib/practice.py`; the practice worlds, D1, run next to the simulator, not in
the seat: a ball launcher (opponent `none`: the other side's robots off the field, not built), the practice partner (`practice_player`, below) or, in format duel, both sides
(`self`); never the scripted pairs). The practice sandbox and the practice service hold the public files only:
`plan.py`, `navigate.py`, `tactics.py` and `b9.py` are private (`[package]`). A `hit` of the player's own is an
optional diagnostic, evaluated after the match on hidden requests and with our reference strategy (`lowlevel/`, not
scored). The oracle is `OpenReference` (it walks by its own navigation copy and hits by our reference skill). B9
(`b9.py`): the upper-bound receivers against legal services (the scripted pair at its best on the platform's runner:
each block chosen, aimed and corrected until 0.15 s before the contact by previews of the robot's own solo world, the
waist turning the leaning trunk upright, an active block; 56 of 100 legal services received on 8.4 x 4.2, the
official rule).

| File | Part of contract ② | What it is |
|---|---|---|
| `sport.toml` | declarations | rule book and deviations, formats, the two modes, the low level's seat, observation whitelist, constants, tiebreaks, exploits, players, tasks |
| `robot.py` | world | the G1 for this sport: the library's G1 plus the palms (boxes and sites), contact bits, the head camera's tilt; `/spec robot`; writes `seat/g1_robot_only.xml` |
| `world.py` | world | four G1s and their arbiters in MuJoCo (1 ms; the low level's players on OpenArbiter), the high level's rows to the arbiter, the ball's events; without looks: the skill diagnostic's one-robot world (`lowlevel/practice_world.py`) |
| `navigate.py` | world (high) | walking to a goal: the high level's move and the scripted pair's (the same module in every G1 sport; private) |
| `waiting.py` | world | commands waiting for their control step (k0; the same module in every G1 sport) |
| `court.py`, `impact.py`, `aero.py`, `wind.py` | world | the court and the ball's flight and contacts; the impulse law, drag, wind (copies of kit's) |
| `referee.py` | referee | a rally's rules, one function each; the falls rule |
| `plan.py` | actions (high) | the arm chain's kinematics and IK; move / hit / toss lowered to walk_plans (the swing, stroke or block previewed; private) |
| `strokes.py`, `strokes.npz`, `strokefit.py`, `strokes_opt.json`, `serves.json` | actions (high) | the stroke library (rows, contacts measured on the arbiter and under open control), its regeneration (optimisation, map) and the scripted server's recipes (private) |
| `skill_api.py` | modes | the hit contract (request, measurement, tolerances) |
| `plugin.py` | all four | the match (rallies, score, service order, falls, the high level's snapshot / prepare / lower), observation, cameras, action layers |
| `runner/` | world (platform) | the platform's running policy for the G1's legs (`runner.py`, numpy; `README.md`: its training and numbers): a walker the world gives only to the platform's robots (`world.py` `World.give`; `scripted.py` `LEVELS` legs: every level's and the BOSS's, the server on FALCON's legs only while it serves: the runner sways as it stands), with the navigator's calibrated model of it (`navcal.py`); private |
| `tactics.py`, `scripted.py`, `peer.py`, `boss.py` | world (single) | the players' helpers (flight, launch, palm, stance, block, stroke choice); the scripted pairs L1-L3 (peers: `peer.py` their sight, fitted by `fit_eyes.py`) and the BOSS (level 4, non-peer), planned off the world thread (all private) |
| `scenery.py`, `scene/` | world (looks) | the venue's looks (nothing collides) |
| `seat/` | modes | the toolkit manifest, the robot model, robot-only physics, the practice service's client |
| `lowlevel/` | modes | the evaluator hooks, the reference and boundary skills, the API test's cases |
| `builtin_players.py` | built-in players | `Reference` (camera-only; carries copies of plan.py, navigate.py and tactics.py; at the low level the same play through the arbiter's commands, walking by its own navigation copy, or an evaluated hit), `OpenReference` (the low level's oracle: its hits by our reference skill in its own process), `Random` |
| `practice_player/` | practice | the practice partner (`[devworld.practice_player]`, the black-box practice player): a low-level player of its own in its own container (`partner.py` tactics, `partner_eyes.py` the ball in its tiles and its flight fit, `partner_body.py` its arm kinematics, toss and swings, `partner_strokes.json` its swings measured in the physics); imports none of the private files; never in the sim, the seat or the practice tree |
| `screen/` | screening | `hooks.py` (step 4's variants), `practice_player_hooks.py` (the practice partner's strength check), `practice_player_tables.py` + `practice_player_recipes.json` (the partner's swings measured offline into `practice_player/partner_strokes.json`) |
| `b9.py`, `grade.py`, `tests/`, `golden/` | | B9; reward fields; one test per exploit and B9; golden replays |

Run everything: `PYTHON=python3.12 tools/check beachvolleyball` (MuJoCo 3.3.7, as the simulator image).
