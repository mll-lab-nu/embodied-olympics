# beachvolleyball: 2 v 2 beach volleyball by Unitree G1 humanoids

A real-time sport on the v0.2 framework. Two Unitree G1s a side of the robot library (`bodies/unitree_g1`: Unitree's
motor curves and limits), each driven only through the library's joint-group arbiter (no walking policy is given to the
players: their legs are theirs; the platform's robots run on the platform's own running policy), on an 8.4 x 4.2 m court with a 1.56 m net and the official ball (0.27 kg). The official court is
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
robots' head cameras only (424 x 240, as on the real G1; `[observation]`, `/spec`). The images reach the seat 2 control
steps (20 ms) after they are taken (`[observation] latency_steps`).

**Rules** (FIVB Official Beach Volleyball Rules 2025-2028, with the deviations D1-D14 of `sport.toml`). Three hits a
side, no double contact, no blocking the service, no reaching over before the opponent's attack hit, net touch, the
crossing space, in and out, the 5 s service from the service zone (one service a point: a fault loses it), the service
order; a service is legal as in the official rule (over the net inside the antennae, in the court: no apex minimum, no
service line; D12 a note). One set to 15 (2
ahead), sides switched every 5 points, at 16-all the next point wins (at most 17:16); a rally lasts at most 15 s
from the whistle (D6); after each rally a 25 s debrief (D13). Real time (slowdown 1). Falls (D11, the G1 fall rule:
the pelvis below 0.45 m, the trunk tilted over 60°, or over 82 N on the parts other than the feet over 0.1 s): no
fault; a robot not up within 3 s is stood up where it lies. Match: you command both robots against a scripted pair (levels
1-3, sport.toml `peer_text`: levels 1 and 2 peers, level 3 non-peer; three official levels since revision 35). Duel: two coaches. Team: one seat per robot with a team channel.

**Two modes** (skill API `hit`, `skill_api.py`). The release has only the low-level (Engineer) tasks; the high level
stays in the code (the goldens replay it) and no task of it is generated. High (Agent as Athlete): `move`, `hit`, `toss`; the platform walks
the robot (`navigate.py`) and swings the arms (`plan.py`: previewed on a copy of its robot, then sent as one arm plan,
open loop, starting 0.2 s after the order: its walk_plan's k0; above 5 m/s a stroke of its library, `strokes.py`: the
fit study's strokes, optimised and mapped in the match's physics by `strokefit.py`; a still palm a block, the arm
straight and the wrist's yaw on its stop; the toss an arm plan that lifts the ball off the palm, previewed and aimed). Low (Agent as Robotics Engineer, open
robot control since 2026-10-18: `[modes.low] official = "open"`): the players' robots run on the robot library's
`OpenArbiter` (the platform's gains by default; a command's own `kp` / `kd` within the `[lowlevel]` caps and feed-forward
`tau`: option B, 10-22; the scripted pair's robots on the same interface). No walking policy is given (v0.1 1.6,
`[seat.low] policies = []`): the legs are the player's from every placement. The player's program sends `joints` (all 29
targets, or the 17 of waist and arms) and the arbiter's `plan`; `walk`, `walk_plan` and `release` are refused; no skill
is given (no `hit`, no kick, no walking to a goal, no toss: the server's arm tosses the ball off its palm). Toolkit
(`seat/toolkit.toml`): the robot model, the robot library's code, the IK library, robot-only physics (`seat/lib/robot_sim.py`)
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
| `world.py` | world | four G1s and their arbiters in MuJoCo (2 ms; the low level's players on OpenArbiter), the high level's rows to the arbiter, the ball's events; without looks: the skill diagnostic's one-robot world (`lowlevel/practice_world.py`) |
| `navigate.py` | world (high) | walking to a goal: the high level's move and the scripted pair's (the same module in every G1 sport; private) |
| `waiting.py` | world | commands waiting for their control step (k0; the same module in every G1 sport) |
| `court.py`, `impact.py`, `aero.py`, `wind.py` | world | the court and the ball's flight and contacts; the impulse law, drag, wind (copies of kit's) |
| `referee.py` | referee | a rally's rules, one function each; the falls rule |
| `plan.py` | actions (high) | the arm chain's kinematics and IK; move / hit / toss lowered to walk_plans (the swing, stroke or block previewed; private) |
| `strokes.py`, `strokes.npz`, `strokefit.py`, `strokes_opt.json`, `serves.json` | actions (high) | the stroke library (rows, contacts measured on the arbiter and under open control), its regeneration (optimisation, map) and the scripted server's recipes (private) |
| `skill_api.py` | modes | the hit contract (request, measurement, tolerances) |
| `plugin.py` | all four | the match (rallies, score, service order, falls, the high level's snapshot / prepare / lower), observation, cameras, action layers |
| `runner/` | world (platform) | the platform's running policy for the G1's legs (`runner.py`, numpy; `README.md`: its training and numbers): a walker the world gives only to the platform's robots (`world.py` `World.give`; `scripted.py` `LEVELS` legs: every level's, the server on FALCON's legs only while it serves: the runner sways as it stands), with the navigator's calibrated model of it (`navcal.py`); private |
| `tactics.py`, `scripted.py`, `peer.py`, `privileged.py` | world (single) | the players' helpers (flight, launch, palm, stance, block, stroke choice); the scripted pairs L1 and L2 (peers: `peer.py` their sight, fitted by `fit_eyes.py`) and L3 (`privileged.py`, non-peer; level 4 up to revision 34), planned off the world thread (all private) |
| `scenery.py`, `scene/` | world (looks) | the venue's looks (nothing collides) |
| `seat/` | modes | the toolkit manifest, the robot model, robot-only physics, the practice service's client |
| `lowlevel/` | modes | the evaluator hooks, the reference and boundary skills, the API test's cases |
| `builtin_players.py` | built-in players | `Reference` (camera-only; carries copies of plan.py, navigate.py and tactics.py; at the low level the same play through the arbiter's commands, walking by its own navigation copy, or an evaluated hit), `OpenReference` (the low level's oracle: its hits by our reference skill in its own process), `Random` |
| `practice_player/` | practice | the practice partner (`[devworld.practice_player]`, the black-box practice player): a low-level player of its own in its own container (`partner.py` tactics, `partner_eyes.py` the ball in its tiles and its flight fit, `partner_body.py` its arm kinematics, toss and swings, `partner_strokes.json` its swings measured in the physics); imports none of the private files; never in the seat or the practice tree; in the sim only for the retest-only level 21 (`platform_levels`, below) |
| `screen/` | screening | `hooks.py` (step 4's variants), `practice_player_hooks.py` (the practice partner's strength check), `practice_player_tables.py` + `practice_player_recipes.json` (the partner's swings measured offline into `practice_player/partner_strokes.json`) |
| `b9.py`, `grade.py`, `tests/`, `golden/` | | B9; reward fields; one test per exploit and B9; golden replays |

Run everything: `PYTHON=python3.12 tools/check beachvolleyball` (MuJoCo 3.3.7, as the simulator image).

## Revision history (moved from sport.toml, BLACKBOX 11-04)

sport.toml is in every seat's practice tree; this file is not.

    bump on any change that alters play (4: the robot library's G1, FALCON, the arbiter;
    5: the indoor arena the players see, the deadlines in the instruction, L1 a warm-up;
    6 (2026-10-18, open robot control, the user's decision; low tasks only): the low
    level's players' robots on OpenArbiter at the platform's fixed gains with FALCON on
    the legs only (an optional walking service), the joints action, no kick, the
    walker's use recorded; the practice world in the practice service, not the seat;
    7 (2026-10-21, the Engineer release; low tasks only): no walk_plan goal at the
    low level (the world's navigation is the high level's), the practice launcher
    without serve, plan.py / navigate.py / tactics.py / b9.py private (no platform
    skill or players' helper in the seat or its practice sandbox), only FALCON's
    policy files in the seat, no skill in the loop (the high level unchanged);
    8 (2026-10-21, both levels): the impulse law of a palm or body part of its
    effective mass (the robot gets the opposite impulse), the ball resting on the
    server's palm until it leaves it (the low level has no toss; the high level's
    toss an arm plan), the players' palm speeds for the finite mass; a 12 x 6 m
    court with the 2.24 m net and the official ball (D7, D12); the outdoor centre
    court the default scene, the sideline camera raised;
    9 (2026-10-22, both levels): the planner's stroke library (strokes.py: the fit
    study's strokes, measured on the arbiter and under open control) for hits faster
    than 5 m/s, a still palm a block (the arm straight, the wrist's yaw on its
    stop), the toss previewed and aimed (dx, dy, up to 1.6 m), the scripted pair's
    services (the right palm's toss, then that arm's stroke: serves.json), blocks and
    attacks; the oracle's skill the same);
    10 (2026-10-22, both levels): the two-hand service (the ball on the server's
    left palm, /spec server; the left arm tosses, the right arm strikes: the
    scripted pair's and the oracle's recipes, servefit.py), blocks aimed at the
    palm's heel (its effective mass the least sensitive to where the ball meets it);
    11 (2026-10-22, both levels): the end camera behind each half (its tile, /spec
    end_cameras) and the camera latency (6 control steps); the practice partner
    (practice opponents none / practice_player / self; its serve with the left arm); the
    platform's running policy for its own robots (World.give; the scripted pair off,
    the upper-bound receivers of b9.py on), the upper bound's block (b9.py BEST);
    12 (2026-10-22, both levels): the official service rule (no apex minimum, no
    service line; D12 a note); open control with the agent's gains within the caps
    and feed-forward torques (option B), the scripted pair on the same interface
    and planned off the world thread (its plays lead_steps on), the peer levels
    L1-L3 (fitted sight, the runner), level 4;
    13 (2026-10-22, low level): the two-hand services refitted on open control for
    the official rule (servefit.py: safe, short and deep families, rehearsed in the
    wind and from the server's stance 1.5 s after the whistle); the levels,
    level 4 and the reference serve then, facing as they stand (L1 safe, L2 and L3
    mixed, level 4 at the receivers' weak spots, the reference its most robust);
    14 (2026-10-23, the user's decision, option 1): one set to 15 capped at 16-all
    (at most 17:16), one service a point (D10 a note: a fault loses the point), the
    rally cap 15 s (D6), the debrief 25 s (D13), slowdown 10;
    15 (2026-10-23, the user's decision): the net 1.56 m (D7: scaled by standing
    reach, as basketball3x3's ring), the antennae 0.8 m above it; the G1 fall
    rule of every G1 sport (D11: pelvis below 0.45 m, trunk tilt over 60 deg, or
    over 82 N on the parts other than the feet over 0.1 s); stage 5 checks the
    Engineer track's references (low level; the Athlete track is not released)
    16 (2026-10-29, the user's decision): the players' cameras as the real G1's:
    only the head cameras, the D435i's colour camera (640 x 360, 42.5 deg) at the
    URDF's place on the trunk, fixed, mounted level (rev 23: 30 deg up); no sideline or end camera
    17 (2026-10-31, main 950bf8e6b, 404505390): the robot library's vendor
    armature (bodies/realism.py), no walking-command rate limit; no gain caps
    (#417: any kp / kd >= 0, clipped at the simulator's stability bound), the
    waist and arms' default gains Unitree's walking-deployment ones; the practice
    partner renamed practice_player; practice opponent none: your two robots only
    18 (2026-10-31, task 27's bench): the court 0.7 x the 12 x 6 m one (8.4 x 4.2 m,
    D7), every spot of the rules and of the levels scaled with it; the levels graded
    by sight (L2's noise 2 -> 1 x the camera reference's, L3's 1 -> 0.25); the
    upper bound's (b9 BEST) receive the active block;
    20 (2026-11-01): the coin toss decides who serves first in the duel and the team
    too (FIVB 7.1, as the match format; first_toss): the first order decided them
    (the fairness check: the first side 0 of 40 between two references);
    19 (2026-10-31, the user's decision): the service in turns, two points a side
    (D14: serves_per_turn), whoever wins the rallies; no walking policy for the
    Engineer seat ([seat.low] policies = [], v0.1 1.6); L1-L3 and level 4 a
    platform seat (v0.1 1.4: they see the world L steps late, their commands go
    through the players' interface); L3 and level 4 receive staggered
    21 (2026-11-01, task 30's exploit tests): three referee rules: a hit longer than
    0.2 s is a catch (FIVB 9.2.2; normal play's longest hit 0.112 s in 320 matches);
    touching an opponent robot in the opponent's space (11.4.1), or standing in the
    opponent's court within 1 m of the ball at its hit (11.2), is a fault (1 m and
    "from the service whistle on" are ours); a block of the service by any body part
    (14.5, 14.1.1)
    22 (2026-11-01, the user's decision, task 30 item 8): the robots' physics step
    2 ms (5 a control step; [timing] physics_dt_s, robot.py), MuJoCo's elliptic
    friction cones (the pyramidal cone's resistance to a foot turning changes with
    the step, the elliptic's barely: the baseball 2 ms study); the ball keeps its
    own 1 ms steps (world.py BALL_DT); (2026-11-02, task 30: real time on the CPU,
    the user's leave to lower the images' quality) the head cameras' images 424 x 240,
    one of the D435i's colour modes, the field of view the same, in place of 640 x 360
    23 (2026-11-02, the user's decision, task 30): the head cameras tilted 30 deg up
    (robot.py HEAD_PITCH): mounted level, the receivers saw the ball in 40 % of the
    frames from the toss to the net and 1 % of the serves in >= 90 % of them; 30 deg
    up: 90 % and 91 % (69 serves, task 30's camera-pitch measurement)
    24 (2026-11-02, the user's decision, task 41): L1-L3 see and receive alike
    (scripted.LEVELS: eyes 0.25 each, the same receive), graded only by reaction
    (0.25, 0.20, 0.15 s), touches, aim and services
    25 (2026-11-02, the coordinator's decision, task 41 / 42): the levels'
    and level 4's receive of a service by task 42's policy (receiver/: from
    the toss to the first touch; scripted.py policy_play), the planner after it;
    the open reference's too, its own copy (lowlevel/reference/receiver.*), from
    the service's hit (its head cameras keep the ball in view until then)
    26 (2026-11-02, task 42): the receiver policy's weights c5 (receiver/receiver_g1.npz)
    27 (2026-11-03, task 42): once a plan of the receiving policy is refused (at x1 a late reply's
    plan and the next one 10 ms apart), its next rows go on from the arms' targets (scripted.py)
    28 (2026-11-03, the coordinator's decision, task 41 / 42): after our receive the
    partner is played by task 42's second touch policy (receiver/second_g1.npz;
    scripted.py second_play) from RX_SPOT until 0.3 s after its touch, L2, L3 and
    level 4 also after a rally's first touch; the levels graded by the ball they give
    it (second_react, second_err: L1 0.1 m, L2 0.05 m off, L3 and level 4 exact; 31: L1 0.05 m;
    33: L1 0.07 m);
    the open reference its own copy (lowlevel/reference/second.npz) on its camera
    29 (2026-11-03, task 50's finding, the coordinator's decision): the palms'
    contact bits in the XML (robot.add_palms): set only after compiling
    they were out of MuJoCo's collision trees and went through the sand,
    the net and the other robots (only their self-collision pairs held)
    30 (2026-11-03, standard C4 layer 2, tasks 50 / 51): the Engineer seat's GPU kit has the
    court twin (court_gpu.py: the four robots, the net, the sand, the referee) and the ball
    twin (ball_gpu.py, ball_shots.py); toolkit 4.1.0; the match unchanged (the twins
    made from revision 29's palms)
    31 (2026-11-03, task 41, the coordinator's decision of 16:0x): the second touch's
    level errors L1 0.1 -> 0.05 m (at x1 on g4, seeds 1-10, 0.1 m lost 59 % of the
    legal services directly, 0.05 m 31 %); L2 kept at 0.05 m (0.03 m would put the truth reference
    further below winning half its matches against L2: 23 of 120)
    32 (2026-11-03, the user's decision of 18:4x): the low level's release command
    out (no other sport on main has it; no reference, level or practice player used it):
    a release is refused as an unknown type; the matches of the builtin programs unchanged
    33 (2026-11-04, the coordinator's decisions of 11-04, task 30): L1's second touch
    error 0.05 -> 0.07 m (tools/check stage 5 wants the truth reference to win most of
    its matches against L1 and fewer against each higher level: on the public seeds
    1-20 it won 7 of 20 against L1, 8 against L2, 3 against L3; with 0.07 m 13 of 20.
    Points are decided at the service's receive: the truth reference made at most one
    touch on 81 % of L1's services, L1 on 56 % of the reference's; L1's slower rally
    reaction, a safer aim, its services at a receiver or lower left it at 7-8 of 20;
    0.1 m won 17, a second touch 0.2 s later 11); the preparation 2 h -> 1 h
    (start_timeout_s, prepare_timeout_s 3600, the tasks' agent_timeout_s 5400: the GPU
    agent matches of 11-04 with 1, 2 and 4 h scored 5, 5 and 4);
    34 (2026-11-05, the platform review): the preparation 1 h -> 2 h, the platform's rule for every
    humanoid Engineer sport (start_timeout_s, prepare_timeout_s 7200); the tasks'
    agent_timeout_s 10400 = preparation + worst match + 1800 s, rounded up; the texts a
    seat reads made true to the code: a missing review is recorded and never loses (D13),
    the scripted pair runs on the platform's running policy, the low level's limits are
    the joints and motors (/spec walking_note), either palm may strike the service, the
    whole net is judged, gains drop at a stand-up, the opponents' sight 2 steps late)
    35 (2026-11-06, the unified level rule, the user's decision of 11-06): exactly three
    official levels L1 < L2 < L3, no warm-up level, the strongest named L3: the former
    level 4 (non-peer, privileged.py; it reads the true ball and wind, your robots' true
    state and your commands in force) is L3, the peer level 3 of revisions 18-34 is L2,
    the peer level 2 of then is dropped (it did not beat L1 head to head: the
    calibration below); L1 unchanged. Each level keeps its random streams
    (scripted.KEYS), so L1, L2 and L3 play exactly as levels 1, 3 and 4 of revision 34; sport.toml loses the separate level-4 key and
    text (peer_text covers the three levels, asymmetry BP1 levels 1-2, BP2 level 3);
    levels.py (two scripted pairs head to head) plays again under core 0.5.x

## Levels and their calibration (revision 35)

The match format has three official levels (the unified level rule, 11-06): L1 and L2 are peers (they see the ball
as the camera reference does), L3 is privileged (the true state and your commands in force). The practice player
is a separate, non-official program (the retest-only level 21), never a level.

Revision 34 had the peer levels 1-3 and level 4 outside the official set. Revision 35 keeps the strongest (level 4,
now L3) and drops one peer level, chosen by the ladder below (11-06, revision 34's programs, which revision 35
plays unchanged; an HPC cluster and a workstation, in process at the Engineer tasks' action level; Wilson 95 % intervals):

Head to head (`levels.py MINE THEIRS SEED... --low`: two scripted pairs, the first one on side A serving first; each
pair plays each side on every seed; seeds 9401-9430):

| Pair (revision 34 numbers) | Games | Higher level wins | Rate [95 %] | Points |
|---|---|---|---|---|
| level 2 v level 1 | 60 | 36 | 0.60 [0.47, 0.71] | 856 : 798 |
| level 3 v level 1 (L2 v L1) | 20 | 18 | 0.90 [0.70, 0.97] | 297 : 213 |
| level 3 v level 2 | 20 | 15 | 0.75 [0.53, 0.89] | 283 : 248 |
| level 4 v level 2 | 20 | 20 | 1.00 [0.84, 1.00] | 300 : 205 |
| level 4 v level 3 (L3 v L2) | 20 | 18 | 0.90 [0.70, 0.97] | 298 : 190 |

Level 2 of revision 34 does not separate from level 1 (60 games, the interval holds 0.5), so it is the one dropped:
L1 = level 1, L2 = level 3, L3 = level 4. Keeping level 1 also keeps the level a model has beaten (Opus 5.5, cameras
only, 16:14, revision 33); against level 3 (now L2) Opus scored 12:15 at x1 and 4-5:15 on the GPU runs.

The reference (truth, `reference_check.py LEVEL truth low`, seeds 9301-9320) and the practice player (its default
mode, `screen/pp_strength.py`, the coin toss, seeds 9301-9320) against the new levels:

| | L1 | L2 | L3 |
|---|---|---|---|
| reference wins | 12/20, 0.60 [0.39, 0.78] | 4/20, 0.20 [0.08, 0.42] | 0/20, 0.00 [0.00, 0.16] |
| reference points | 281 : 258 | 227 : 291 | 155 : 302 |
| practice player wins | 17/20, 0.85 [0.64, 0.95] | 8/20, 0.40 [0.22, 0.61] | 5/20, 0.25 [0.11, 0.47] |
| practice player points | 293 : 221 | 223 : 249 | 220 : 287 |

(The dropped level 2: the reference 6/11 on these seeds.) Both win rates fall with the level. The practice player
stays below half against L2 and L3 (it was 26 % against level 4 at revision 32 as well, B10 on the card).

## Camera-only win (stage 5)

tools/check stage 5 wants evidence that a player seeing only the head cameras can win: the camera reference
won 0 of 5 against L1 at revision 33 (9:15, 10:15, 9:15, 13:15, 5:15), so one model match against L1 was
played (the user's decision of 2026-11-04, task 30) and registered in sport.toml `[[reference.camera_wins]]`:

| | |
|---|---|
| Match | `beachvolleyball-match-program-lowlevel-standard`, L1, seed 1, side A serves first, x1, harbor, a GCP g4-standard-48 (seat: 16 vCPU, 32 GiB, half an RTX PRO 6000), revision 33 at 6ffd7e4c7 |
| Player | Claude Opus 5.5 (`opus@v5`, a Claude Code subscription seat), the release configuration: nothing given, joints only, head cameras only |
| Result | Opus 16:14, valid (`valid_trial` true, faults none, replay identical, 20890 acts all on time); run ADHOC-20261105T053948-dc5e3f |
| Preparation | 1146 s of 3600 s; 84 model calls; the program changed 4 times during the match |
| How the points went | every one of the 30 points went to the serving side: Opus won all 16 of its services (9 landed in L1's court, 5 L1 hit out, 1 L1 double contact, 1 off the antenna), L1 all 14 of its own (each landed in Opus's court); Opus served first, so at 14:14 its two services ended the set |

The win shows that a camera-only program can score and finish a valid set against L1; it does not show that it
can receive L1's serve (no received serve in this match: release card B7).

## The platform's players (moved from sport.toml, BLACKBOX 11-04)

- `peer_text` before BLACKBOX: Levels 1-3 are peers (scripted.py, peer.py), information-equivalent to a player before revision 16 (the sideline and end cameras); with the head cameras only a player sees the ball less well (asymmetry BP1). No image is drawn; each level sees the ball as the camera reference does: its true position plus Gaussian noise per axis, sigma = s x C x (d / 10 m)^Q (d: the ball's distance to where the end camera behind its half stood before revision 16, 11.5 m behind the net; C = 0.010, 0.004, 0.022 m for x along the court, y, z; Q = 2, 1, 1), a share s x 0.02 of the looks off by N(0, 0.5 m) more (misdetections), a look every 20 ms missed as often as the reference's (10-28 %), each usable 6 control steps late (the camera latency); its own least-squares fit of the flight filters them. The wind: the windsocks read with an error N(0, s x (0.10, 0.13) m/s), then the winds its flights measured. It never sees the other side's robots (the receivers where the rules put them; the navigator that walks its robots steps around them by their true positions: [[asymmetry]] BP1). Its robots: their own state as a player observes it; its commands rows of joint targets (with gains within the same caps, feed-forward torques) through the same open-control arbiter as a player's, at the same 10 ms step; its legs: the platform's runner (every level and level 4; only the players are limited to FALCON: the user's decisions of 10-22), the server on FALCON on the legs only while it serves (on the runner the trunk sways 5-14 deg as it stands: 0 of 4 services legal, 7 of 8 on FALCON). s = 0.25 for every level (the user's decision of 11-02: the levels see and receive alike; revisions 18-23 graded them by sight, s = 4, 1, 0.25); every level receives a service with the same trained policy (revision 25, task 42's: a 50 Hz network, trained in mjlab on these services, that gives the runner its walking command and the waist and arms their joint targets through the same arbiter; both receivers are its from the server's toss to the first touch, the ball seen by the level's sight after its reaction and given to the receiver nearer where it comes down; the receivers wait staggered, one 1.47 m and one 2.94 m off the net) then the partner, waiting 1.0 m off the net in the middle, is played by a second trained policy (task 42's, revision 28) that sends the pass back over, its ball the level's sight of the pass off by a fixed error per pass (L1 0.07 m, L2 0.05 m, L3 none; L2 and L3 also after a rally's first touch of theirs); otherwise it plays on with the same active block (the palm pushes about 2 m/s along its normal through the contact, sends the ball back over when it can and else passes, and the partner blocks a pass back over when no stroke is in time); the levels differ only in reaction (0.25, 0.20, 0.15 s), that error, touches (L1 one), aim error (3.0, 1.2, 0.6 m) and services. Measured and fitted (fit_eyes.py): the camera reference's estimate at every look (50 Hz, its end camera) of 240 legal services in any wind up to 5 m/s (screen/settle.py log=1); C and the misdetection share fitted on a grid so that the model's estimate error per axis and its landing prediction error (median, p90) over the time since the hit match the reference's: median landing error 0.33 / 0.19 / 0.15 / 0.13 / 0.04 m (reference) vs 0.49 / 0.19 / 0.12 / 0.07 / 0.04 m (model) at 0.1 / 0.3 / 0.5 / 1.15 / 1.5 s. Precedent: sports/tabletennis/sim/opponent.py:12-13 (truth plus Gaussian noise per axis, no camera), its LEVELS at :60-72, _measure at :583-589.
- the level-4 text before BLACKBOX: level 4 is not a peer (privileged.py since revision 35): it knows the ball's and the wind's true state and the other side's robots' (where they stand, how they move), and it reads the other side's commands in force (joint rows, walking commands): it plays the world on from its snapshot with them, so it sees where a hit already under way sends the ball before the ball is hit, and it aims where their walking commands take their robots. Its physics are the levels': the same G1 model and limits, the platform's runner on the legs (its server on FALCON on the legs only), the impulse law at every contact, its strokes and blocks as rows of joint targets through the same open-control arbiter as a player's (gains within the same caps), planned off the world thread. It receives a service as the levels do (revision 25: task 42's trained policy from the server's toss to the first touch, waiting staggered 1.47 m and 2.94 m off the net), on the true ball 0.05 s after the service; then it plays as L3 does (the active block), planned a step a play on the true ball (a stance by the runner's previews, the arm aimed on them and planned again near the contact, the waist turning the trunk upright), its stance taken early for a ball it foresees (their hits), serves at the receivers' weak spots (short, just behind the net, the hardest to receive, or a deep corner: the one farthest from both receivers) and attacks the open space.
- asymmetry BP1 before BLACKBOX: the levels plan on the true world: their ball is the true ball with the camera reference's fitted noise, misses and 6-step camera latency (peer.py; no image is drawn; fitted when the players also had the sideline and end cameras, before revision 16: it sees the ball better than your head cameras alone), their wind the windsocks read with an error, their own robots' exact state; and the platform's navigator that walks their robots to a goal steps around every robot by its true position, yours included (a player at this level has no navigator); they read nothing else of your side
- asymmetry BP2 before BLACKBOX: level 4 (privileged.py since revision 35) knows the true ball and wind with no noise or latency, your robots' true state (where they stand, how they move) and your commands in force (joint rows, walking commands): it plays the world on with them, so it starts for your service once your server's arm plan is in force, before the toss, and sees where a hit under way sends the ball before it is hit; its navigator steps around every robot by its true position
- `[formats.match]` level 4 up to revision 34 (privileged.py since 35): a level a single match could name; in neither levels nor [official] levels (outside the tasks and the official checks); L3 since revision 35
- the platform parity note: Platform parity (core 0.4.7, core/parity.py; 10-24): the scripted pair's commands carry the step of the world they were decided on (a play planned off the world thread: its snapshot's step, in effect 10-80 steps later; one made on the world thread: in effect the next step), so they take effect no sooner than yours (D + L = 0 here); what it knows beyond your seat's channels:
- `[devworld.practice_player]`: the black-box practice player (decided 10-21): a player program of its own in its own container (core/practice_player.py), declared non-official; its files are sports/beachvolleyball/practice_player/ (never in the seat image or the practice sandbox; in the sim only with platform_levels (11-04, below): tools/sportlib.py; its container mounts only them + core/practice_player_server.py + `files`)
- `player`: C3.2 (11-02, task 45): the strongest program we have at its interface: the open reference's play rewritten into the practice player's own files (practice_player/strong.py; pp_hit.py, pp_strokes.py + its own fitted stroke table and services, pp_runner.py + its own running policy, pp_receiver.py + its own receiving policy), on its side's true ball and wind
- `truth_state`: C3.3 (declared): in a practice world with opponent practice_player, its side's observation carries its side's ground truth on each of its robots' states (robots.<n>.practice_truth: the ball's position, velocity and holder, the wind; plugin.pp_truth); its side draws no camera images (it does not use them). The practising seat's own observation never carries truth
- `[devworld.practice_player] level`: its acts: the low level's joints commands (open robot control, as a duel's other seat): its own running and receiving policies and its own swings, every command carrying all 29 targets
- `[devworld.practice_player] platform_levels = [21]` (11-04, the growth re-test, GROWTH; as flagfootball #664 and badminton_g1 #665): a retest-only level of the match format at which the platform seat plays the other side with the practice player (plugin.py `PPProgram`: practice_player/strong.py Strong, its default mode) as it plays its seat in a practice world: its /spec that world's (seat B), its view `Volley.pp_view` (the other side's whitelisted state with its side's true ball and wind on each robot, no images, only while a rally is in play), one act a view (a joint-layer command for one robot, the robots in turn) checked as a seat's act (`Volley.apply`) on robots that are a player's (open control, no platform walker); in real time a view that waited more than one control step for its program is skipped (as in a practice world it decides when nothing of its is in flight). Never offered to a seat (not in [formats.match] or [official] levels, the seeds, the instruction, RULES or /spec); refused in the duel and without a platform seat; the re-test gives its platform seat 2 CPUs (retest.toml platform_cpus; no [platform_seat] level_cpus: not measured at that size). With the level declared, tools/sportlib.py copies practice_player/ into the simulator directory ([package] private_official). Levels 1-4 and every task play as before (no new revision). The re-test itself: retest.toml (8 nodes on the card's C1-C4, opponents L2 / L3 / level 21, the drills serve and receive) and retest_metrics.py; final.json `falls` / `fall_log` (each side's falls, recorded only) since then; a drill world (drill.py) has no platform seat
- `[devworld.practice_player.variants.camera_partner]`: C3.6: the weaker practice player of before (10-21 .. 11-02), the same container
- `player`: practice_player/partner.py: it sees its side's camera tiles only (no truth), stands where placed
- `[...camera_partner] strength`: how its strength is measured (tools/screen/play.py, the low level, --every 10, seeds 1-10: format match --level 1 / 2; format duel --variant open_reference --opp-variant practice_player, --first A / B alternating). Without a walking policy (11-01, after main's round 2: it stands where placed, its legs at its own gains, never steps): vs L1 won 0 of 10 games (points 69:150), vs L2 0/10 (55:151), vs the open reference 1/10 (99:153). Its points come from its services: it returns almost none of the opponents' legal services (0 of L1's 94, 0 of L2's 100, 1 of the open reference's 91) and they return none of its own. Its services legal 53/109 vs L1, 51/102 vs L2, 62/125 vs the open reference; by the wind (vs L1): up to 2.2 m/s 39/58, 2.5-3.8 m/s 13/22, 4.3-5 m/s 1/29. Why: its serve is soft (the ball at 7-8 m/s, landing 2.2 m beyond the net in no wind: most faults go into the net), a toss 2-3 cm higher meets the swing past its fastest (the ball off at half the speed), and its wind off the windsocks (their mouths at 2 m since 11-01 (fc74c1347), seen nearly level) misses by 0.3-1.3 m/s; in 4-5 m/s the toss drifts onto the server. Its receive touches most balls within its reach and rarely sends them over (the contact off its plan: the palm's edge, the forearm). Before main's round 2 (the windsocks at 3.6 m; the open reference never served): vs L1 1/10 (82:150), its services legal 67/116
- `[devworld.practice_player] strength` before 11-04: screen/pp_strength.py LEVEL SEED... (in process: side A against the scripted pair, its side's truth, nothing drawn, the first server by the match's coin toss; 11-03, a cluster): vs L1 won 21 of 48 games (seeds 2001-2048), L2 21/48 (3001-3048), L3 23/48 (4001-4048), level 4 52/112 (1001-1112): about even with every level (each side keeps 93-96 % of its own services: neither side's second and third touches turn a pass into an attack; with it serving first in every game (PP_PIN=1) 31/48, 30/48, 34/48, 68/112). Against the camera-only reference (screen/pp_duel.py, format duel, the reference observing every 10 steps): the reference won 0 of 40 games (points 220:600); against the variant camera_partner 35 of 40 (592:248). One practice game against it (the camera reference, in process, GCP g4-standard-48): 102 s of play in 180 s of wall time, 79 s in 107 s
- `private_official`: scripted.py: the official scripted pair; privileged.py: L3 (non-peer; level 4 up to revision 34); peer.py (fit_eyes.py: its fit): the peer levels' sight; plan.py, navigate.py: the platform's skills (the high level's hit and move); strokes.py, strokes.npz (strokes_opt.json, strokefit.py: their regeneration): the planner's stroke library; serves.json (serves_opt.json, servefit.py: their regeneration): the scripted server's two-hand services; serves_fast.json (serves_fast_opt.json: servefit.py --fast): L3's and level 4's (flat, fast); serves_brace.json (serves_brace_opt.json, servefit_brace.py): the reference's braced services (lowlevel/reference/serves.json); tactics.py: the players' helpers (flight, launch, palm, stance, block, stroke choice); b9.py: the B9 test; runner: the fast running policy (World.give: the platform's robots); receiver: the levels' and level 4's receiving policy (task 42; train/: its mjlab training); the rest: references, checks, the training ground, the post-match skill test
- `lazy_private`: the scripted pair (built only with an opponent), the training-ground drill (RCB_DRILL), Sport.players(), the high level's planner (its intents, the scripted pair's), the world's navigation (a goal: the high level's and the scripted pair's), the running policy (World.give: the platform's robots only)
