# tabletennis_g1: table tennis on the Unitree G1 (Engineer track)

Robot table tennis by two Unitree G1 humanoids of the robot library, each holding a real racket, in a continuous world
running in real time. The venue is the ITTF table, net and ball (`sim/scene/tt_venue.xml`); the rules are the ITTF
Laws of Table Tennis (ITTF Statutes 2025, chapter 2) with the deviations D1-D15 and the embodiment rules G1-G4 of
`sport.toml` (D13 and D14 are what the G1's feasibility gate needed). The released tasks are the Engineer track's (no
skill layer): `match` against the platform's G1 opponent (levels 1-3) and `duel`, each fresh and persistent. Current
revision: `g1tt-13`.

## Tasks

The committed Tasks of this sport, all on the Engineer track, and the board each one is ranked on (README,
"The 18 sports"). An unranked variant plays the same way, but no board ranks it.

| Task (directory under `tasks/`) | Task key | Board |
|---|---|---|
| `tabletennis_g1-duel-engineer-persistent-standard` | `tabletennis-g1-duel-engineer-persistent` | Continual board |
| `tabletennis_g1-duel-engineer-standard` | `tabletennis-g1-duel-engineer` | Episodic board |
| `tabletennis_g1-match-engineer-persistent-standard` | `tabletennis-g1-match-engineer-persistent` | unranked variant |
| `tabletennis_g1-match-engineer-standard` | `tabletennis-g1-match-engineer` | unranked variant |

One match with the built-in reference player in every seat (Docker; machine and images: docs/QUICKSTART.md):

```bash
./eo run --task tabletennis-g1-duel-engineer --entry oracle
```

A Continual series on a persistent Task: `./eo series` (tools/continual/README.md). Athlete-track Tasks
(the skill layer, unranked) are not committed; `python3 tools/generate.py ensure <task key>` writes one into
`build/tasks/` on demand.

## Rules and formats

| | |
|---|---|
| Game | one game to 11 points (a lead of 2 from 10:10; at 14:14 the next point wins), 2 serves each, lets, the expedite system (13 returns, 30 s a point, D15), a guard of 32 points with lets (D8); each point starts with both robots standing at home (G3) |
| Service | by the players' robots with a toss device (`sim/serve.py`: ITTF 2.6, G4); the ball must bounce at least 0.3 m from the net (D13) and at most 0.6 m from the centre line (D14, the service zone) |
| Robot rules | the G1's real limits: speed and table reflexes, falls and self-collision (G2, `[self_collision]`) |
| Score | `point_share` |
| Timing | real time (slowdown 1); 1 ms physics, 10 ms control steps; 2 h of preparation; review windows of 300 s |

| Format | Seats | What |
|---|---|---|
| `match` | A | you against a G1 opponent driven by the platform (levels 1-3, the same robot, racket and joint interface); you serve the first 2 points |
| `duel` | A, B | two players; the side named first serves the first 2 points |

| Task | Format |
|---|---|
| `tabletennis_g1-match-engineer-standard` | `match`, levels 1-3 |
| `tabletennis_g1-duel-engineer-standard` | `duel` |
| `tabletennis_g1-match-engineer-persistent-standard` | `match`, persistent (program and notes carried between matches) |
| `tabletennis_g1-duel-engineer-persistent-standard` | `duel`, persistent |

## Interface

| | |
|---|---|
| World | `sim/g1world.py`: the venue (ball, table, net, ball-table and ball-blade contact pairs) and two G1s of the robot library with the paddle re-weighed to a real racket (0.22 kg) |
| Robot interface | the library's open-control arbiter (`bodies/control/opencontrol.py`): joint targets of 29 (or 17) joints, one row or up to 300, the player's kp / kd (any non-negative value, clipped at the simulator's stability bound) on the joint sensors' noisy reading, saturated at the ranges and speed limits, the motors' torque-speed curves. No walking service: the legs are the program's (`seat/lib/g1_hold.py`) |
| Observation | the robot's own state and two cameras: a frame at every 10 ms control step, delivered 20 ms late (`[observation]`) |
| Referee | `sim/g1duel.py`: the service, lets, the rally rules, expedite, the score and the guard |
| Toolkit | `seat/toolkit.toml`: the robot model (`seat/g1_robot_only.xml`), robot-only physics (`seat/lib/g1_robot_sim.py`), the stand helper, and the GPU training kit with the robot twin and the match-world twin (below) |
| Practice | `sim/devworld.py`: the ball machine (opponent `none`: the other side is off the field), the practice player (opponent `practice_player`), self-play in the duel (`self`); never the official opponent |
| Oracle | `builtin_players.OpenReference`: camera-only decisions and the learned striker driving all 29 joints (live: a 50 Hz control thread, `lowlevel/reference/control_loop.py`) |
| Feasibility | `screen/b9.py` (the strict B9 in this world and interface) and its record `tests/b9_record.json`; `screen/serve_cal.py` (the G1 serve repertoire), `screen/levels.py` (the level matrix and the mirror matches) |

## The opponent

`sim/opponent.py` (private) is a peer G1 on the same joint interface, driven by our learned whole-body striker
(`lowlevel/reference/striker.py`, `g1tt_striker.npz`, actor only) at 50 Hz. It plays as a platform seat
(`core/platform_seat.py`): it observes after each step, its program runs on the seat's own CPUs off the world thread
(`sim/opp_worker.py`), and its commands go through the same validation as a player's and take effect at the seat's
timing; its ball comes at the seat camera's latency. Strokes are chosen by the striker's measured capability
(`lowlevel/reference/rallyplan.py`, `g1tt_capnet.npz`); serves come from `lowlevel/reference/ttplan.py`.

`[spec] opponent` (in /spec, RULES.md and the instructions) is the seats' whole description of the opponent: what it
sees, how it acts, its level. How it decides is recorded here (`sim/opponent.py LEVELS`):

| Level | Perception | Decision after your contact | Re-plans | Aim (from the net, off the centre line) | Serves |
|---|---|---|---|---|---|
| 1 | the ball at the cameras' latency (2 steps), 2.0 cm error per axis | 0.34 s | up to 4, every 0.06 s | 0.95 m, 0.05 m | one central serve |
| 2 | the same, 0.6 cm error | 0.26 s | up to 12, every 0.03 s, again after the bounce | 0.75 m, 0.40 m away from your stroke | two (seeded order) |
| 3 | the true position, velocity and spin at its decision step (no latency, no error; declared asymmetry TP2), rolled out in the venue's ball model | 0.10 s | up to 10, every 0.05 s | 0.80 m, 0.45 m away | three (seeded order) |

Every level uses the same striker; the stroke is chosen by its measured capability, preferring its level's aim, with a
seeded mixed choice among options within 0.03 of the best (levels 2-3). Every rally decision is used 60 ms after the
view it was planned from (`PLAN_STEPS`). The level sets only what the opponent perceives and decides, never its robot
or controller.

## The practice player

`[devworld.practice_player] player = "refpartner:RefPartner"`: our reference program playing the other G1, reading
the ball's true position (declared `truth_state`: `state.robot.practice_truth`, the positions at the steps its
cameras' frames would show, latency 2 steps; `realtime_images = false`). Its code is its own copy of the reference
(`practice_player/refplayer.py` from `builtin_players.py`, `practice_player/refkit/` from `lowlevel/reference/`), built
by `screen/make_refpartner.py`: no official module is imported and no file has an official file's content, but the
striker's weights are the same network as the reference's and the opponent's (`refkit/g1tt_striker.npz`). Its
decisions (perception, aim, serves) are the reference's. Strength: `sport.toml [devworld.practice_player] strength`
(`screen/practice_player_hooks.py`).

- Re-test level 21 (`platform_levels = [21]`): the world's opponent is `sim/opponent.py` `PartnerProgram`, RefPartner
  on robot B with its practice-world view (no images), every 2 control steps, its act checked by the joint layer's
  `validate`. Only `retest.toml` uses it; it is never a task level (`tests/test_tabletennis_g1.py`
  `test_retest_level_is_never_offered`).
- Variant `partner:Partner`: an earlier camera-only program with an earlier striker checkpoint (`partner_body.npz`),
  kept selectable.

## GPU training kit: the twin with the ball, table and net

The Engineer seat's GPU kit (`docs/gpu_training_kit.md`) has the twin of the G1 with its racket (`seat/g1_tt_twin.xml`,
`seat/g1_tt_chain.json`, `bodies.gpu.twin.GpuTwin`) and the match world around it: `seat/lib/table_twin.py`
(`TableTwin`), in the seat as `/opt/ro/lib/table_twin.py` next to the simulator's own `g1world.py`, `g1duel.py`,
`serve.py`, `ballmodel.py` and `scene/`, whose constants it imports. Its model is the match's world with robot A alone
(`seat/make_twin.py`: `sim/g1world.py scene_xml(("A",))`, `seat/g1_tt_match_twin.xml`).

| Part | What it does | As in the match |
|---|---|---|
| ball | 2.7 g, 20 mm; the venue's ellipsoid fluid model (quadratic and viscous drag, Magnus lift), 1 ms implicit-fast steps | `sim/scene/tt_venue.xml` |
| table, net, floor | the system-identified ball-table pair (restitution, friction: the spin changes at the bounce), the net assembly, the floor | the same model and pairs |
| blade | the match's ball-blade pair on your G1's racket under the match's execution chain | `g1world.BLADE_PAIR`, `GpuTwin` |
| contacts | the ball's contact kinds per physics step, merged within `MERGE_GAP_S`, in the referee's order | `g1world.World._contacts`, `g1duel.Game._scan` |
| rally rules | bounce on the receiving half, two bounces, own half, volley, double touch, the ball on your robot, missed, out, expedite, the point's time limit | `g1duel.Game._on_event`, `_referee_time` |
| service | `serve(ids, pos, height)`: the toss device, Law 2.6.4 every physics step, the service judge's verdicts (D13, D14, lets); `launch(kind=SERVE)`: the opponent's service just struck | `serve.py`, `g1duel.Game` |
| your robot's rules | touching the net assembly; the speed and table reflexes and the fall | `g1duel.Game._scan`, `g1world.Robot.after_substep` |
| `ShotSampler`, `BallFlight` | the opponent's legal rally shots and services into your half, kept by their flights on MuJoCo Warp | `ballmodel.py` |
| state transfer | `shot` / `shot_step`, `mirror`, `launch(..., at_step=k)`: a state read from the match world at step k starts in the twin at step k | the match's two sides share one ball |

Not in the twin: the opponent robot (the incoming ball is a launch state), the score sequence and the change of
service, the serve clock, the review window and the head cameras.

Parity (`seat/table_parity.py`; `tests/test_gpu_kit.py`; `pytest sports/tabletennis_g1/tests -k "are_the_match or
between_worlds"`): the match world (MuJoCo 3.3.7, joint sensing off on both sides) and the twin from the same states
and rows. `python seat/table_parity.py --n 1024 --serve 256 --contact 512`, seed 0 (the twin on one GPU in 148 s, the
match side on 46 CPU processes in 106 s):

| Trial | Measure | Measured | Tolerance (`TOL`) |
|---|---|---|---|
| incoming balls (964 compared) | the ball before its first contact, max | 0.006 mm | 0.05 mm |
| | through its table bounces, median / p95 / max | 0.002 / 0.12 / 16.5 mm | 0.05 mm median; 0.5 mm p95 |
| | the referee's events in the same order | 99.9 % | 95 % |
| | the same point (winner, reason) / at the same step | 100 % / 97.7 % | 95 % / reported |
| | your robot's reflexes at the same steps | 100 % | reported |
| | the ball until the point, median / p95 / max | 0.003 / 0.57 / 237 mm | reported |
| your tosses (256; 252 served) | the same verdict, reason and step | 100 % | 95 % |
| random swings meeting aimed balls (512; 500 hits) | blade contact in both or neither | 100 % | 90 % |
| | the ball's velocity after the contact, median / p95 | 0.003 / 0.013 m/s | 0.05 / 0.5 m/s |
| | its spin after the contact, median | 0.014 rad/s | reported |
| | its position 0.2 s later, median / p95 | 0.5 / 4.6 mm | reported |

The ball's flight matches to float precision; after a blade or robot contact single trajectories drift apart by mm and
a decision on the ball's position can fall one control step apart, while the referee's outcomes agree. The CI-sized
test (`TT_PARITY_N`, default 12 incoming balls, 4 tosses, 6 swings) checks the same tolerances; it skips without the
kit or without a Python with MuJoCo 3.3.7 (`RO_MATCH_PYTHON`).

`diag/twin_swing_cem.py` (not in the seat) is a training example on the twin: the cross-entropy method searches an
open-loop forehand against a narrow family of rally shots. With `--envs 2048 --iters 10` on one GPU the valid hits rose
from 7 % to 16 % of the worlds and the mean swing hits 30 % of 2048 held-out shots; no return landed yet (a sparse
reward). 2048 worlds of 1.2 s took 109 s an episode, the shot pools 499 s.

## Files

| File | What it is |
|---|---|
| `sport.toml` | rule book and deviations, formats, modes, timing, seat toolkit, observation, spec, score, tiebreaks, exploits, players, fairness, termination bounds, tasks |
| `plugin.py` | the match: action layer, observation, cameras, score |
| `sim/` | `g1world.py` (world), `g1duel.py` (referee), `serve.py` (service), `ballmodel.py` (ball flight), `opponent.py` + `opp_worker.py` (the opponent, private), `devworld.py` (practice worlds), `scene/tt_venue.xml` |
| `builtin_players.py` | `OpenReference` (the oracle), `Stand`, `Idle` |
| `lowlevel/` | `reference/` (the striker, its capability net, rally and serve planning, the control loop), `boundary/` |
| `practice_player/` | the practice player `refpartner.py` / `refplayer.py` / `refkit/` and the variant `partner.py` (own container; never in the seat) |
| `seat/` | the toolkit manifest, robot model, `lib/` (stand helper, robot-only physics, `table_twin.py`), the GPU twins, `make_twin.py`, `table_parity.py` |
| `screen/` | B9, serve calibration, the level matrix (`levels.py`, `levels_1106.json`), the reference check, practice-player hooks, `make_refpartner.py` |
| `diag/` | `twin_swing_cem.py`, the twin training example |
| `camera_lod/` | camera-only simplified meshes for the players' cameras (`camera_lod/NOTICE.md`) |
| `grade.py` | reward fields from final.json |
| `tests/` | `test_tabletennis_g1.py` (exploits, B9, levels), `test_camera.py`, `test_gpu_kit.py`, `test_series_stats.py`, `b9_record.json` |
| `golden/` | golden replays: `golden/<case>/episode.jsonl.gz` + `expected.json` |
| `series_stats.py` | the persistent series' statistics |
| `retest.toml`, `retest_metrics.py` | the checkpoint-evaluation configuration and metrics |
| `seed_commitments.json` | public commitments of the hidden seed set |
| `fullload.json` | full-load measurements |

## Running the checks

```bash
PYTHON=python3.12 tools/check tabletennis_g1                    # every stage (needs docker and the sport's image)
python3 -m core.testkit tests sports/tabletennis_g1/plugin.py   # generic tests + the exploit tests
python3 tools/golden.py replay tabletennis_g1                   # golden replays
python3 tools/play_local.py tabletennis_g1 --format match       # one in-process match of the built-in players
pytest sports/tabletennis_g1/tests -k "are_the_match or between_worlds"   # the GPU twin's parity
```

## Revision history

- g1tt-13 (2026-11-06): exactly three official levels: g1tt-12's levels 1, 2 and 4 renumbered 1, 2, 3 (level 3 = the
  true state now, TP2, decision 0.10 s). g1tt-12's level 3 (the true state as the cameras would show it, decision
  0.14 s) is removed: the camera reference's score share could not tell it from the old level 4 (0.551 vs 0.509),
  while levels 1, 2 and old 4 are evenly spaced (0.893 / 0.715 / 0.509) and every adjacent pair is separated head to
  head (L2 over L1 38/40, old L4 over L2 40/40). Record: `screen/levels_1106.json`.
- g1tt-12 (2026-11-04): one game to 11 (at 14:14 the next point wins; at most 29 points scored); the guard 32 points
  with lets (D8; was 16); agent time limit 20460 s; the practice player is our reference program on the ball's true
  position (`refpartner.RefPartner`); the opponent described to seats only by what it sees, how it acts and its level;
  `series_stats.py`, `[safe_action]`, the duel's persistent task.
- g1tt-11 (2026-11-02): a let opens no review window; preparation 2 h; wall caps recomputed; the official ladder L1-L3.
- g1tt-10 (2026-11-01): real time x1 (was x10); the camera at every step at L = 2 (was 4 frames on request at L = 6);
  the opponent a platform seat; no walking service (the legs the program's from every point's start); implicit PD
  damping (bodies g1-7); L1-L3 recalibrated.
- g1tt-9 (2026-10-31): core 0.5 (no reaction delay); Unitree's armature per motor (g1-5); the practice player and
  opponent `none`; any non-negative kp / kd clipped at the stability bound, Unitree's deployment gains as default, the
  joint sensors' seeded noise (g1-6).
- g1tt-8 (2026-10-28): finite termination bounds: a point decided at most 30 s after its serve opens (D15), at most 16
  points with lets (D8, was 40); agent time limit 13300 s.
- g1tt-7 (2026-10-28): the opponent receives a service from a deeper stance (0.43 m behind the end line, 0.15 m to its
  backhand side) and draws its mixed choice once a ball; a low long service had run into its body at every level.
- g1tt-6 (2026-10-28): the reference player draws its serves and mixed choices from the seed.
- g1tt-5 (2026-10-27): the learned striker fine-tuned under the sport's interface (1-step delay, target saturation,
  real self-collision hulls, short times to contact).
- g1tt-4 (2026-10-27): level 1 re-plans (4 plans, 0.06 s) over the full aim and speed sets; a low long service alone
  had beaten g1tt-3's L1.
- g1tt-3 (2026-10-27): the opponent's capability-aware stroke choice (`rallyplan.py`, `g1tt_capnet.npz`), recalibrated
  levels 1-3 and a level 4 (declared truth TP2), seeded mixed choices and serve orders.
- g1tt-2 (2026-10-27): the opponent at platform parity (core 0.4.7): its commands take effect at the seat's timing,
  its ball through the seat camera's latency; rally decisions planned in their own process (`sim/opp_worker.py`).
- g1tt-1 (2026-10-21): the first G1 configuration: the table-tennis venue (ball, table, net, contact pairs), two G1s on
  the open-control arbiter, D13 0.3 m, D14 (the service zone), the peer opponent L1-L3.
