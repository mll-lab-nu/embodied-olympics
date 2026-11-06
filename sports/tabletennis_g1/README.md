# sports/tabletennis_g1 — table tennis on the Unitree G1 (Engineer track)

Table tennis's main configuration since the user's decision of 2026-10-21 (the G1 is the unified humanoid body; the
Franka-on-a-rail sport `sports/tabletennis` stays as a test bed). Body and venue are one unit: the venue is the ITTF
table, net and ball of the table-tennis family with the deviations of `sport.toml` (D13 and D14 are what the G1's
feasibility gate needed).

| | |
|---|---|
| Tasks | `tabletennis_g1-match-…-engineer-standard` (fixed opponent, levels 1-3), `…-duel-…-engineer-standard`, `…-match-…-engineer-persistent-standard` and `…-duel-…-engineer-persistent-standard` (the Series releases); Engineer track only (no skill layer) |
| World | `sim/g1world.py`: the venue (`sim/scene/tt_venue.xml`: wallclock-15's ball, table, net, ball-table and ball-blade pairs) + two G1s of the robot library with the paddle re-weighed to a real racket (0.22 kg); 1 ms physics, 10 ms control steps |
| Robot interface | the library's open-control arbiter (`bodies/control/opencontrol.py`, gains `capped`): joint targets of 29 (or 17) joints, one row or up to 300, the player's kp / kd (any non-negative value, clipped at the simulator's stability bound) on the joint sensors' noisy reading (#417), saturated at the ranges and speed limits, the motors' torque-speed curves; no walking service (g1tt-10: the legs are the program's; `seat/lib/g1_hold.py`). Reflexes (speed, table), falls and self-collision as in `sport.toml` G2 |
| Referee | `sim/g1duel.py` (from `duel.py` duel-wallclock-12): the service by the players (`sim/serve.py`: ITTF 2.6 + D13 0.3 m + D14 the service zone), 2 serves each, lets, expedite (13 returns, 30 s a point), one game to 11 (sudden death at 14:14, g1tt-12), the 32-point guard; each point starts with both robots standing at home (G3) |
| Opponent | `sim/opponent.py` (private): a peer G1 on the same joint interface, driven by our learned whole-body striker (`lowlevel/reference/striker.py`, `g1tt_striker.npz` = branch g1-tt checkpoint p1_last, actor only) at 50 Hz, its commands at the seat's timing (core 0.5.0: e = r + L, L = 0); perception: levels 1-2 the ball's position at 100 Hz with the cameras' latency and 2.0 / 0.6 cm noise, level 3 the true state now, with the true spin (declared asymmetry TP2; g1tt-12's non-official level 4, renumbered in g1tt-13); strokes chosen by the striker's measured capability (`lowlevel/reference/rallyplan.py`, `g1tt_capnet.npz`), serves from `lowlevel/reference/ttplan.py`, planned in their own process (`sim/opp_worker.py`); a platform seat (g1tt-10, core 0.5.6 `core/platform_seat.py`: `Match.platform_observe` after each step, `Sport.platform_program` on the seat's own CPUs off the world thread, its commands through `Match.apply`); platform parity (core 0.4.7 / 0.5.0): every command at the seat's L, the ball at the seat camera's latency (g1tt-2) |
| Oracle | `builtin_players.OpenReference`: camera-only decisions (the family's reference perception) + the striker driving all 29 joints (live: a 50 Hz control thread, `lowlevel/reference/control_loop.py`) |
| Practice | `sim/devworld.py`: the ball machine (opponent `none`: the other side is off the field, robot B is not built), the practice player (opponent `practice_player`, below), self-play in the duel (`self`); never the official opponent |
| GPU twin | `seat/lib/table_twin.py` (`TableTwin`, C4-twin, 11-06): the training kit's twin of the match world with your robot, the ball, the table, the net and the referee's rules, from the simulator's own files (below) |
| Feasibility | `screen/b9.py` (the strict B9 in this world and interface) and its record `tests/b9_record.json`; `screen/serve_cal.py` (the G1 serve repertoire), `screen/levels.py` (the level matrix and the mirror matches) |

## The opponent's decisions (not published to seats)

`sport.toml` is in every seat's practice tree, and `[spec] opponent` (in /spec, RULES.md and the instructions) is the
seats' whole description of the opponent: what it sees, how it acts, its level (BLACKBOX, 11-04). How it decides
is recorded here, for the platform only (`sim/opponent.py LEVELS`):

| level | perception | decision after your contact | re-plans | aim (from the net, off the centre line) | serves |
|---|---|---|---|---|---|
| 1 | the ball at the cameras' latency (2 steps), 2.0 cm error per axis | 0.34 s | up to 4, every 0.06 s | 0.95 m, 0.05 m | one central serve |
| 2 | the same, 0.6 cm error | 0.26 s | up to 12, every 0.03 s, again after the bounce | 0.75 m, 0.40 m away from your stroke | two (seeded order) |
| 3 | TP2: the true position, velocity and spin at its decision step (no latency, no error), rolled out in the venue's ball model | 0.10 s | up to 10, every 0.05 s | 0.80 m, 0.45 m away | three (seeded order) |

Every level: the learned whole-body striker at 50 Hz, the stroke chosen by the striker's measured capability
(`rallyplan.py`, `g1tt_capnet.npz`) preferring its level's aim, a seeded mixed choice among options within 0.03 of the
best (levels 2-3), every rally decision used 60 ms after the view it was planned from (its planning budget,
`PLAN_STEPS`), its own commands taking effect at the next control step after they are decided. Its level sets only what
it perceives and decides, never its robot or controller.

## The practice player

`[devworld.practice_player] player = "refpartner:RefPartner"` (g1tt-12, C3-strong, 11-04: "the practice player is
our strongest program"): our reference program playing the other G1, with the ball's true position (declared
`truth_state`: its own seat in a practice world reads `state.robot.practice_truth`, the positions at the steps its
cameras' frames would show, latency 2 steps, while a ball comes to it; `realtime_images = false`). Its code is its own
copy of the reference (`practice_player/refplayer.py` from `builtin_players.py`, `practice_player/refkit/` from
`lowlevel/reference/`), built by `screen/make_refpartner.py`: no official module is imported and no file has an official
file's content (`framework/task/practice.py`), but **the striker's weights are the same network** as the reference's and
the platform opponent's body controller (`refkit/g1tt_striker.npz` re-saved from `lowlevel/reference/g1tt_striker.npz`).
Its decisions (perception, aim, serves) are the reference's, not any official level's. Strength: `sport.toml
[devworld.practice_player] strength` (`screen/practice_player_hooks.py`).

Re-test level 21 (11-04, item 3, as badminton_g1 #665 / #661): `[devworld.practice_player] platform_levels = [21]`
copies `practice_player/` into the simulator directory (`[package] private_official`, never a seat). At level 21 the
world's opponent is `sim/opponent.py` `PartnerProgram`: RefPartner on robot B with its practice-world view (the
whitelisted state plus `state.robot.practice_truth`, no images) and /spec, every 2 control steps, its act checked by the
joint layer's `validate`, in the platform seat. Level 21 is used only by `retest.toml` (the strongest re-test tier); it
is never a task level (`tests/test_tabletennis_g1.py` `test_retest_level_is_never_offered`).

Variants: `partner:Partner` (up to g1tt-11: a camera-only program of its own with an earlier striker checkpoint,
`partner_body.npz`; vs L1 1/10 at g1tt-10, too weak for C3-strong), kept selectable.

## GPU training kit: the twin with the ball, table and net

The Engineer seat's GPU kit (`docs/gpu_training_kit.md`) has the official twin of the G1 with its racket
(`seat/g1_tt_twin.xml`, `seat/g1_tt_chain.json`, `bodies.gpu.twin.GpuTwin`) and, since C4-twin (11-06), the match world
around it: `seat/lib/table_twin.py`, in the seat as `/opt/ro/lib/table_twin.py` next to the simulator's own
`g1world.py`, `g1duel.py`, `serve.py`, `ballmodel.py` and `scene/`, whose constants it imports (nothing copied). Its
model is the match's world with robot A alone (`seat/make_twin.py`: `sim/g1world.py scene_xml(("A",))`, self-contained,
`seat/g1_tt_match_twin.xml`), so the ball, table, net and floor are the match's MuJoCo bodies with the match's contact
pairs.

| Part | What it does | As in the match |
|---|---|---|
| ball | 2.7 g, 20 mm; the venue's ellipsoid fluid model (quadratic and viscous drag, the Magnus lift of its spin), 1 ms implicit-fast steps | `sim/scene/tt_venue.xml`; MuJoCo 3.3.7 integrates the fluid force with the diagonal of its velocity derivative, as MuJoCo Warp does |
| table, net, floor | the system-identified ball-table pair (restitution, friction: the spin changes at the bounce), the net assembly, the floor | the same model and pairs |
| blade | the match's ball-blade pair on the racket of your G1 under the match's execution chain | `g1world.BLADE_PAIR`, `GpuTwin` |
| contacts | the ball's contact kinds per physics step (your half's top, the opponent's, the table's side, your blade, your robot, net, floor), merged within `MERGE_GAP_S`, in the referee's order | `g1world.World._contacts`, `g1duel.Game._scan` |
| rally rules | the bounce on the half that must receive, two bounces, own half, volley, double touch, the ball on your robot (out or not), missed, out, expedite, the point's time limit | `g1duel.Game._on_event`, `_referee_time` |
| service | `serve(ids, pos, height)`: the toss device (`toss_problem`, `TOSS_REST_STEPS`, `vz_for_height`), Law 2.6.4 every physics step, ServeJudge's verdicts and codes (D13, D14, lets, the let limit); `launch(kind=SERVE)`: the opponent's service just struck | `serve.py`, `g1duel.Game.toss` / `_serve_event` / `_serve_decided` |
| your robot's rules | your robot touching the net assembly; the speed and table reflexes and the fall | `g1duel.Game._scan`, `g1world.Robot.after_substep` |
| `ShotSampler`, `BallFlight` | the opponent's legal rally shots and services into your half (ranges as arguments), kept by their flights in the venue on MuJoCo Warp | the venue of `ballmodel.py` |
| cross-world state transfer | `shot` / `shot_step` (your return once off the blade), `mirror` (the other side's frame), `launch(ids, p, v, w, kind, at_step=k)`: one world's return is another world's incoming ball; a state read from the match world at its step k starts in the twin at its step k | the match's two sides share one ball (`g1world.own`) |

Not in the twin: the opponent robot (the incoming ball is a launch state), the score sequence and the change of service,
the serve clock, the review window and the head cameras (the twin gives the ball's true state; the match program sees it
only through its cameras). The reflex hold starts at the next control step and is held by the chain's PD.

Parity (`seat/table_parity.py`; `tests/test_gpu_kit.py`: `test_match_twin_files_are_the_match`,
`test_ball_table_net_are_the_match`, `test_table_twin_defaults_are_the_match`, `test_shot_between_worlds`,
`test_table_parity_between_worlds`; the C4-twin check is `pytest sports/tabletennis_g1/tests -k "are_the_match or
between_worlds"`): the match world (`g1duel.Game` / `g1world.World`, MuJoCo 3.3.7, joint sensing off on both sides)
and the twin from the same states and rows: incoming rally shots, services and random shots read from the match at a
step k and launched there in the twin (the ball every step, the referee's events and points), your tosses (verdict and
code) and random swings of the waist and right arm meeting aimed balls (blade contact, the ball's velocity and spin
after it). The numbers: `sport.toml [seat.low.train_kit]` (they go into the Engineer tasks' instructions).
On 11-06 (`python seat/table_parity.py --n 1024 --serve 256 --contact 512`, seed 0; the twin on one GPU in 148 s, the
match side on 46 CPU processes in 106 s):

| Trial | Measure | Measured | Tolerance (`TOL`) |
|---|---|---|---|
| incoming balls (964 compared; 60 decided before their step k) | the ball before its first contact, max | 0.006 mm | 0.05 mm |
| | through its table bounces, median / p95 / max | 0.002 / 0.12 / 16.5 mm | 0.05 mm median; 0.5 mm p95 from 100 samples |
| | the referee's events in the same order | 99.9% | 95% |
| | the same point (winner, reason) / at the same step | 100% / 97.7% | 95% / reported |
| | your robot's reflexes at the same steps | 100% | reported |
| | the ball until the point, median / p95 / max | 0.003 / 0.57 / 237 mm | reported (after a blade contact) |
| your tosses (256; 252 served) | the same verdict, reason and step | 100% | 95% |
| random swings meeting aimed balls (512; 500 hits) | blade contact in both or neither | 100% | 90% |
| | the ball's velocity after the contact, median / p95 | 0.003 / 0.013 m/s | 0.05 / 0.5 m/s |
| | its spin after the contact, median | 0.014 rad/s | reported |
| | its position 0.2 s later, median / p95 | 0.5 / 4.6 mm | reported |

The ball's flight is the match's to float precision (both integrate the fluid force the same way); the bounce on the
table is the same contact model, with float32 on the GPU against float64 in the match. After a blade or robot
contact single trajectories drift apart by mm, as the robot's do, and a decision on the ball's position (out, own half)
can fall one control step apart; the referee's outcomes agree. The test in CI-sized form (`TT_PARITY_N`, default 12
incoming balls, 4 tosses, 6 swings) checks the same tolerances (the bounce p95 from 100 samples on); it skips without
the kit or without a Python with the match's MuJoCo 3.3.7 (`RO_MATCH_PYTHON`).

`diag/twin_swing_cem.py` (platform only, not in the seat) is a training example on the twin: the cross-entropy method
finds an open-loop forehand that returns a narrow family of rally shots onto the opponent's half, judged by the twin's
referee. On 11-06 (`--envs 2048 --iters 10`, one GPU): the
valid hits rose from 7% to 16% of the worlds in 10 iterations and the mean swing hits 30% of 2048 held-out shots, but
no return landed yet (reward 1 needs the ball onto the opponent's half: a sparse reward this open-loop search does not
reach in 10 iterations). It shows the loop and the speed, not a skill: 2048 worlds of 1.2 s (120 control steps) took
109 s an episode (the referee runs every 1 ms physics step in torch), and the shot pools 499 s (`ShotSampler` keeps
about 2% of its draws in these narrow ranges; each draw is a batched flight of 1.5 s on MuJoCo Warp, 1.8 s for 1024
balls).

## Revision history

What each `sport.toml` revision changed (moved here from sport.toml's comments on 11-04, BLACKBOX: the seats' practice
trees carry sport.toml, so it names no detail of the platform's players).

- g1tt-13 (2026-11-06, the user's unified level rule: exactly three official levels L1 < L2 < L3, the hardest kept,
  no warm-up level, the practice player never an official level, no "BOSS" name): the official levels are g1tt-12's
  levels 1, 2 and 4, renumbered 1, 2, 3 (level 3 = the true state now, TP2, decision 0.10 s). g1tt-12's level 3 (TP1:
  the true state as the cameras would show it, decision 0.14 s) is removed: head to head it lost to the old level 4
  29/40 [0.57, 0.84], but the camera reference's score share could not tell them apart (0.551 vs 0.509), while
  {1, 2, old 4} are evenly spaced (0.893 / 0.715 / 0.509) and every adjacent pair is separated head to head (L2 over
  L1 38/40, old L4 over L2 40/40). Ladder record: `screen/levels_1106.json`. Hidden-seed cells needed: match/L1,
  match/L2 (meaning unchanged), match/L3 (new meaning), no match/L4
- g1tt-12 (2026-11-04): one game to 11 (from 10:10 a lead of 2, at 14:14 the next point wins; at most 29
  points scored), the guard 32 points with lets (D8; was 16), [termination] 32 units / 985.92 s, the agent time limit
  20 460 s; the practice player is our reference program reading the ball's true position (refpartner.RefPartner;
  was partner.Partner); the opponent described to seats by what it sees, how it acts and its level only (sport.toml, plugin.py, the toolkit
  manifest 3.0.3); series_stats.py
  (A4-persist, D1-feed), [safe_action], first_meaning, the duel's persistent task
- g1tt-11 (2026-11-02, the STANDARDS audit): a let opens no review window (A4.3: deliberate net services bought reviews), preparation 2 h (C1: the humanoid Engineer default; the 11-02 sweep 1 / 2 / 4 h), wall caps recomputed; the official ladder is L1-L3 (A2.2: the BOSS L4 was no stronger than L3, owner decision H1 of 11-02; its code stays in sim/opponent.py for v0.2).
- g1tt-10 (2026-11-01, framework v0.1, docs/UPDATE_v0.1.md): real time x1 (was x10), the every-step camera at L = 2 (was 4 frames on request at L = 6), the opponent a platform seat (core 0.5.6; was planned off the world thread inside the world), no walking service ([seat.low] policies = []: FALCON gone; the legs the program's from every point's start), implicit PD damping (bodies g1-7, #489), L1-L3 recalibrated.
- g1tt-9 (2026-10-31, the port to main 950bf8e6b): core 0.5 (no reaction delay D: e = r + L, L = 0; the opponent's commands at L after their decision), the body realism rule A+B+C (#403: Unitree's armature per motor, g1-5), the practice player (#447) and opponent none with the other side off the field (#459), the unified seat instruction (promptv2/v3); #417 (main 404505390, g1-6): any non-negative kp / kd clipped at the stability bound (no gain caps), Unitree's deployment gains as the default, the joint sensors' noise (seeded by the match seed, both robots alike), G1 action latency 0; hidden seeds as registered for g1tt-8
- g1tt-8 (2026-10-28): finite termination bounds (the wall-cap check): a point is decided at most 30 s after its serve opens (D15), at most 16 points with lets (D8, was 40), [termination], the agent time limit 13300 s; play as g1tt-7
- g1tt-7 (2026-10-28): the opponent receives a service from a deeper stance (0.43 m behind the end line, 0.15 m to its backhand side) and draws its mixed choice once a ball: GPT-6 Sol's low long service ran into B's body at every level
- g1tt-6 (2026-10-28): the reference player draws from the seed (its serves and a mixed choice within 0.03 of the best option, as the opponent's levels): the duel of two references depended on nothing but the first server, so the fairness check's 40 duels were 2 matches (stage 4: seat A 40/40)
- g1tt-5 (2026-10-27): the learned striker (reference and opponent alike) fine-tuned under the sport's interface (1-step delay, the arbiter's target saturation, real self-collision hulls, short times to contact): g1d it200
- g1tt-4 (2026-10-27): level 1 re-plans (4 plans, 0.06 s) over the full aim and speed sets: GPT-6 Astra's low long service alone beat g1tt-3's L1 (simple- baseline gate; screen/hooks.py astra_serve)
- g1tt-3 (2026-10-27): the opponent's capability-aware stroke choice (rallyplan.py with the striker's measured capability g1tt_capnet.npz), the recalibrated levels 1-3 (L3: declared truth TP1) and a BOSS level 4 (declared truth TP2), seeded mixed choices and serve orders
- g1tt-2 (2026-10-27): the opponent at platform parity (core 0.4.7): its commands (the striker's targets, the toss, the service's stroke, its rally decisions) take effect at the seat's D + L after the state they answer, its ball through the seat camera's latency 6 (was 5); rally decisions planned in their own process (sim/opp_worker.py) and returned through Match.platform_commands
- g1tt-1 (2026-10-21): the first G1 configuration on the new framework: the venue of sports/tabletennis wallclock-15 (ball, table, net, ball-table and ball-blade pairs), two G1s on the robot library's open-control arbiter, the referee of duel-wallclock-12, D13 0.3 m, D14 (the service zone), the peer opponent L1-L3
