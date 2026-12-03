# beachvolleyball: 2 v 2 beach volleyball by Unitree G1 humanoids

Two Unitree G1s a side (the robot library's `bodies/unitree_g1`: Unitree's motor curves and limits) play beach
volleyball on sand in real time: an 8.4 x 4.2 m court, a 1.56 m net and the official ball (0.27 kg), in an outdoor
centre court by the sea (`scenery.py`; an indoor arena for robustness tests). The rules are the FIVB Official Beach
Volleyball Rules 2025-2028 with the deviations D1-D14 of `sport.toml`. The released tasks are the Engineer track's
(low level): `match` against a scripted pair (levels L1-L3), `duel`, and the persistent duel. Current revision:
`beachvolleyball-35`.

## Tasks

The committed Tasks of this sport, all on the Engineer track, and the board each one is ranked on (README,
"The 18 sports"). An unranked variant plays the same way, but no board ranks it.

| Task (directory under `tasks/`) | Task key | Board |
|---|---|---|
| `beachvolleyball-duel-engineer-persistent-standard` | `beachvolleyball-duel-engineer-persistent` | Continual board |
| `beachvolleyball-duel-engineer-standard` | `beachvolleyball-duel-engineer` | Episodic board |
| `beachvolleyball-match-engineer-standard` | `beachvolleyball-match-engineer` | unranked variant |

One match with the built-in reference player in every seat (Docker; machine and images: docs/QUICKSTART.md):

```bash
./eo run --task beachvolleyball-duel-engineer --entry oracle
```

A Continual series on a persistent Task: `./eo series` (tools/continual/README.md). Athlete-track Tasks
(the skill layer, unranked) are not committed; `python3 tools/generate.py ensure <task key>` writes one into
`build/tasks/` on demand.

## Rules and formats

- **Court and net** (D7): the official court is 16 x 8 m, the net 2.43 m (men) / 2.24 m (women). Receiving sets the
  court's size: under the official service rule the upper-bound receivers (`b9.py`) receive 56 of 100 legal services
  on 0.7 x 12 x 6 m and 44 on 0.8, so the court is 0.7 x 12 x 6 = 8.4 x 4.2 m. The net is scaled by standing reach:
  2.24 m x 1.53 m (a G1) / 2.2-2.3 m (a player) = 1.49-1.56 m, the top taken; antennae 0.8 m above it.
- **Ball**: drag in the match's wind (horizontal, uniform, 0-5 m/s, read from two windsocks); it meets palms, bodies and
  the net by an impulse law outside MuJoCo (`impact.py`) with the effective mass at the contact (0.34-0.66 kg for a
  palm in a stroke, 5-12 kg with a wrist on its stop; the robot gets the opposite impulse). Before the service it rests
  on the server's palm until it leaves it (`world.py` carry).
- **Play**: three hits a side, no double contact, a hit longer than 0.2 s is a catch (FIVB 9.2.2), no blocking or
  attacking the service, no reaching over before the opponent's attack hit, net touch (the whole net is judged), the
  crossing space (D2: touching an opponent robot in the opponent's space, or standing in the opponent's court within
  1 m of the ball at its hit, is a fault), in and out.
- **Service**: 5 s from the service zone, one service a point (a fault loses it), legal as in the official rule (over
  the net inside the antennae, into the court; no apex minimum, no service line: D12). Services go in turns of two
  points a side (D14) whoever wins the rallies. The coin toss drawn from the seed decides who serves first (FIVB 7.1).
- **Set**: one set to 15 (2 ahead), sides switched every 5 points, at 16-all the next point wins (at most 17:16). A
  rally lasts at most 15 s from the whistle (D6). After each rally a 25 s debrief; a missing review is recorded and
  never loses (D13).
- **Falls** (D11, the fall rule of every G1 sport): the pelvis below 0.45 m, the trunk tilted over 60 degrees, or over
  82 N on the parts other than the feet for 0.1 s. A fall is no fault; a robot not up within 3 s is stood up where it
  lies.
- **Timing**: real time (slowdown 1); the robots' physics step 2 ms (5 per 10 ms control step) with elliptic friction
  cones, the ball's 1 ms; 2 h of preparation.
- **Score**: `point_share`, the side's share of the set's points.

| Format | Seats | What |
|---|---|---|
| `match` | A | you command both robots of side A against the scripted pair at level 1-3 |
| `duel` | A, B | two coaches, each commanding its side's two robots |
| `team` | A1, A2, B1, B2 | one seat per robot, a team channel per side (no released task) |

| Task | Format |
|---|---|
| `beachvolleyball-match-engineer-standard` | `match`, levels 1-3 |
| `beachvolleyball-duel-engineer-standard` | `duel` |
| `beachvolleyball-duel-engineer-persistent-standard` | `duel`, persistent (program and notes carried between matches) |

## Interface

The skill API is `hit` (`skill_api.py`). The release has only the low-level (Engineer) tasks; the high level stays in
the code (the goldens replay it) and no task of it is generated.

- **Low (Agent as Robotics Engineer)**: open robot control. The players' robots run on the robot library's
  `OpenArbiter` (`bodies/control/opencontrol.py`): the platform's gains by default, or a command's own `kp` / `kd` (any
  value >= 0, clipped at the simulator's stability bound) and feed-forward `tau`. No walking policy is given
  (`[seat.low] policies = []`): the legs are the player's program's from every placement. The program sends `joints`
  (all 29 targets, or the 17 of waist and arms) and the arbiter's `plan`; `walk`, `walk_plan` and `release` are
  refused. No skill is given (no `hit`, no walking to a goal, no toss: the server's arm tosses the ball off its palm).
- **High (Agent as Athlete, not released)**: `move`, `hit`, `toss`; the platform walks the robot (`navigate.py`) and
  swings the arms (`plan.py`, with the stroke library `strokes.py` above 5 m/s).
- **Observation**: the robots' head cameras only, as on the real G1 (the D435i colour camera, 424 x 240, 69.4 x 42.5
  degree field of view, tilted 30 degrees up), delivered 2 control steps (20 ms) late; the robots' own state; the
  situation and score. See `[observation]` and `[spec]`.
- **Toolkit** (`seat/toolkit.toml`): the robot model (`seat/g1_robot_only.xml`), the robot library's code, the IK
  library, robot-only physics (`seat/lib/robot_sim.py`), the practice service's client (`seat/lib/practice.py`), and
  the GPU training kit (`docs/gpu_training_kit.md`) with the robot twin (`seat/g1_twin.xml`, `seat/g1_chain.json`),
  the court twin (`seat/court_gpu.py`: four robots, net, sand, referee) and the ball twin (`seat/ball_gpu.py`,
  `seat/ball_shots.py`).
- **Practice** (D1): practice worlds run next to the simulator: opponent `none` (your two robots and a ball launcher),
  `practice_player`, or in the duel `self`. Never the scripted pairs. The practice sandbox and service hold the public
  files only (`[package]`).
- **Hit diagnostic**: a player's own `hit` is optional, evaluated after the match on requests (the public practice requests in this release)
  and with our reference strategy (`lowlevel/`), and not scored.
- **Oracle**: `builtin_players.OpenReference` (it walks by its own navigation copy and hits by our reference skill).
- **B9** (`b9.py`): the upper-bound receivers against legal services: the scripted pair at its best on the platform's
  runner, each block chosen, aimed and corrected until 0.15 s before the contact by previews of the robot's own solo
  world; 56 of 100 legal services received on the 8.4 x 4.2 m court.

## The platform's players

**The scripted levels** (`scripted.py`, `[formats.match]`): the official levels are L1 < L2 < L3. Each level's robots
are G1s like yours: their commands go through the same open-control arbiter as rows of joint targets, at the same
10 ms step, taking effect no sooner than yours; their legs run on the platform's running policy (`runner/`). They play
from a platform seat and see the world 2 steps late.

- **L1 and L2 are peers** (`peer.py`, asymmetry BP1): no image is drawn; each sees the ball as the camera reference
  does: the true position plus Gaussian noise per axis, sigma = s x C x (d / 10 m)^Q (C = 0.010, 0.004, 0.022 m for x,
  y, z; Q = 2, 1, 1; s = 0.25), occasional misdetections, missed looks, the camera latency, fitted by `fit_eyes.py` to
  the camera reference's estimates of 240 legal services. They read the wind off the windsocks with an error and never
  see the other side's robots (the navigator steps around robots by their true positions).
- **L3 is privileged** (`privileged.py`, asymmetry BP2): it knows the true ball and wind, your robots' true state and
  your commands in force, so it starts for your service once your server's arm plan is in force and sees where a hit
  under way sends the ball. It serves at the receivers' weak spots and attacks the open space.
- **Every level** receives a service with the same trained receiving policy (`receiver/receiver_g1.npz`: a 50 Hz
  network trained in mjlab, waiting staggered 1.47 m and 2.94 m off the net), then plays the second touch with a
  second trained policy (`receiver/second_g1.npz`), then the planner's active block. The levels differ in reaction
  (0.25, 0.20, 0.15 s), the second-touch error (L1 0.07 m, L2 0.05 m, L3 none), touches (L1 one), aim error (3.0,
  1.2, 0.6 m) and services (`serves.json`; L3's flat, fast `serves_fast.json`).

**The practice player** (`[devworld.practice_player]`, `practice_player/`): our strongest program at its interface,
in its own container, never an official level. `practice_player/strong.py` rewrites the open reference's play into its
own files (`pp_hit.py`, `pp_strokes.py`, `pp_runner.py`, `pp_receiver.py`, its own stroke table, services, running and
receiving policies) and plays on its side's true ball and wind (declared `truth_state`; it draws no images). It
imports none of the private files. The variant `camera_partner` (`partner.py`, `partner_eyes.py`, `partner_body.py`)
is the earlier, weaker camera-only partner. `platform_levels = [21]` is a re-test-only level at which the platform
seat plays the practice player (`plugin.py` `PPProgram`); it is never offered to a seat.

## Levels and their calibration (revision 35)

Revision 35 keeps three official levels: L1 = revision 34's level 1, L2 = its level 3, L3 = its level 4 (privileged).
Revision 34's level 2 is dropped because it does not separate from level 1. Head to head (`levels.py MINE THEIRS
SEED... --low`: two scripted pairs, each pair on each side on every seed; seeds 9401-9430; Wilson 95 % intervals):

| Pair (revision 34 numbers) | Games | Higher level wins | Rate [95 %] | Points |
|---|---|---|---|---|
| level 2 v level 1 | 60 | 36 | 0.60 [0.47, 0.71] | 856 : 798 |
| level 3 v level 1 (L2 v L1) | 20 | 18 | 0.90 [0.70, 0.97] | 297 : 213 |
| level 3 v level 2 | 20 | 15 | 0.75 [0.53, 0.89] | 283 : 248 |
| level 4 v level 2 | 20 | 20 | 1.00 [0.84, 1.00] | 300 : 205 |
| level 4 v level 3 (L3 v L2) | 20 | 18 | 0.90 [0.70, 0.97] | 298 : 190 |

The reference (truth perception, `reference_check.py LEVEL truth low`, seeds 9301-9320) and the practice player (its
default mode, `screen/pp_strength.py`, seeds 9301-9320) against the levels:

| | L1 | L2 | L3 |
|---|---|---|---|
| reference wins | 12/20, 0.60 [0.39, 0.78] | 4/20, 0.20 [0.08, 0.42] | 0/20, 0.00 [0.00, 0.16] |
| reference points | 281 : 258 | 227 : 291 | 155 : 302 |
| practice player wins | 17/20, 0.85 [0.64, 0.95] | 8/20, 0.40 [0.22, 0.61] | 5/20, 0.25 [0.11, 0.47] |
| practice player points | 293 : 221 | 223 : 249 | 220 : 287 |

Both win rates fall with the level. At revision 32 every simple baseline (`baselines.py`: fixed, random, reflect,
middle) lost all its matches to L1 (0/20 on seeds 1-20, with the true state and with cameras).

## Camera-only win (stage 5)

`tools/check` stage 5 wants evidence that a player seeing only the head cameras can win. The camera reference won 0 of
5 against L1 at revision 33 (9:15, 10:15, 9:15, 13:15, 5:15), so one model match against L1 was played and registered
in `sport.toml` `[[reference.camera_wins]]`:

| | |
|---|---|
| Match | `beachvolleyball-match-engineer-standard`, L1, seed 1, side A serves first, x1, revision 33; seat 16 vCPU, 32 GiB, half an RTX PRO 6000 |
| Player | Claude Opus 5.5 (a Claude Code subscription seat), the release configuration: nothing given, joints only, head cameras only |
| Result | 16:14 for the player, valid (replay identical, 20890 acts all on time) |
| Preparation | 1146 s of 3600 s; 84 model calls; the program changed 4 times during the match |
| How the points went | every one of the 30 points went to the serving side: the player won all 16 of its services (9 landed in L1's court, 5 L1 hit out, 1 L1 double contact, 1 off the antenna), L1 all 14 of its own |

The win shows that a camera-only program can score and finish a valid set against L1. It does not show that it can
receive L1's serve: no serve was received in this match.

## Files

| File | What it is |
|---|---|
| `sport.toml` | rule book and deviations, formats, modes, the low level's seat, observation, rule constants, tiebreaks, exploits, players, levels, tasks |
| `plugin.py` | the match (rallies, score, service order, falls), observation, cameras, action layers, the high level's lowering |
| `robot.py` | the G1 for this sport: the library's G1 plus the palms, contact bits, the head camera's tilt; writes `seat/g1_robot_only.xml` |
| `world.py` | four G1s and their arbiters in MuJoCo, the ball's events, the platform's runner (`World.give`) |
| `court.py`, `impact.py`, `aero.py`, `wind.py` | the court, the ball's flight and contacts, drag, wind |
| `referee.py` | a rally's rules, one function each; the fall rule |
| `waiting.py` | commands waiting for their control step |
| `navigate.py` | walking to a goal: the high level's `move` and the scripted pair's (private) |
| `plan.py`, `planproc.py` | the arm chain's kinematics and IK, the high level's lowering (private); the scripted pair's planner in its own process |
| `strokes.py`, `strokes.npz`, `strokefit.py`, `strokes_opt.json` | the stroke library and its regeneration (private) |
| `serves*.json`, `servefit.py`, `servefit_brace.py` | the scripted pair's and the reference's services and their regeneration (private) |
| `skill_api.py` | the `hit` contract |
| `tactics.py` | the players' helpers: flight, launch, palm, stance, block, stroke choice (private) |
| `scripted.py`, `peer.py`, `privileged.py`, `fit_eyes.py` | the scripted pairs L1-L3, the peer levels' sight and its fit (private) |
| `runner/` | the platform's running policy for the scripted pair's legs (private; `runner/README.md`) |
| `receiver/` | the levels' trained receiving and second-touch policies, their bench and training (`receiver/train/`) |
| `builtin_players.py` | `Reference` (camera-only), `OpenReference` (the low level's oracle), `Random` |
| `practice_player/` | the practice player and its `camera_partner` variant (own container; never in the seat or the practice tree) |
| `lowlevel/` | the hit diagnostic: `evaluator.py`, `practice_world.py`, the reference and boundary skills, `cases/` |
| `seat/` | the toolkit manifest, robot model, robot-only physics, practice client, the GPU kit's robot, court and ball twins with their parity scripts |
| `scenery.py`, `scene/` | the venue's looks (nothing collides) |
| `camera_lod/` | camera-only simplified meshes for the players' cameras (`[observation.camera_lod]`, `camera_lod/NOTICE.md`) |
| `b9.py` | the B9 test: the upper-bound receivers |
| `levels.py`, `reference_check.py`, `baselines.py`, `sensitivity.py`, `fast.py`, `audit.py` | checks: levels head to head, the stage-5 reference match, simple baselines, capability sensitivity, true-perception fast mode, the physics audit over the goldens |
| `screen/` | screening hooks, the practice player's strength (`pp_strength.py`, `pp_duel.py`) and its offline tables |
| `drill.py`, `drill_feeds.json` | training-ground drills: capability diagnostics with the final program, reported apart from the match |
| `grade.py` | reward fields from final.json |
| `tests/` | one test per exploit and B9, the drills, the GPU kit, the planner's speed, the re-test level, series statistics, the spec leak check |
| `golden/` | golden replays (per case `episode.jsonl.gz` + `expected.json`) |
| `series_stats.py` | the persistent series' statistics |
| `retest.toml`, `retest_metrics.py` | the checkpoint-evaluation configuration and metrics |
| `seed_commitments.json` | public commitments of the hidden seed set |
| `fullload.json` | full-load measurements |

## Running the checks

```bash
PYTHON=python3.12 tools/check beachvolleyball                    # every stage (MuJoCo 3.3.7, as the simulator image)
python3 -m core.testkit tests sports/beachvolleyball/plugin.py   # generic tests + the exploit tests
python3 tools/golden.py replay beachvolleyball                   # golden replays
python3 tools/play_local.py beachvolleyball --format match       # one in-process match of the built-in players
```

An in-process match takes minutes (four G1s, two seats' camera tiles).

## Revision history

- beachvolleyball-35 (2026-11-06): exactly three official levels: L1 = level 1, L2 = the former level 3, L3 = the
  former level 4 (privileged); the former level 2 dropped; each level plays as before.
- beachvolleyball-34 (2026-11-05): preparation 2 h (agent time limit 10400 s); the seat texts made true to the code.
- beachvolleyball-33 (2026-11-04): L1's second-touch error 0.07 m; preparation 1 h.
- beachvolleyball-32 (2026-11-03): the low level's `release` command removed.
- beachvolleyball-31 (2026-11-03): L1's second-touch error 0.05 m.
- beachvolleyball-30 (2026-11-03): the GPU kit's court and ball twins; toolkit 4.1.0; the match unchanged.
- beachvolleyball-29 (2026-11-03): the palms' contact bits set in the XML (before, palms passed through sand, net and
  other robots).
- beachvolleyball-28 (2026-11-03): the trained second-touch policy for the levels and the open reference.
- beachvolleyball-27 (2026-11-03): after a refused receiving plan the next rows continue from the arms' targets.
- beachvolleyball-26 (2026-11-02): the receiver policy's weights c5.
- beachvolleyball-25 (2026-11-02): the levels and the open reference receive a service with the trained receiver.
- beachvolleyball-24 (2026-11-02): L1-L3 see and receive alike, graded by reaction, touches, aim and services.
- beachvolleyball-23 (2026-11-02): head cameras tilted 30 degrees up (the ball in view in 90 % of frames, was 40 %).
- beachvolleyball-22 (2026-11-01): robots' physics step 2 ms with elliptic friction cones; head camera images 424 x 240.
- beachvolleyball-21 (2026-11-01): catch (hit over 0.2 s), touching an opponent robot in its space, standing in the
  opponent's court within 1 m of the ball, blocking the service: faults.
- beachvolleyball-20 (2026-11-01): the coin toss decides the first server in the duel and the team.
- beachvolleyball-19 (2026-10-31): services in turns of two points a side (D14); no walking policy for the Engineer
  seat; the levels as a platform seat.
- beachvolleyball-18 (2026-10-31): the court 0.7 x 12 x 6 m (8.4 x 4.2 m, D7); levels graded by sight.
- beachvolleyball-17 (2026-10-31): the library's vendor armature; no gain caps; practice partner renamed
  practice_player.
- beachvolleyball-16 (2026-10-29): the players' cameras as the real G1's: head cameras only (no sideline or end
  camera).
- beachvolleyball-15 (2026-10-23): the net 1.56 m (D7); the G1 fall rule (D11).
- beachvolleyball-14 (2026-10-23): one set to 15 capped at 16-all; one service a point; rally cap 15 s; debrief 25 s.
- beachvolleyball-13 (2026-10-22): two-hand services refitted on open control for the official rule.
- beachvolleyball-12 (2026-10-22): the official service rule (D12); the player's own gains and feed-forward torques;
  peer levels L1-L3 and level 4.
- beachvolleyball-11 (2026-10-22): end cameras and camera latency; the practice partner; the platform's running policy.
- beachvolleyball-10 (2026-10-22): the two-hand service; blocks aimed at the palm's heel.
- beachvolleyball-9 (2026-10-22): the planner's stroke library; aimed toss; the scripted pair's services.
- beachvolleyball-8 (2026-10-21): the impulse law with effective mass; the ball on the server's palm; a 12 x 6 m court
  with the 2.24 m net; the outdoor centre court.
- beachvolleyball-7 (2026-10-21): the Engineer release: no walking goal at the low level; the platform's skills private.
- beachvolleyball-6 (2026-10-18): open robot control at the low level; the practice world in the practice service.
- beachvolleyball-5: the indoor arena the players see; deadlines in the instruction.
- beachvolleyball-4: the robot library's G1, FALCON, the arbiter.
