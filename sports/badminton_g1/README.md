# badminton_g1: robot badminton with Unitree G1 humanoids

The main badminton configuration of Embodied Olympics (decided 2026-10-21: the Unitree G1 is the unified humanoid body;
`sports/badminton`, a Franka Panda on a gantry, stays as a test bed). Built from the G1 pilot of 2026-10-13..16; taken
over and finished on 2026-10-27 (revision badminton-g1-3):

1. **Physical racket-shuttle contact, no gain.** The strings meet the shuttle by a rigid-body impact (`contact.py`):
   the shuttle (5.1 g) and the robot's effective mass at the contact point (from its own MuJoCo model,
   `1 / (n' J M^-1 J' n)`: arm, racket and body, 0.05-0.3 kg along the face normal) exchange an impulse
   `(1 + e) u / (1/m_s + 1/m)` along the normal, Coulomb friction (0.4) along the face, the robot gets the opposite
   impulse. e = 0.52 at the head centre (falls by 30 % towards the frame). The hittable area is the strings' oval inside
   the frame (half axes 0.085 m across the face, 0.10 m along the shaft; `contact.HEAD_W` / `HEAD_H`, `contact.rim`);
   until badminton-g1-10 it was a 0.10 m circle, whose sides reached the frame's outside edge (17.6 % more area). A resting shuttle leaves at ~1.4-1.5 x the
   head's normal speed. The pilot and the Franka sport used `4 x head speed` (a gain); that is gone. The shuttle has
   the real feather shuttle's drag (terminal speed 6.8 m/s).
2. **One reference opponent at platform parity** (`opponent.py`, style `ref`; format `match`, level 1): a G1 with the
   same racket and skill layer, its decisions taking effect at the seat's D + L, its information the seat's channels
   (below). The same opponent serves the Athlete and the Engineer tracks.
3. **The new framework.** Gen-2 Tasks: formats `match` and `duel`; tracks Athlete (skill layer: `act`, `move`,
   `toss`, `none`) and Engineer (joint layer: `plan` rows for the waist and arms, `walk`, `walk_to`, `release`,
   `toss`); a persistent (Series) variant of the match on both tracks; the practice world with public opponents only
   (`none`: a shuttle machine; `practice_player`: the practice player; `self` in the duel; never the reference opponent).

## Files

| File | What |
|---|---|
| `court.py` | the court at `SCALE` of BWF (0.4), the serve spots (`BMG1_SPOTS`: forehand, the default), the net, the shuttle's flight (drag), the launch solver, the serve's rules |
| `contact.py` | the impact law (`impact`) and its inverse for players (`solve`: the head state that sends a shuttle from v_in to v_out without slip) |
| `robot.py`, `world.py` | one G1 with the racket per MuJoCo model (FALCON on the legs, the library's arbiter); effective mass, impulses, previews, snapshots |
| `rally.py` | the shuttle between the two worlds: flight, the string-plane crossing, the impact |
| `match.py` | two worlds in lockstep, the referee (serve laws, feet rule, faults, scoring, caps) |
| `plan.py` | the swing planner (beach volleyball's, the racket as the tool, the head's full velocity, backswing profiles) |
| `act.py` | the skill layer's lowering: stance, swing, previews and corrections, execution scatter |
| `strokes.py` | the stroke search (contacts on the flight x stances the walk reaches x aims), the serve's options |
| `opponent.py` | the reference opponent (its camera model, its brain, the single-tactic styles of its qualification) and its serve repertoire (`opp_serves.json`) |
| `scene.py`, `perceive.py` | the head cameras' drawing; cork detection and the ray fit |
| `navigate.py`, `waiting.py` | walking (copies of beach volleyball's, byte-identical) |
| `plugin.py`, `skill_api.py`, `sport.toml`, `grade.py`, `builtin_players.py` | contract 2, the skill contracts, the declarations, the grade hook, the camera reference player (the tasks' oracle) |
| `practice_player/refpartner.py`, `engref.py`, `g1kit.py`, `walker_g1.py`, `rl/` | the black-box practice player, the Engineer reference (its own container; never in the simulator or the seat); also the tasks' oracle |
| `practice_player/partner.py` | the skill-layer partner (the practice player before G1FIX round 3; kept for the record) |
| `practice_player/truthpartner.py`, `hardserve.py` | PPTRAIN 11-02: the practice player reading the shuttle's true state (declared, its seat only), the hard-serve variant |
| `practice_player/twinstroke.py`, `rl/g1_twinstroke.npz` | G1PPTWIN 11-03: the practice player (the default): the truth practice player with a rally controller trained in the GPU twin |
| `seat/shuttle_gpu.py`, `seat/shuttle_parity.py` | the GPU twin with the shuttle (seat: `/opt/ro/lib/shuttle_gpu.py`), its parity test against the match world |
| `diag/twin_receive_train.py`, `diag/twin_receive_drill.py`, `diag/twin_receive_replay.py` | G1TWIN's demonstration (platform only, not in the seat): a receive policy trained in the twin, played in the official world, the same serves replayed in the twin |
| `screen/qualify.py`, `screen/reference.py` | in-process matches of two platform brains at the seat's timing (the qualification), the tools/check stage-5 hook |
| `diag/gate.py`, `diag/repertoire.py`, `diag/eyecal.py`, `diag/reachtab.py`, `diag/practice_player_play.py` | the feasibility gate, the serve repertoire, the camera model's calibration, the reference player's reach table, the partner in process |

## Realism (A + B + C)

| Layer | Item | Here |
|---|---|---|
| A | official model | MuJoCo Menagerie unitree_g1 (bodies/unitree_g1 g1-4), 29 joints, the library's self-collision (one pair left out: D9) |
| A | vendor torque / speed limits | URDF efforts and speeds through the library's arbiter and servo (rows past a joint's speed refused) |
| A | armature | the model's uniform 0.01 (bodies g1-4); Unitree's per-motor armature is in draft PR #403 (g1-5): rerun the gate when it lands |
| A | fixed PD | the skill layer's arm gains fixed (kp 150, kd 10); the legs FALCON's; at the joint layer a player's gains within the drivers' caps |
| B | action latency | D = 2 control steps (20 ms); the skill layer's planning budget L = 20 steps; the camera latency 6 steps |
| B | torque-speed curves | Unitree's (unitree_rl_lab), every torque |
| C | shuttle | quadratic drag, terminal speed 6.8 m/s (the feather shuttle's measured 6.7-6.9 m/s); the racket's restitution 0.52 (ESTIMATE, the usual "1.5 x head speed"), friction 0.4 (ESTIMATE) |
| C | execution scatter | the act's delivered state: 5 mm, 0.5 degrees, 2 % (seeded per side) |

## The feasibility gate

Rule (decided 10-25 for the Luna pilot, applied here): an upper-bound receiver returns >= 90 % of the **legal serves**
a G1 delivers and >= 90 % of the **neutral balls** (clears and lifts a G1 hits), each set on its own. Every serve,
neutral ball and return is played in full simulation (`diag/gate.py`):

* **Legal serves**: a G1 server at its spot, the toss 0.35 m above a contact at 0.95-1.10 m, 5 x 7 targets over the
  receiver's diagonal service court x 3 launch families (105 plans per court side), each lowered by the platform's
  act (preview, corrections, scatter); legal = below 1.15 m, upwards, in the service court, the feet within 3 cm.
* **Neutral balls**: a G1 hitter at mid-court meets 60 feeds of the practice machine's distribution with a high shot
  (launch >= 35 degrees) aimed at the back half; neutral = it lands in the receiver's back half.
* **Upper-bound receiver**: the true shuttle state at the hit (reaction 0), the stroke search of `strokes.py`, up to
  120 strokes tried in full on copies of its world; success = the return lands in, no fall, no self-collision warning.
  Serves: from its spot; neutral balls: from mid-court (x = 0).

Serve spots: `court.SPOTS = "forehand"` puts each robot 0.25 m left of the middle of its service court (a right-handed
robot meets contacts 0.3 m left to 0.75 m right of its pelvis). The 10-21 spots (x = +-0.12) left the deep left corner
out of reach: 89.7 % of the left-court serves at x 0.4, 100 % from the forehand spots.

| Court (x BWF) | Legal serves returned (right + left) | Neutral balls returned | Gate |
|---|---|---|---|
| 0.35 | 82 / 87 = 94.3 % (47/50, 35/37) | 118 / 136 = 86.8 % | no |
| **0.4** | **78 / 82 = 95.1 %** (50/54, 28/28) | **133 / 145 = 91.7 %** | **yes** |
| 0.45 | 54 / 57 = 94.7 % (33/36, 21/21) | 109 / 119 = 91.6 % | yes |
| 0.5 | 38 / 44 = 86.4 % (25/31, 13/13) | 113 / 133 = 85.0 % | no |
| 0.4, the 10-21 spots | 74 / 81 = 91.4 % (39/42, 35/39) | - | - |

The court is x 0.4: it passes with the same margins as x 0.45 and gives fewer unreturned serves in matches (below).
Per stroke tried, the upper bound succeeds 10-25 % of the time: most tries are refused by the planner (no reachable
pose with that face) or go into the net; it needs many tries, which is what separates it from a real player.

## The reference opponent

What it sees (core 0.4.7 parity; sport.toml [[asymmetry]] OP1, [parity] checked): its own robot and what it heard (at
once, as a seat), and a **camera model** of the seat's head cameras: the same poses, field of view and 6-step latency,
the frame of every 20 ms; the cork projected into each camera where perceive.detect would find it, with the detector's
pixel error drawn from its measured distribution and its misses at the measured rate (`diag/eyecal.py`: 739 corks in
view in rendered frames, 0.7-4.5 m away: p50 |error| 0.07 / 0.12 px, p90 0.35 / 0.77 px, 2.2 % missed); the rays fit
by perceive.Tracker, refit without the rays it misses most (the plain fit's p90 error 0.3 s ahead was 1.1 m with these
errors, the refit's 9 cm). OP1: the misses are drawn at the measured rate, not where a robot or post hides the cork.

What it does: a decision at its first fit, again 15 steps later and once more 45 steps before the planned contact (a
later plan replaces the last only if its rehearsal lands in); the contacts its walk and arm reach in time
(`strokes.candidates`), aims ordered by the other robot's time to reach the landing point (its forehand reach 0.75 m
right / 0.3 m left / 0.6 m forward / 0.3 m back, then walking 0.38 m/s sideways, 0.7 m/s forward, 0.5 s to start)
against the shot's flight time, each candidate lowered by act.lower and rehearsed on a copy of its robot against the
shuttle as it sees it (up to 3); serves from the repertoire of legal gate serves at this scale, the one the receiver
needs the most time to reach (high or short, whichever is harder to reach; only serves with 12 cm over the net and 10 cm inside the lines
in the gate); aims inside the lines (x 0.55, y 0.38-0.75 of the half); after each of its hits, serves included, it
walks back to 0.25 m left of the middle, 0.35 of the half length from the net.
Its decisions take effect at the seat's D + L (22 steps; at the joint layer, where L = 0, it keeps 22: a handicap).

**Qualification (not passed yet).** In process (`screen/qualify.py`: both sides platform brains at the seat's timing
and camera model, x 0.4, 6 seeds x both first servers = 12 matches a row; challenger's wins of 12):

| Challenger vs the reference | Challenger wins | Challenger's point share | Serves unreturned | Hits a point (mean / max) |
|---|---|---|---|---|
| safe: high serves, high central shots | 10 | 0.58 | 41 % | 1.7 / 4 |
| corner: high serves, always the other's backhand deep corner | 9 | 0.57 | 37 % | 1.9 / 6 |
| deep: high serves, deep corners | 6 | 0.51 | 41 % | 1.9 / 7 |
| shigh: the reference's aims, high serves only | 6 of 11 | 0.49 | 36 % | 2.0 / 5 |
| sshort: the reference's aims, short serves only | 5 | 0.46 | 34 % | 1.9 / 6 |
| short: short serves, net shots | 0 | 0.39 | 38 % | 1.8 / 6 |
| the reference itself (mirror) | 8 | 0.51 | 38 % | 1.9 / 5 |
| the reference reading the true state (diagnostic) | 12 | 0.73 | 30 % | 2.0 / 7 |

The reference beats only the net-shot player; placement costs it errors (15-23 points given away in 12 matches,
against 1-2 by the safe player) and gains little, since what the other robot cannot reach a central ball misses too.
Reading the true state wins every match: perception is the largest single factor. Failed defences (reference
mirror): 40 % "the stroke rehearsed in but missed the real shuttle" (the camera fit), 36 % no stance or pose reachable
in time, 16 % no stroke the planner could lower. Next round: a reference built on the safe style.

## The practice player

Since G1FIX 11-02 (Chi: "the practice player is the agent's model to learn from") the practice player is the
platform's strongest program, the Engineer reference (`practice_player/engref.py` with `walker_g1.py`, `rl/` and its
own helpers `g1kit.py`; `refpartner.py` adapts it to the practice player's interface): the joint layer, the trained
walking policy, the canned stroke library, the receive planned from the server's toss, a random legal serve each
point. It plays robot B of a practice world at the joint layer (sport.toml [devworld.practice_player]: level low,
every 2 steps, 2 CPUs of its own) in its own container, a black box to the seat; the same files make the Engineer
task's oracle (generate.py copies them flat into solution/). Both duel seats meet the same practice player; the
duel's opponent is the other model. Measurements: screening/g1fix_1102_zh.md.

Receive (G1RECV 11-02, Chi's D-g1reach-a/b): the reference asks for a receiving stance per service court (the
`stance` command; right court +0.15 / +0.3 m from the spot, left court -0.05 / 0) and receives the other's serve
standing still with a short swing of the waist and right arm (`rl/g1_recv.npz`: 385 swings of 0.14-0.55 s from the
ready posture to the contact, rebuilt from G1REACH's demonstrated returns of legal serves, screening/g1reach_1102_zh.md,
by screening/g1recv_1102_data/kit/recvlib.py; per swing the rows, the contact row, the shuttle's point and velocity at
the contact from the pelvis, the face, the head velocity, the Jacobians and its demonstrated return). The fitted flight
picks the swing whose contact point it passes nearest (within 0.10 m, the head moved onto it by the arm) and whose
return lands in, timed to the flight; with none, or when the walk to the canned stroke's stance is in time (the slow
high serves), the walker and the canned strokes as before. Only swings that turn the waist at most 11 rad/s are used
(faster ones spun the robot about its feet after the contact); 8 steps after the contact the walking policy takes the
legs and waist.

Since PPTRAIN 11-02 the practice player plans every shot from the shuttle's true position and velocity
(`truthpartner.py`: the Engineer reference's own planner on the true flight in place of its camera fit; serves,
walking and strokes unchanged). The practice world gives this truth to the practice player's seat only
(`state.robot.practice_truth`, sport.toml [devworld.practice_player] truth_state, stated in the practice note), never
to a seat; as HSL's practice player reads the ball. It returns 64.9 % of the 11-01 match serve types (47.2 % with its
cameras) and won 26 of 26 practice-world games against the camera reference. The G1FIX practice player
(`refpartner:RefPartner`) and the hard-serve variant (`hardserve:HardServePartner`) stay selectable in sport.toml.
Measurements: screening/pptrain_badminton_g1_1102_zh.md.

Since G1PPTWIN 11-03 (Chi: "the practice player is the strongest program we have") the practice player plays its rallies
with a learned controller (`twinstroke.py`, `rl/g1_twinstroke.npz`; sport.toml player `twinstroke:TwinStrokePartner`,
every control step): from the serve's delivery (receiving) or 0.3 s after its own serve to the end of the point, an MLP
reads the robot's state, the racket and the shuttle's true state with its predicted descent through 0.7 / 1.1 / 1.5 m,
and sets the right arm, an offset of the waist and an offset of the pelvis target; the walking policy (`walker_g1.py`)
drives the legs towards that target with the Engineer reference's position controller. Placement, the receive stance
and its serves stay the truth practice player's. It was trained with PPO in the GPU twin with the shuttle
(`seat/shuttle_gpu.py`; `diag/pptwin_train.py`: legal serves to both courts incl. measured G1 serves, rally shots and
its own returns mirrored, rallies of several strokes) and measured in the official world (`diag/pptwin_games.py`,
`pptwin_recv.py`, `pptwin_record.py`, `pptwin_agg.py`). One control call takes about 1 ms (p99 about 2 ms) on a CPU.

Retest-only opponent levels (GROWTH2 11-04; sport.toml [devworld.practice_player] platform_levels = [21, 22]): the
growth re-test plays a frozen program of format match against the practice player instead of the reference G1, with
RCB_LEVEL = 21 (the truth practice player, `truthpartner:TruthPartner`: the "strong" tier) or 22 (`twinstroke:
TwinStrokePartner`, the default practice player: the "strongest" tier). The levels are not in [formats.match] or
[official] levels, the seeds, the instruction, RULES or `/spec`; the world refuses them in format duel. The opponent
(`opponent.PartnerOpponent`, opponent.py's PARTNERS) plays robot B at the joint layer as its practice world runs it:
the view of its seat (`Match.partner_view`: its robot's whitelisted state with `practice_truth`, no images, as
realtime_images = false), a decision every `every_s` of the class (21: 20 ms, 22: 10 ms) while a point is in play,
its act body checked by the joint layer and applied at the boundary where the world has it (L 0). Where the core waits
for the platform (core/local.py, synchronous worlds) it runs in the world's process, deterministic; in a real-time
world in one process of its own pinned to the platform seat's CPUs ([platform_seat] cpus = 2, RO_PLATFORM_CPUS), the
world never waiting for it. With these levels declared, tools/sportlib.py copies `practice_player/` into the simulator
directory (private_official: never in a practice sandbox or a seat).
In the official world it returns 122 of 129 serves of the 11-01 match serve types (the truth practice player 58) and
88 % of 285 measured G1 serves (58 %); against the camera reference it won 32 of 32 practice-world games with a point
share of 0.86 (the truth practice player 0.73, paired +13 points), returning the third stroke 91 % of the time (65 %);
it won 32 of 32 games against the truth practice player (353:133). Measurements: screening/pptrain_g1twin_1103_zh.md.
`truthpartner:TruthPartner` stays selectable.

The skill-layer partner (`practice_player/partner.py`, v2 G1FIX: its own toss tracking, a stroke-variant ladder, a
high/deep and a short/flat legal serve) is kept for the record: 23.2 % of the 13 match serve types returned, 96.3 %
legal serves. The first server in a practice world alternates with the practice seed (/new `first` chooses).

## Scene drills (/set)

In a practice world with opponent `none` (the shuttle machine), `/set` (`game practice set`, or a world's `set` in
`/opt/practice`) queues receive scenes, one per point, so a seat drills receives without playing whole points
(Chi 11-02): the opponent's serve of a kind (`high`, `flick`, `drive`, `short`; from its service position, hit
1.10 m high, solved to the landing you give or the kind's depth of your service court) or any shuttle state
(`launch`: position and velocity, e.g. a mid-rally shot), with your robot placed at a `stance`. A world with scenes
runs until closed (no game end); after the queue the machine's own feeds resume. The text is sport.toml
`[devworld] set`; `test_practice_set_drills_50_receives` drills 50 (2.6 s simulated per drill; about 0.2 s wall
without images, about 2 s with the reference receiving on its cameras).

## GPU training kit: the twin with the shuttle

The Engineer seat's GPU kit (`docs/gpu_training_kit.md`) has the official twin of the G1 with its racket
(`seat/g1_badminton_robot_only.xml`, `seat/g1_badminton_chain.json`, `bodies.gpu.twin.GpuTwin`) and, since G1TWIN
(11-03), the shuttle in it: `seat/shuttle_gpu.py`, in the seat as `/opt/ro/lib/shuttle_gpu.py` next to `court.py` and
`contact.py`, whose constants it reads (nothing copied).

| Part | What it does | As in the match |
|---|---|---|
| `ShuttleTwin` | `GpuTwin` with a shuttle per world: `launch(ids, p, v)`, `step(rows, ...)`, then `event`, `hit`, `ret`, `d_min` | `rally.Shuttle.substep` / `_check_hit` / `step_all` |
| flight | gravity and quadratic drag, 1 ms semi-implicit Euler, two steps after each 2 ms physics step | `court.sh_step`, `court.SHUTTLE_DT` |
| contact | the string plane (the racket site's x axis) interpolated between physics steps, crossed inside the strings' oval (`contact.rim` <= 1: `HEAD_W` across, `HEAD_H` along the shaft); the racket's velocity `J(point) qvel`; the effective mass along the normal and the slip from MuJoCo Warp's factorised mass matrix; the impact law; the opposite impulse on the robot | `rally._check_hit`, `world.effective_mass`, `contact.impact` |
| net, floor, body | below the net top between the posts or outside the posts; the floor; the robot's collision geoms (MuJoCo Warp's ray cast) | `court.net_cross`, `rally.Shuttle.substep` (mj_ray) |
| lines | a hit's return flown to its end at once (`fly`, float64, one Warp kernel) and judged | `court.Court.in_court` |
| `ShotSampler` | legal serves into a service court (from the server's spot, hit below `SERVE_MAX_Z`, upwards) and rally shots into your half (landing areas as arguments: deep, short, wide), kept by their exact flights | `court.Court.spot` / `in_service`, Law 9.1 |
| cross-world state transfer | `hit['p_out']`, `hit['v_out']`, `hit['time']` (a world's shot and its time), `advance` (flown on), `mirror` (to the other half), `launch(ids, p, v, at_step=k)` (the incoming shuttle of any world at its control step k): one world's return is another world's incoming shot | the match's two worlds share one shuttle (`rally.to_side`) |

Parity (`seat/shuttle_parity.py`, `tests/test_gpu_kit.py test_shuttle_parity`): the twin against the match's own code
(`world.World` in the joint mode + `rally.Shuttle`, MuJoCo 3.3.7) from the same initial conditions: incoming flights
(landing point, flight time) and random swings of the waist and right arm meeting aimed shuttles (hit or not, contact
point, off-centre distance, effective mass, outgoing velocity, the return's landing and judgement). The numbers:
`sport.toml [seat.low.train_kit]` notes (they go into the Engineer tasks' instructions) and the G1TWIN report.

The robot is the full 29-joint G1 of the official twin (legs, waist, arms). Not in the twin: the referee, the score and
the serve sequence, the opponent robot (shots come from `ShotSampler`, another world's shot or your own launch states) and the head cameras (the twin gives the shuttle's true state; the match program sees it
only through its cameras).

## Revision history

What each `sport.toml` revision changed (moved here from sport.toml's comments on 11-04, BLACKBOX: the seats' practice
trees carry sport.toml, so it names no detail of the platform's players).

- 12 (G1HAND 11-04, Chi): the right rubber hand is no longer drawn (the racket's grip ran through its fingers); the racket sits on the wrist's end face in an adapter (a flange and a clamp sleeve, scene.py racket_adapter). Drawing only (the players' head-camera images and the spectators' video): the hand had no collision geom and no mass of its own (its mass stays in the wrist_yaw_link's inertial), the adapter has neither; the physics, world.py's model and the GPU twin are unchanged
- 11 (GROWTH2 11-04): format match takes the retest-only opponent levels 21 / 22 (the practice player as the opponent: "The practice player"); level 1 and every task unchanged in play
- 10 (RACKET 11-04, Chi): the strings are the oval inside the frame (racket.xml ellipsoid 0.085 x 0.10 m; the hit test contact.rim <= 1 in rally.py and the twin), was a 0.10 m circle (the drawn strings a box) reaching the frame's outside edge
- 9 (G1PPTWIN 11-03, Chi): the practice player plays its rallies with a controller trained in the GPU twin (twinstroke:TwinStrokePartner, every control step; screening/pptrain_g1twin_1103_zh.md)
- 8 (G1GATE 11-03, Chi via the coordinator): the Engineer reference (the oracle and the practice player) waits between shots 1.70 m from the net (was 1.45 m) and turns back to face the net twice as fast (practice_player/engref.py HOME, YAW_K): the gate drill's back-move feeds and wide returns. The toss for service follows BWF Law 6 (D7): a coin toss drawn from the match seed (plugin.toss_winner; as curling's hammer and billiards' break), its winner chooses to serve or receive first ({'type': 'service'}; default: serve); before, the side named first always served
- (PCAM 11-03, same revision:) every practice world observes its task format's keys (opponent_level in format match only; before, it followed the world's seat count); with core 0.5.21 every practice world draws the match's every-step camera (2 x 480 x 360, latency L)
- 7 (OURGAPS 11-03, Chi via the coordinator): the match's 400th hit ends the rally (a let) and the match at once (match.py _hit_cap; before, MAX_HITS was checked only at a point's end, so a rally had no finite length); [termination] declared from the rules; [safe_action] declared per track
- 6 (PPTRAIN 11-02): the practice player reads the shuttle's true state (declared: [devworld.practice_player] truth_state; truthpartner:TruthPartner); the variant hardserve:HardServePartner selectable
- 5 (G1FIX 11-02): the practice player receives (its own toss tracking, early flight fit, re-planned acts) and serves a legal normal / hard rotation, the practice world's first server alternates with the practice seed, and the Engineer reference plans its serve receive earlier (the other's toss tracked from its cameras, the serve's launch prior, its first fit from 2 frames, no walk home before it);
- (D-exg1, Chi 11-02, same revision:) the Engineer reference serves a random legal serve each point; the referee calls shuttles outside the net posts (13.3.2), service positions at the ready step (9.1.3) and shuttles touching a body (13);
- (D-g1fix, Chi 11-02, same revision:) the practice player is the Engineer reference, which anticipates a serve from the toss, has 0.6 / 0.7 x strokes and draws from 30 measured legal serves (12 right / 18 left) scattered per serve;
- (D-g1reach, Chi 11-02, same revision:) the receiver chooses its stance within its service court (stance, Law 9.1.3), and the Engineer reference receives serves with short swings (0.14-0.44 s, rl/g1_recv.npz) from a chosen stance per court
- 4 (G1B1 11-01, the v0.1 release candidate): the Engineer track "nothing given" (Chi 10-30 / 10-31: the joint layer's G1 has no walking policy, walking or hold service, plan rows for all 29 joints saturated at the limits, no lifting within a rally (D10 rule D), one GPU per seat, 2 h of preparation, x1) and the pelvis gyro in the pelvis frame (d999f9b12 / #487: it changes what the Engineer observes); the skill layer unchanged.
- Earlier (1: the pilot, 2026-10-13: sports/badminton's opponent and its contact law of gain 4; 2: physical impact, peer opponents, the duel, both tracks, the new framework;
- 3 (10-27 takeover): one reference opponent at platform parity, forehand serve spots, the practice player;
- 3a (10-30): the Engineer track "nothing given" as an experiment; 3b is #492's Athlete x1 planner, not on main)

The practice player's variants (`[devworld.practice_player] player`): `twinstroke:TwinStrokePartner` (default, G1PPTWIN
11-03: the truth practice player's placement, receive stance and serves with a rally controller trained in the GPU twin,
from the serve's delivery or 0.3 s after its own serve to the end of the point; it walks every 2 steps, the controller
runs every step), `truthpartner:TruthPartner` (PPTRAIN-G1 11-02: the Engineer reference planning every shot from the
shuttle's true state), `refpartner:RefPartner` (G1FIX: cameras only), `hardserve:HardServePartner` (cameras, serves drawn
by how often they won reference duels outright), `truthpartner:TruthHardPartner` (both). The Engineer reference
(engref.py + walker_g1.py + rl/: the trained walking policy, the canned stroke library, the receive planned from the
toss, a random legal serve each point) plays robot B through refpartner.py since G1FIX (Chi 11-02); before (D3 11-01) it
was a held-out opponent.

## What is left

* **The match form (Chi's decision).** At the seat's timing and information the matches are serve contests: in
  reference mirrors at x 0.4 about half the points are serves left unreturned and no point has a third hit; a return of
  serve placed away from the server is almost never returned (the second return: 1 % with the camera, 3 % with the true
  state). The cause is the body: arms only, 0.38 m/s sideways (Unitree's joystick limits), a racket head 0.54 m beyond
  the wrist (no contact close to the body). Options: accept it; rule deviations that blunt serves and placement; a
  stronger platform stroke (Luna's linear-program joint speeds, the torso in the swing, more stances); a shorter L.
* **Real-time planning budget.** The opponent's return decisions take 3.4 s CPU at the median and 17-24 s at p90 in
  process (budget: D + L = 22 steps = 4.4 s of wall time at x 20): in live matches it will often act late (a handicap).
  Faster planning or a larger slowdown before official runs.
* The camera reference player (the tasks' oracle) is weak: most incoming shots have no reachable stance it can name;
  the Engineer oracle walks and swings one canned forehand (a smoke oracle).
* Unitree's armature (draft #403, g1-5): rerun the gate on x 0.4 when it lands.
* tools/check stages 3-6 and the live tasks (eo run) on the final code.
