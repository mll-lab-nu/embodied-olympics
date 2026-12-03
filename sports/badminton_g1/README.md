# badminton_g1: robot badminton with Unitree G1 humanoids

The main badminton configuration of Embodied Olympics: robot singles badminton between two Unitree G1 humanoids on a
small court (every BWF line at 0.4 of its length, the net at its BWF height 1.524 m). Each G1 holds a 0.675 m racket
on its right wrist and sees only through its two head cameras; the shuttle has the real feather shuttle's drag and the
racket meets it by a rigid-body impact. Rally scoring, one game to 11. Formats `match` (against the platform's G1 at
levels 1-3) and `duel`, on two tracks: Athlete (the skill layer, slowed x20) and Engineer (the joint layer, real time,
nothing given), with persistent variants. Committed Tasks: `badminton_g1-{match,duel}-engineer-standard`,
`badminton_g1-{match,duel}-engineer-persistent-standard` (section Tasks). The Athlete Tasks
(`badminton_g1-{match,duel}-athlete-standard`, `badminton_g1-match-athlete-persistent-standard`) are written on demand into `build/tasks/` (section Tasks), unranked. Rules: BWF
Laws of Badminton (Statutes Section 4.1, version 5.0) with the deviations D1-D12 and the declared asymmetries OP1 and
OP3 of `sport.toml`. Revision `badminton-g1-17`.

**Physical racket-shuttle contact, no gain** (`contact.py`). The shuttle (5.1 g) and the robot's effective mass at the
contact point (from its own MuJoCo model, `1 / (n' J M^-1 J' n)`: arm, racket and body, 0.05-0.3 kg along the face
normal) exchange an impulse `(1 + e) u / (1/m_s + 1/m)` along the normal, Coulomb friction (0.4) along the face; the
robot gets the opposite impulse. e = 0.52 at the head centre, falling by 30 % towards the frame. The hittable area is
the strings' oval inside the frame (half axes 0.085 m across the face, 0.10 m along the shaft; `contact.HEAD_W` /
`HEAD_H`, `contact.rim`). A resting shuttle leaves at about 1.4-1.5 x the head's normal speed. The shuttle is a point
mass with quadratic drag (terminal speed 6.8 m/s) and no bounce.

## Tasks

The committed Tasks of this sport, all on the Engineer track, and the board each one is ranked on (README,
"The 18 sports"). An unranked variant plays the same way, but no board ranks it.

| Task (directory under `tasks/`) | Task key | Board |
|---|---|---|
| `badminton_g1-duel-engineer-persistent-standard` | `badminton-g1-duel-engineer-persistent` | Continual board |
| `badminton_g1-duel-engineer-standard` | `badminton-g1-duel-engineer` | Episodic board |
| `badminton_g1-match-engineer-persistent-standard` | `badminton-g1-match-engineer-persistent` | unranked variant |
| `badminton_g1-match-engineer-standard` | `badminton-g1-match-engineer` | unranked variant |

One match with the built-in reference player in every seat (Docker; machine and images: docs/QUICKSTART.md):

```bash
./eo run --task badminton-g1-duel-engineer --entry oracle
```

A Continual series on a persistent Task: `./eo series` (tools/continual/README.md). This sport also defines
Athlete-track Tasks (the skill layer, unranked): `badminton_g1-match-athlete-standard`, `badminton_g1-duel-athlete-standard`, `badminton_g1-match-athlete-persistent-standard`. They are not committed;
`python3 tools/generate.py ensure badminton_g1-match-athlete-standard` writes one into `build/tasks/` on demand.

## Rules and formats

| | |
|---|---|
| Game (D1, D5) | first to 11 points; from 10-10 a two-point lead, at 14-14 the next point wins (at most 15). The match also ends at its 400th hit (at once, the rally a let) or after 40 points played (lets included): the side ahead wins, at equal points the winner of the last point, with no point won the side that received first |
| Court (D8) | singles court 2.072 x 5.36 m (side lines at abs(x) = 1.036, back lines at abs(y) = 2.68, short service lines 0.792 m from the net, posts at abs(x) = 1.22); why this scale: "The feasibility gate" below |
| Serve (D2, D6, D7, D11) | the server tosses with `toss {pos, height}` (the shuttle appears 0.5-1.8 m high within 1.0 m of the pelvis and is released from rest or projected up at most 0.5 m) and hits it below 1.15 m into the diagonal service court; the toss within 3 s after the receiver is ready, else a service fault; a serve not delivered within 6 s of its toss, or a rally side that does not touch the shuttle for 6 s, loses the rally. The toss for service (Law 6) is a coin toss drawn from the match seed; its winner chooses to serve or receive first |
| Positions (D4) | before every serve both robots are placed in their service courts; the receiver stands where it chose with `{'type':'stance', ...}`, else at the spot (the pelvis 0.25 m left of the middle of its service court, y = -1.6). From the ready moment (1 s after the placement) until the serve is delivered each foot must keep one of its sole points (heel or toe) on the court, every touching point within 3 cm horizontally of where it was (Law 9.1.4); both feet inside the service court, off the lines (Law 9.1.3) |
| Play (D3) | the shuttle is a point mass: crossing the net plane below the net top or outside the posts is the hitter's fault; a racket meets it only on its own half and on its side's turn; a shuttle touching a robot's body is a fault |
| Robots (D9, D10) | Unitree G1s held to Unitree's motor torque-speed curves and URDF limits, self-collision on (one pair left out). Falls: pelvis below 0.45 m; at the Engineer track nobody lifts a fallen robot within a rally; every robot is stood up and placed at the next rally |
| Timing | Athlete tasks: x20, the skill layer's L = 11 control steps (2.2 s of wall time), the camera latency 5 control steps (50 ms, the real D435i's: `[observation] latency_steps`), 30 min of preparation. Engineer tasks: x1, L = 0, the streamed camera 2 control steps old (`[[tasks]] observation`), 2 h of preparation, the agent limit 23 400 s, one GPU per seat |
| Bounds | at most 40 points; a point lasts at most 1 s + 3 s + 6 s + 6 s per hit (`[termination]`) |

## Interface

- **Engineer track (joint layer)**: the program drives all 29 joints: `{'type':'plan','groups':[legs|waist|arms],'q':rows,
  'qd':rows?,'tau':rows?,'kp':K?,'kd':D?}`, rows per 10 ms control step saturated at the limits, plus `toss`,
  `stance` and `release`. No walking policy, hold service or get-up; on silence every joint holds the last row.
- **Athlete track (skill layer)**: `act` (the racket's state at contact, T s ahead: head centre, face normal, head
  velocity, optional base), `move`, `toss`, `none`; the platform lowers an act (`act.py`: stance, swing, previews and
  corrections, an execution scatter of 5 mm, 0.5 degrees, 2 %, seeded per side); the legs walk on FALCON's policy
  (about 0.7 m/s forward, 0.38 m/s sideways).
- **Observation**: a PNG of 2 x 4 tiles of 480 x 360 (the left and right head cameras, four frames each), the score,
  the serve, what the robot heard, its state and its racket's pose and velocity (`[observation] fields`).
- **Toolkit** (`seat/toolkit.toml`): the joint interface, the court and contact libraries, the GPU twin with the
  shuttle (below), the robot's twin model and execution chain, general training libraries. The full declaration:
  `sport.toml` `[spec]`, `[modes]`, `[seat.low]`.

### The head camera

D12: the same Intel RealSense D435i (a stereo pair 5 cm apart, 58 degree vertical field of view) re-mounted tilted up
23 degrees from the torso's forward axis on both robots. From Unitree's factory mount (47.6 degrees down) a G1 has an
incoming shuttle in view in 2 % of the 20 ms frames of a rally and never sees 349 of 415 incoming shuttles
(`diag/eyediag.py`, 12 matches at x 0.4); tilted up 23 degrees, 53 % of the frames and every shuttle at least once.
The pitch sweep 0-49 degrees up gives 42-53 %; 23 and 31 degrees tie (31 sees more serves and clears, fewer drops near
the net). The players' images draw the G1's meshes at 30 % of their faces (`camera_lod/`), never the physics.

### Realism

| Layer | Item | Here |
|---|---|---|
| A | official model | MuJoCo Menagerie unitree_g1 (bodies/unitree_g1 g1-4), 29 joints, the library's self-collision (one pair left out: D9) |
| A | vendor torque / speed limits | URDF efforts and speeds through the library's arbiter and servo (rows past a joint's speed refused) |
| A | armature | the model's uniform 0.01 (g1-4) |
| A | fixed PD | the skill layer's arm gains fixed (kp 150, kd 10); the legs FALCON's; at the joint layer the player's gains within the drivers' caps |
| B | torque-speed curves | Unitree's (unitree_rl_lab), every torque |
| C | shuttle | quadratic drag, terminal speed 6.8 m/s (the feather shuttle's measured 6.7-6.9 m/s); the racket's restitution 0.52 (an estimate, the usual "1.5 x head speed"), friction 0.4 (an estimate) |

## The feasibility gate

An upper-bound receiver returns >= 90 % of the **legal serves** a G1 delivers and >= 90 % of the **neutral balls**
(clears and lifts a G1 hits), each set on its own. Every serve, neutral ball and return is played in full simulation
(`diag/gate.py`):

* **Legal serves**: a G1 server at its spot, the toss 0.35 m above a contact at 0.95-1.10 m, 5 x 7 targets over the
  receiver's diagonal service court x 3 launch families (105 plans per court side), each lowered by the platform's act
  (preview, corrections, scatter); legal = below 1.15 m, upwards, in the service court, the feet within 3 cm.
* **Neutral balls**: a G1 hitter at mid-court meets 60 feeds of the practice machine's distribution with a high shot
  (launch >= 35 degrees) aimed at the back half; neutral = it lands in the receiver's back half.
* **Upper-bound receiver**: the true shuttle state at the hit (reaction 0), the stroke search of `strokes.py`, up to
  120 strokes tried in full on copies of its world; success = the return lands in, no fall, no self-collision warning.

| Court (x BWF) | Legal serves returned (right + left) | Neutral balls returned | Gate |
|---|---|---|---|
| 0.35 | 82 / 87 = 94.3 % (47/50, 35/37) | 118 / 136 = 86.8 % | no |
| **0.4** | **78 / 82 = 95.1 %** (50/54, 28/28) | **133 / 145 = 91.7 %** | **yes** |
| 0.45 | 54 / 57 = 94.7 % (33/36, 21/21) | 109 / 119 = 91.6 % | yes |
| 0.5 | 38 / 44 = 86.4 % (25/31, 13/13) | 113 / 133 = 85.0 % | no |
| 0.4, spots at x = +-0.12 | 74 / 81 = 91.4 % (39/42, 35/39) | - | - |

The court is x 0.4: it passes with the same margins as x 0.45 and gives fewer unreturned serves in matches. The serve
spots (`court.SPOTS = "forehand"`, 0.25 m left of the middle of the service court) reach every left-court serve; from
x = +-0.12 the receiver returned 89.7 % of them. Per stroke tried, the upper bound succeeds 10-25 % of the time (most
tries have no reachable pose with that face or go into the net). B9: `tests/test_badminton_g1.py`
`test_b9_serves_returnable_by_an_upper_bound_receiver`.

## The opponent's levels

Format match has three official levels, L1 < L2 < L3; the practice player is none of them. They are not given to
seats. A level's program depends on the track:

| Track | Level | Program |
|---|---|---|
| Engineer (joint layer, x1) | L1 | the Engineer reference's planner (`practice_player/truthpartner.py` on `engref.py`: the trained walking policy, the canned stroke library, a random legal serve from its measured bank) without its receive library, every 2 control steps |
| | L2 | the same with the receive library (`rl/g1_recv.npz`) and the hard-serve draw (`practice_player/hardserve.py`: each legal serve weighted by how often it won outright in reference duels) |
| | L3 | a rally controller trained in the GPU twin (`twinstroke.py`'s controller with its own weights, `opp_l3_policy.npz`, trained with a reward for landing away from the lines) with L2's serves and placement, every control step |
| Athlete (skill layer, x20) | L1 | the reference G1 (`opponent.Opponent`), style `short` (short serves, net shots) |
| | L2 | style `ref` (aims by the other robot's time to reach them) |
| | L3 | style `safe` (high serves, centre-safe returns) |

**What they read.** At the Athlete track every level sees the shuttle through a **camera model** of the seat's head
cameras (OP1): the same poses, field of view and latency, the cork projected into each camera where `perceive.detect`
would find it, with the detector's pixel error and its misses drawn at the measured rate (`diag/eyecal.py`: 739 corks
0.7-4.5 m away, p50 error 0.07 / 0.12 px, p90 0.35 / 0.77 px, 2.2 % missed), the rays fit by `perceive.Tracker`. At the
Engineer track `[platform_seat] engineer_levels_read` chooses: `"truth"` (the setting, OP3) gives each level the
shuttle's true position and velocity at its decision step; `"camera"` gives it the camera model's fit
(`opponent.fit`, from the 5th frame on). No level reads the seat's commands; each hears serves and hits as a seat
does, and its decisions take effect at the seat's L. Each Engineer level plays robot B at the joint layer
(`plugin.JOINT_LEVELS`) in a process of its own on the platform seat's 2 vCPU (`[platform_seat] cpus`).

**The offline ladder** (Engineer track, the levels on the camera model's fit; `screen/ladder.py`: in-process games in
the official world, each side at the Engineer task's timing and information, the joint-layer players in place without
computing latency; fresh seeds 61101-64572, sides and the first server alternated; "reference" is `screen/reference.py`,
style `safe` planning in place without a time limit):

| Pair (first side's view) | Games | W-L-D | Win share (Wilson 95 %) | Mean point margin (t 95 %) | Points |
|---|---|---|---|---|---|
| L2 vs L1 | 24 | 22-2-0 | 0.92 [0.74, 0.98] | +5.6 [+3.9, +7.3] | 260:126 |
| L3 vs L2 | 28 | 26-2-0 | 0.93 [0.77, 0.98] | +5.4 [+4.0, +6.8] | 299:148 |
| reference (`safe`, true state, in place) vs L1 | 10 | 9-1-0 | 0.90 [0.60, 0.98] | +7.3 [+4.7, +9.9] | 109:36 |
| reference vs L2 | 8 | 8-0-0 | 1.00 [0.68, 1.00] | +8.2 [+6.8, +9.7] | 88:22 |
| reference vs L3 | 8 | 4-4-0 | 0.50 [0.21, 0.79] | -0.1 [-4.8, +4.5] | 71:72 |
| practice player (true state) vs L1 | 8 | 8-0-0 | 1.00 [0.68, 1.00] | +10.2 [+9.3, +11.2] | 88:6 |
| practice player vs L2 | 11 | 11-0-0 | 1.00 [0.74, 1.00] | +10.3 [+9.7, +10.8] | 121:8 |
| practice player vs L3 | 11 | 9-2-0 | 0.82 [0.52, 0.95] | +5.1 [+2.5, +7.7] | 120:64 |

Rejected candidates for L1 / L2 (the same harness): the receive library on L1 too, 18-14 (0.56 [0.39, 0.72], +1.0
points); the receive library on vs off with normal serves, 14-10 (0.58 [0.39, 0.76], +0.8 points).

### The ladder at x1

The same harness at x1 (`LADDER_X1=1`: the world paced at 10 ms a step, every joint-layer player in a process of its
own, a level's camera fit in that process; public seeds 71101-74112; each game on 3 physical cores of its own):

| Pair (first side's view) | Games | W-L-D | Win share (Wilson 95 %) | Points | First server won |
|---|---|---|---|---|---|
| L2 vs L1 (camera fit) | 24 | 12-12-0 | 0.50 [0.31, 0.69] | 132:132 | 24 of 24 |
| L3 vs L2 (camera fit) | 24 | 12-12-0 | 0.50 [0.31, 0.69] | 132:132 | 24 of 24 |
| truth practice player (level 21's program) vs L3 | 12 | 12-0-0 | 1.00 [0.76, 1.00] | 132:0 | 6 of 12 |
| practice player (level 22's program) vs L3 | 12 | 12-0-0 | 1.00 [0.76, 1.00] | 132:19 | 6 of 12 |

With the camera fit no level returns a serve at x1: the fit takes 0.1-0.3 s of CPU (p99 about 0.25 s), so its decisions
on a coming shot reach the robot 40-80 control steps late. Reading the truth (OP3) the levels carry no fit latency.
At the skill layer's x1 the reference G1 cannot plan within its L (it lost 0:11 twice, returning nothing), which is
why the Athlete tasks stay at x20.

**Athlete-track styles** (`screen/qualify.py`: both sides platform brains at the seat's timing and camera model, x 0.4,
6 seeds x both first servers = 12 matches a row):

| Challenger vs the reference style `ref` | Challenger wins | Point share | Serves unreturned | Hits a point (mean / max) |
|---|---|---|---|---|
| safe: high serves, high central shots | 10 | 0.58 | 41 % | 1.7 / 4 |
| corner: high serves, the other's backhand deep corner | 9 | 0.57 | 37 % | 1.9 / 6 |
| deep: high serves, deep corners | 6 | 0.51 | 41 % | 1.9 / 7 |
| short: short serves, net shots | 0 | 0.39 | 38 % | 1.8 / 6 |
| the reference itself (mirror) | 8 | 0.51 | 38 % | 1.9 / 5 |
| the reference reading the true state | 12 | 0.73 | 30 % | 2.0 / 7 |

`ref` beat `short` 12 of 12 (Wilson 95 % [0.76, 1.00]) and `safe` beat `ref` 10 of 12 ([0.55, 0.95]). Reading the true
state wins every match: perception is the largest single factor.

## The practice player

The practice player is the platform's strongest program, a black box to the seat in its own container (sport.toml
`[devworld.practice_player]`: level low, 2 CPUs of its own); it plays robot B of a practice world at the joint layer.
Both duel seats meet the same practice player. Variants (`[devworld.practice_player] player`):

| Variant | What it is |
|---|---|
| `twinstroke:TwinStrokePartner` (default) | the truth practice player's placement, receive stance and serves with a rally controller trained in the GPU twin (`rl/g1_twinstroke.npz`): from the serve's delivery (receiving) or 0.3 s after its own serve to the end of the point, an MLP reads the robot's state, the racket and the shuttle's true state with its predicted descent through 0.7 / 1.1 / 1.5 m, and sets the right arm, a waist offset and a pelvis target offset; the walking policy (`walker_g1.py`) drives the legs. Trained with PPO in the GPU twin (`diag/pptwin_train.py`), one control call about 1 ms (p99 about 2 ms) |
| `truthpartner:TruthPartner` | the Engineer reference planning every shot from the shuttle's true position and velocity |
| `refpartner:RefPartner` | the Engineer reference on its cameras |
| `hardserve:HardServePartner` | cameras, serves drawn by how often they won reference duels outright |
| `truthpartner:TruthHardPartner` | both |

**The Engineer reference** (`practice_player/engref.py` with `walker_g1.py`, `rl/`, `g1kit.py`; `refpartner.py` adapts
it to the practice player's interface; the same files make the Engineer task's oracle, `engref:EngReference`): the
trained walking policy, the canned stroke library, a random legal serve each point, and the receive planned from the
server's toss: a receiving stance per service court (right court +0.15 / +0.3 m from the spot, left court -0.05 / 0)
and a short swing of the waist and right arm standing still (`rl/g1_recv.npz`: 385 swings of 0.14-0.55 s from the ready
posture to the contact, waist turn at most 11 rad/s); the fitted flight picks the swing whose contact point it passes
nearest (within 0.10 m) and whose return lands in; 8 steps after the contact the walking policy takes the legs and
waist. It waits between shots 1.70 m from the net.

**The truth it reads.** The practice world gives the shuttle's true state to the practice player's seat only
(`state.robot.practice_truth`, `truth_state`), never to a seat.

**Measured.** The default returns 122 of 129 serves of the 13 match serve types (the truth practice player 58) and 88 %
of 285 measured G1 serves (58 %); against the camera reference it won 32 of 32 practice-world games with a point share
of 0.86 (the truth practice player 0.73), returning the third stroke 91 % of the time (65 %); it won 32 of 32 games
against the truth practice player (353:133). The truth practice player returns 64.9 % of the match serve types (47.2 %
with its cameras). The skill-layer partner `practice_player/partner.py` (kept for the record) returns 23.2 % of the
match serve types and serves 96.3 % legal. The first server in a practice world alternates with the practice seed.

**Retest-only levels** (`[devworld.practice_player] platform_levels = [21, 22, 11]`; never offered to a seat, not in
`[formats.match]` or `[official]` levels, the seeds, the instruction, RULES or `/spec`; the world refuses them in
format duel; the growth re-test sets them with `RCB_LEVEL`):

- **21**: the truth practice player (`truthpartner:TruthPartner`, the "strong" tier); **22**: the default practice
  player (`twinstroke:TwinStrokePartner`, the "strongest" tier). The opponent (`opponent.PartnerOpponent`) plays robot B
  at the joint layer from its seat's view (`Match.partner_view`, with `practice_truth`, no images), a decision every
  20 ms (21) or 10 ms (22), applied at the boundary where the world has it. In a real-time world it runs in its own
  process pinned to the platform seat's CPUs; in synchronous worlds (core/local.py) in the world's process.
- **11, L1W**: a weaker first level for the ladder L1W < L2 < L3: level 1's program on the shuttle's true state (OP3)
  with four handicaps (`practice_player/weakpartner.py`, each a parameter, every draw seeded by the match seed and the
  shot): it reads a shot only 0.10 s after it was played, its swing meets each contact step with a seeded error (sd
  0.02 s), it walks at 0.75 x level 1's command limits, and its legal serve is drawn towards the most returnable ones
  (weight rate ** -2 on the reference duels' ace rates).

With these levels declared, `tools/sportlib.py` copies `practice_player/` into the simulator directory
(`private_official`: never in a practice sandbox or a seat).

## Scene drills (/set)

In a practice world with opponent `none` (the shuttle machine), `/set` (`game practice set`, or a world's `set` in
`/opt/practice`) queues receive scenes, one per point: the opponent's serve of a kind (`high`, `flick`, `drive`,
`short`; hit 1.10 m high, solved to the landing given or the kind's depth) or any shuttle state (`launch`: position and
velocity), with the robot placed at a `stance`. A world with scenes runs until closed; after the queue the machine's
own feeds resume. The text is sport.toml `[devworld] set`; `test_practice_set_drills_50_receives` drills 50 (2.6 s
simulated per drill; about 0.2 s wall without images, about 2 s with the reference receiving on its cameras).

## GPU training kit: the twin with the shuttle

The Engineer seat's GPU kit (`docs/gpu_training_kit.md`) has the official twin of the G1 with its racket
(`seat/g1_badminton_robot_only.xml`, `seat/g1_badminton_chain.json`, `bodies.gpu.twin.GpuTwin`) and the shuttle in it:
`seat/shuttle_gpu.py`, in the seat as `/opt/ro/lib/shuttle_gpu.py` next to `court.py` and `contact.py`, whose constants
it reads.

| Part | What it does | As in the match |
|---|---|---|
| `ShuttleTwin` | `GpuTwin` with a shuttle per world: `launch(ids, p, v)`, `step(rows, ...)`, then `event`, `hit`, `ret`, `d_min` | `rally.Shuttle.substep` / `_check_hit` / `step_all` |
| flight | gravity and quadratic drag, 1 ms semi-implicit Euler, two steps after each 2 ms physics step | `court.sh_step`, `court.SHUTTLE_DT` |
| contact | the string plane interpolated between physics steps, crossed inside the strings' oval (`contact.rim` <= 1); the racket's velocity `J(point) qvel`; the effective mass along the normal and the slip from MuJoCo Warp's factorised mass matrix; the impact law; the opposite impulse on the robot | `rally._check_hit`, `world.effective_mass`, `contact.impact` |
| net, floor, body | below the net top between the posts or outside the posts; the floor; the robot's collision geoms (MuJoCo Warp's ray cast) | `court.net_cross`, `rally.Shuttle.substep` (mj_ray) |
| lines | a hit's return flown to its end at once (`fly`, float64, one Warp kernel) and judged | `court.Court.in_court` |
| `ShotSampler` | legal serves into a service court and rally shots into your half (landing areas as arguments), kept by their exact flights | `court.Court.spot` / `in_service`, Law 9.1 |
| cross-world state transfer | `hit['p_out']`, `hit['v_out']`, `hit['time']`, `advance`, `mirror`, `launch(ids, p, v, at_step=k)`: one world's return is another world's incoming shot | the match's two worlds share one shuttle (`rally.to_side`) |

Parity (`seat/shuttle_parity.py`, `tests/test_gpu_kit.py test_shuttle_parity`): the twin against the match's own code
(`world.World` in the joint mode + `rally.Shuttle`, MuJoCo 3.3.7) from the same initial conditions: incoming flights
and random swings of the waist and right arm meeting aimed shuttles. The numbers: `sport.toml [seat.low.train_kit]`.
The robot is the full 29-joint G1. Not in the twin: the referee, the score and the serve sequence, the opponent robot
and the head cameras.

## Known limits

* At the seat's timing and information the matches are serve contests: in reference mirrors at x 0.4 about half the
  points are unreturned serves; a return of serve placed away from the server is almost never returned (1 % with the
  camera, 3 % with the true state). The cause is the body: arms only, 0.38 m/s sideways, a racket head 0.54 m beyond
  the wrist.
* The camera reference player (`builtin_players.Reference`) is weak: most incoming shots have no reachable stance it can
  name; the reference beats only the net-shot style and its placement costs it errors.
* The model's armature is the uniform 0.01 of g1-4, not Unitree's per-motor values.

## Files

| File | What |
|---|---|
| `sport.toml` | the declarations: deviations D1-D12, formats, tracks, timing, bounds, asymmetries OP1 / OP3, the practice world, tasks |
| `court.py` | the court at `SCALE` of BWF (0.4), the serve spots (`SPOTS`), the net, the shuttle's flight (drag), the launch solver, the serve's rules |
| `contact.py`, `racket.xml` | the impact law (`impact`) and its inverse (`solve`); the racket |
| `robot.py`, `world.py` | one G1 with the racket per MuJoCo model; effective mass, impulses, previews, snapshots, the joint arbiter |
| `rally.py`, `match.py` | the shuttle between the two worlds (flight, string-plane crossing, impact); two worlds in lockstep and the referee (serve laws, feet rule, faults, scoring, caps) |
| `plan.py`, `act.py`, `strokes.py` | the swing planner; the skill layer's lowering; the stroke search and the serve's options |
| `opponent.py`, `opp_serves.json`, `opp_l3_policy.npz` | the official levels (the reference G1, the joint-layer levels, the camera model and fit, the retest-level partners) and the reference's serve repertoire; L3's controller weights |
| `scene.py`, `perceive.py`, `glsel.py`, `camera_lod/` | the head cameras' drawing; cork detection and the ray fit; the renderer backend (EGL or osmesa); the camera-only meshes |
| `navigate.py`, `waiting.py` | walking (copies of beach volleyball's) |
| `plugin.py`, `skill_api.py`, `grade.py`, `builtin_players.py` | the match plugin, the skill contracts, the grade hook, the camera reference player |
| `practice_player/` | the practice player and the Engineer reference: `twinstroke.py`, `truthpartner.py`, `hardserve.py`, `weakpartner.py`, `refpartner.py`, `engref.py`, `g1kit.py`, `walker_g1.py`, `partner.py`, `rl/` (walking policy, strokes, serves, receive swings, the twin-trained controller) |
| `seat/` | `toolkit.toml`, the twin files (`make_twin.py`, `g1_badminton_robot_only.xml`, `g1_badminton_chain.json`), `shuttle_gpu.py`, `shuttle_parity.py` |
| `screen/` | `qualify.py` (the Athlete styles), `ladder.py` (the level ladder), `reference.py` (the tools/check stage-5 hook) |
| `diag/` | platform diagnostics, not in the seat: the feasibility gate (`gate.py`), the serve repertoire, the camera model's calibration (`eyecal.py`, `eyediag.py`), the reach table, the practice player's training and measurement (`pptwin_*.py`), a twin-trained receive demonstration (`twin_receive_*.py`), `runtests.py` (the tests without pytest) |
| `golden/` | golden replays `duel-idle-s1-A`, `match-ref-s1` |
| `tests/` | `test_badminton_g1.py` (rules, exploits, B9, practice world, levels), `test_camera.py`, `test_gpu_kit.py`, `test_specleak.py`, `data/` |
| `retest.toml`, `retest_metrics.py`, `series_stats.py` | the growth re-test; the persistent series' previous-match statistics |
| `seed_commitments.json`, `fullload.json` | the hidden seed set's public commitments; the full-load test record (`tools/fullload.py`) |

## How to run its checks

```
PYTHON=python3.12 tools/check badminton_g1                     # every stage
python3 -m core.testkit tests sports/badminton_g1/plugin.py    # stage 2 alone
python3 sports/badminton_g1/diag/runtests.py [NAME ...]        # the sport's own tests without pytest (in the sport's image)
python3 tools/golden.py replay badminton_g1                    # the golden replays
python3 tools/play_local.py badminton_g1                       # one match of the built-in players in this process
```

## Revision history

- badminton-g1-1 (2026-10-13): the first build: the Franka badminton sport's opponent and its contact law with a gain
  of 4.
- badminton-g1-2: the physical impact, peer opponents, the duel, both tracks, the new task framework.
- badminton-g1-3 (2026-10-27): one reference opponent at platform parity, the forehand serve spots, the practice player.
- badminton-g1-4 (2026-11-01): the Engineer track "nothing given" (no walking policy, walking or hold service at the
  joint layer, plan rows for all 29 joints saturated at the limits, no lifting within a rally (D10), one GPU per seat,
  2 h of preparation, x1); the pelvis gyro in the pelvis frame.
- badminton-g1-5 (2026-11-02): the practice player receives and serves a legal normal / hard rotation; the practice
  world's first server alternates with the practice seed; the Engineer reference plans its serve receive earlier,
  serves a random legal serve each point and receives from a chosen stance with short swings; the receiver chooses
  its stance (Law 9.1.3); the referee calls shuttles outside the posts (13.3.2), service positions (9.1.3) and
  shuttles touching a body (13).
- badminton-g1-6 (2026-11-02): the practice player reads the shuttle's true state (`truth_state`); the variant
  `hardserve:HardServePartner`.
- badminton-g1-7 (2026-11-03): the match's 400th hit ends the rally (a let) and the match at once; `[termination]` and
  `[safe_action]` declared.
- badminton-g1-8 (2026-11-03): the Engineer reference waits 1.70 m from the net (was 1.45 m) and turns back twice as
  fast; the toss for service by Law 6 (D7): a coin toss from the match seed, its winner chooses to serve or receive.
  Every practice world observes its task format's keys and draws the match's every-step camera.
- badminton-g1-9 (2026-11-03): the practice player plays its rallies with the twin-trained controller
  (`twinstroke:TwinStrokePartner`).
- badminton-g1-10 (2026-11-04): the strings are the oval inside the frame (half axes 0.085 x 0.10 m), was a 0.10 m
  circle reaching the frame's outside edge.
- badminton-g1-11 (2026-11-04): retest-only levels 21 / 22 (the practice player as the opponent).
- badminton-g1-12 (2026-11-04): drawing only: the right hand is no longer drawn; the racket sits on the wrist in an
  adapter.
- badminton-g1-13 (2026-11-06): three official levels L1 < L2 < L3 per track (Engineer: the joint-layer programs;
  Athlete: the styles short < ref < safe); asymmetry OP2 dropped.
- badminton-g1-14 (2026-11-13): in a real-time world the Engineer levels' camera fit runs in the opponent's own process
  on the platform seat's 2 vCPU, so the world keeps the wall clock; `screen/ladder.py` `LADDER_X1=1` runs the
  joint-layer players in their own processes.
- badminton-g1-15 (2026-11-15): retest-only level 11, L1W.
- badminton-g1-17 (2026-11-20): two referee changes. (a) Law 9.1.4 is judged on the points under each sole: a foot
  keeps its place while one of its heel or toe points touches the court and every touching point stays within 3 cm
  horizontally (before, the ankle had to stay within 3 cm horizontally and vertically, which called a heel or toe
  raise). (b) A net or floor contact in the same 10 ms control step as the hit is judged as the hitter's fault (before,
  the point went to the hitter after 6 s). Results already played are not re-scored.
