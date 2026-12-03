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
2. **Three official opponent levels at platform parity** (`opponent.py`; format `match`, levels 1-3, L1 < L2 < L3:
   "The opponent's levels"): at the Engineer track joint-layer programs, at the Athlete track styles of the reference
   G1 at the skill layer; every level's decisions take effect at the seat's L, its information the seat's channels (a
   model of the seat's head cameras, below).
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
| `practice_player/partner.py` | the skill-layer partner (an earlier practice player; kept for the record) |
| `practice_player/truthpartner.py`, `hardserve.py` | PPTRAIN 11-02: the practice player reading the shuttle's true state (declared, its seat only), the hard-serve variant |
| `practice_player/twinstroke.py`, `rl/g1_twinstroke.npz` | G1PPTWIN 11-03: the practice player (the default): the truth practice player with a rally controller trained in the GPU twin |
| `seat/shuttle_gpu.py`, `seat/shuttle_parity.py` | the GPU twin with the shuttle (seat: `/opt/ro/lib/shuttle_gpu.py`), its parity test against the match world |
| `diag/twin_receive_train.py`, `diag/twin_receive_drill.py`, `diag/twin_receive_replay.py` | a demonstration (platform only, not in the seat): a receive policy trained in the twin, played in the official world, the same serves replayed in the twin |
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

## The opponent's levels

Format match has three official levels (LEVELS-A 11-06: every sport with a platform opponent has exactly three,
L1 < L2 < L3, and the practice player is none of them). Every level sees the shuttle through the same camera model
(the section above: OP1) and hears serves and hits as a seat does; none reads the true shuttle state. A level's
program depends on the track, since each track's timing admits different programs:

- The reference G1 (`opponent.Opponent`, the skill layer) plans a stroke in 1-2 s of CPU and rehearses it; at the
  Athlete track's x20 that fits its L (11 steps, 2.2 s of wall time). At the Engineer track's x1 the same 11 steps are
  0.11 s: every return it plans comes too late and is dropped, and a serve takes a second or more (x1 games in real
  time, `LADDER_X1=1`: it lost 0:11 twice, returning nothing). Until 11-06 it was level 1 of both tracks.
- A joint-layer program (`opponent.PartnerOpponent`) decides in about a millisecond, so at x1 its computing time is
  its whole latency (at L1-L3 its camera fit adds about 0.1-0.3 s of CPU per decision with rays to fit: revision 14
  runs it in the player's process, "The ladder at x1" below). At the Athlete track the parity rule holds its rows L = 11 steps (0.11 s of play) after the state
  they answer, and its walking policy cannot balance on rows that old (8 and 7 falls in one game each).

| Track | Level | Program | What it reads |
|---|---|---|---|
| Engineer (joint layer, x1) | L1 | the Engineer reference's planner (`practice_player/truthpartner.py` on `engref.py`: the trained walking policy, the canned stroke library, a random legal serve from its measured bank) without its receive library (`recv_lib` off: the serve receive before G1RECV 11-02), every 2 control steps | the camera model's fit where the truth practice player reads the true state (`opponent.CAMERA_LEVELS`) |
| | L2 | the same with the receive library (`rl/g1_recv.npz`, G1RECV 11-02) and the hard-serve draw (`practice_player/hardserve.py`: each legal serve weighted by how often it won outright in reference duels; PPTRAIN 11-02) | as L1 |
| | L3 | a rally controller trained in the GPU twin (`practice_player/twinstroke.py`'s controller with its own weights, `opp_l3_policy.npz`: the G1PPTWIN line r3m at iteration 1161, trained with a reward for landing away from the lines) with L2's serves and placement, every control step | as L1, the descent re-read at each new fit |
| Athlete (skill layer, x20) | L1 | the reference G1, style `short` (short serves, net shots) | the camera model's fit |
| | L2 | style `ref` (aims by the other robot's time to reach them) | as L1 |
| | L3 | style `safe` (high serves, centre-safe returns: the official opponent until 11-06) | as L1 |

The Engineer levels play robot B at the joint layer (`plugin.JOINT_LEVELS`): their decisions carry their decision
step and the camera frame they used, and an act takes effect at the first boundary after it is back. The camera fit:
the rays of the shot coming to it since the shot was heard, fit from the 5th frame on (`FIT_FRAMES`) by the seat's
Tracker with the launch prior, refit at every new frame (`opponent.fit`); before that the program sees no shuttle.
The practice player (`twinstroke:TwinStrokePartner` with `rl/g1_twinstroke.npz`, the line r2a at 1153, reading the
true state) is a different program from L3 (other weights from another training line, other information); the
Engineer levels share its receive stance and placement code (the Engineer reference's), and L1 its serve draw, as
every joint-layer player of the platform does.

**The offline ladder (LEVELS-A 11-06).** Engineer track: in-process games between two of the platform's programs in
the official world (`screen/ladder.py`: each side at the Engineer task's timing and information, the joint-layer
players in place without computing latency; 2 of these games replayed on another machine gave identical results),
fresh seeds (61101-64572), sides and the first server alternated; "reference" is the [reference] hook's player
(`screen/reference.py`, style `safe` planning in place without a time limit, so far stronger than at x1, where it
returns nothing).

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

The reference wins almost every game against L1 and L2 (its margin +7.3 and +8.2 points) and half of them against
L3 (margin -0.1): its share does not fall from L1 to L2 in these 8-10 games, it falls at L3. The practice player
(reading the true state) beats all three, L3 the least.

**The ladder at x1 (BMFIX 11-13, revision 14).** The offline ladder above ran the joint-layer players in place, without
computing latency; it does not transfer to x1. The same harness at x1 (`LADDER_X1=1`: the world paced at 10 ms a step,
every joint-layer player in a process of its own, an official level's camera fit in that process), public seeds
71101-74112, sides and the first server alternated, each game on 3 physical cores of its own (c4d):

| Pair (first side's view) | Games | W-L-D | Win share (Wilson 95 %) | Points | First server won |
|---|---|---|---|---|---|
| L2 vs L1 | 24 | 12-12-0 | 0.50 [0.31, 0.69] | 132:132 | 24 of 24 |
| L3 vs L2 | 24 | 12-12-0 | 0.50 [0.31, 0.69] | 132:132 | 24 of 24 |
| truth practice player (level 21's program) vs L3 | 12 | 12-0-0 | 1.00 [0.76, 1.00] | 132:0 | 6 of 12 |
| practice player (level 22's program) vs L3 | 12 | 12-0-0 | 1.00 [0.76, 1.00] | 132:19 | 6 of 12 |

At x1 no official level returns a serve: every L1 / L2 / L3 game went 11:0 to its first server. The fit takes 0.1-0.3 s
of CPU (p99 about 0.25 s on its process's cores), so its decisions on a coming shot reach the robot 40-80 control steps
late. The worlds keep the wall clock (at most 5 late steps a game), which revision 13 did not (the in-world fit held the
world). L1 < L2 < L3 is therefore not established at x1: before format match is used at the Engineer track the levels
need a fit that keeps up with the camera (internal follow-up).

Rejected candidates for L1 / L2 (the same harness; each gap alone is small at x1 with the camera fit, together they
are large: the hard serves were picked by how often they won outright in reference duels before the receive library):

| Pair (first side's view) | Games | W-L-D | Win share (Wilson 95 %) | Mean point margin (t 95 %) | Points |
|---|---|---|---|---|---|
| L2 vs L1 with the receive library on L1 too (planner + hard serves vs planner) | 32 | 18-14-0 | 0.56 [0.39, 0.72] | +1.0 [-0.8, +2.8] | 310:278 |
| receive library on vs off (normal serves both) | 24 | 14-10-0 | 0.58 [0.39, 0.76] | +0.8 [-1.3, +3.0] | 219:199 |

Athlete track (not in this release; not re-run on 11-06): the 10-28 qualification (`screen/qualify.py`, camera
model, 12 matches a pair, the table in "The reference opponent"): the reference style `ref` beat `short` 12 of 12
(Wilson 95 % [0.76, 1.00]) and `safe` beat `ref` 10 of 12 ([0.55, 0.95]).

## The practice player

The practice player is the agent's model to learn from, so it is the
platform's strongest program, the Engineer reference (`practice_player/engref.py` with `walker_g1.py`, `rl/` and its
own helpers `g1kit.py`; `refpartner.py` adapts it to the practice player's interface): the joint layer, the trained
walking policy, the canned stroke library, the receive planned from the server's toss, a random legal serve each
point. It plays robot B of a practice world at the joint layer (sport.toml [devworld.practice_player]: level low,
every 2 steps, 2 CPUs of its own) in its own container, a black box to the seat; the same files make the Engineer
task's oracle (generate.py copies them flat into solution/). Both duel seats meet the same practice player; the
duel's opponent is the other model. Measurements: internal design notes.

Receive: the reference asks for a receiving stance per service court (the
`stance` command; right court +0.15 / +0.3 m from the spot, left court -0.05 / 0) and receives the other's serve
standing still with a short swing of the waist and right arm (`rl/g1_recv.npz`: 385 swings of 0.14-0.55 s from the
ready posture to the contact, rebuilt from demonstrated returns of legal serves; per swing the rows, the contact row,
the shuttle's point and velocity at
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
cameras) and won 26 of 26 practice-world games against the camera reference. The earlier practice player
(`refpartner:RefPartner`) and the hard-serve variant (`hardserve:HardServePartner`) stay selectable in sport.toml.
Measurements: internal design notes.

Since G1PPTWIN 11-03 (decision: "the practice player is the strongest program we have") the practice player plays its rallies
with a learned controller (`twinstroke.py`, `rl/g1_twinstroke.npz`; sport.toml player `twinstroke:TwinStrokePartner`,
every control step): from the serve's delivery (receiving) or 0.3 s after its own serve to the end of the point, an MLP
reads the robot's state, the racket and the shuttle's true state with its predicted descent through 0.7 / 1.1 / 1.5 m,
and sets the right arm, an offset of the waist and an offset of the pelvis target; the walking policy (`walker_g1.py`)
drives the legs towards that target with the Engineer reference's position controller. Placement, the receive stance
and its serves stay the truth practice player's. It was trained with PPO in the GPU twin with the shuttle
(`seat/shuttle_gpu.py`; `diag/pptwin_train.py`: legal serves to both courts incl. measured G1 serves, rally shots and
its own returns mirrored, rallies of several strokes) and measured in the official world (`diag/pptwin_games.py`,
`pptwin_recv.py`, `pptwin_record.py`, `pptwin_agg.py`). One control call takes about 1 ms (p99 about 2 ms) on a CPU.

Retest-only level 11, L1W (BADL1 11-15; sport.toml [devworld.practice_player] platform_levels): a weaker first level for
the fixed-opponent ladder L1W < L2 < L3, added after the official evaluation and never offered to a seat. It is level 1's
program reading the shuttle's true state (OP3) with four handicaps (practice_player/weakpartner.py, each a parameter,
every draw seeded by the match seed and the shot): it reads a shot only 0.10 s after it was played (a reaction time),
its swing meets each shot's contact step with a seeded error (sd 0.02 s), it walks at 0.75 x level 1's command limits,
and its random legal serve is drawn towards the most returnable ones (weight rate ** -2 on the reference duels' ace
rates, the reverse of level 2's hard-serve draw). Robot, limits, rules, physics and scoring are unchanged.

Retest-only opponent levels (sport.toml [devworld.practice_player] platform_levels = [21, 22]): the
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
it won 32 of 32 games against the truth practice player (353:133). Measurements: internal design notes.
`truthpartner:TruthPartner` stays selectable.

The skill-layer partner (`practice_player/partner.py`, v2: its own toss tracking, a stroke-variant ladder, a
high/deep and a short/flat legal serve) is kept for the record: 23.2 % of the 13 match serve types returned, 96.3 %
legal serves. The first server in a practice world alternates with the practice seed (/new `first` chooses).

## Scene drills (/set)

In a practice world with opponent `none` (the shuttle machine), `/set` (`game practice set`, or a world's `set` in
`/opt/practice`) queues receive scenes, one per point, so a seat drills receives without playing whole points
(11-02): the opponent's serve of a kind (`high`, `flick`, `drive`, `short`; from its service position, hit
1.10 m high, solved to the landing you give or the kind's depth of your service court) or any shuttle state
(`launch`: position and velocity, e.g. a mid-rally shot), with your robot placed at a `stance`. A world with scenes
runs until closed (no game end); after the queue the machine's own feeds resume. The text is sport.toml
`[devworld] set`; `test_practice_set_drills_50_receives` drills 50 (2.6 s simulated per drill; about 0.2 s wall
without images, about 2 s with the reference receiving on its cameras).

## GPU training kit: the twin with the shuttle

The Engineer seat's GPU kit (`docs/gpu_training_kit.md`) has the official twin of the G1 with its racket
(`seat/g1_badminton_robot_only.xml`, `seat/g1_badminton_chain.json`, `bodies.gpu.twin.GpuTwin`) and
the shuttle in it: `seat/shuttle_gpu.py`, in the seat as `/opt/ro/lib/shuttle_gpu.py` next to `court.py` and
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
`sport.toml [seat.low.train_kit]` notes (they go into the Engineer tasks' instructions).

The robot is the full 29-joint G1 of the official twin (legs, waist, arms). Not in the twin: the referee, the score and
the serve sequence, the opponent robot (shots come from `ShotSampler`, another world's shot or your own launch states) and the head cameras (the twin gives the shuttle's true state; the match program sees it
only through its cameras).

## Revision history

What each `sport.toml` revision changed (moved here from sport.toml's comments on 11-04, BLACKBOX: the seats' practice
trees carry sport.toml, so it names no detail of the platform's players).

- 17 (11-20): two referee changes. (a) Law 9.1.4 (the feet until the serve is delivered) is judged on the points under each sole (match.sole_fault): at every step from the ready step until the serve is delivered, a foot keeps its place while at least one of its heel or toe points touches the court (within 1 cm) and every point of it that touches the court is within 3 cm horizontally of where it was at the ready step (BWF Law 9.1.4: the part in contact stays stationary, so a sole dragged or swivelled across the court about one planted point is a fault, as a service judge calls a dragged foot, while the raised heel or toes of a heel or toe raise are off the court and free); a foot touching the court nowhere at the ready step is a fault from that step on. Before, the ankle had to stay within 3 cm horizontally and vertically, so a robot whose heel or toe points stayed planted while the ankle rose 3 cm was called for a foot fault, which BWF Law 9.1.4 (some part of both feet in contact with the court in a stationary position) allows: the official matches had 57 such calls in 16 matches; in most of them the called robot was toppling forward over its planted toes (it then could not play the serve either, so no match winner depends on them). A whole foot lifted 1-3 cm or sliding, which the old rule let pass, is now a fault. Re-judged from the recorded poses of the 40 played official matches (every 4th step), the new rule makes 8 of the 57 recorded calls (the servers whose soles slid or swivelled 3-5 cm with one point planted among them); the other 49 are 46 robots toppling over their planted toes (called later under the new rule, once their soles leave the court) and 3 heel raises with the toes planted (no fault under Law 9.1.4); it calls 4 robot-points the old one did not, each lost by the same side anyway (two receivers of unreturned serves, a server who then missed the shuttle, one who then did not toss in time). Results already played are not re-scored. (b) A net or floor contact in the same 10 ms control step as the hit that sent the shuttle there is judged (match._referee): a serve or a shot into the net, or onto the hitter's own half, within that step is the hitter's fault. Before, the referee took the step's hit and dropped its net / floor event; the shuttle was dead, nobody could play it, and 6 s later the point went to the hitter ("did not play the shuttle within 6 s"). No official point ended that way (no 6 s timeout in any official match). Goldens, levels and tasks otherwise unchanged in play
- 15 (BADL1 11-15): format match takes the retest-only level 11, L1W (level 1's program with a reaction time, a seeded swing-timing error, slower walking and the easy-serve draw: "The practice player", retest-only levels); levels 1-3, 21, 22, the duel, the seats and every task unchanged in play
- 14 (BMFIX 11-13): in a real-time world the official joint-layer levels' camera fit (opponent.fit, the seat's Tracker: about 0.1 s of CPU per fit on a c4d core) runs in the opponent player's own process with each decision, on the platform seat's 2 vCPU, as the planning of every other sport's platform opponent does (core/platform_seat.py, core 0.4.1 platform_commands): its time is the decision's latency. Before, it ran in the world thread at every camera frame and held every second 10 ms step for about 0.12 s, so a format-match world at L1-L3 fell seconds behind the wall clock within the first shot to the opponent and the Runner ended it (world lag > 2 s): L1-L3 had never been played at x1. Worlds without a clock (core/local.py, goldens, the practice service) fit in place as before; levels 21 / 22 (true state, no fit), the duel and the Athlete track are unchanged in play. Seats: nothing changes in the practice world (the official opponent is never there), the seat kits or /spec beyond the revision string. screen/ladder.py LADDER_X1=1 now runs the joint-layer players in their own processes too ("The opponent's levels": the ladder at x1)
- 13 (LEVELS-A 11-06): format match has three official levels, L1 < L2 < L3 ([formats.match] and [official] levels = [1, 2, 3]), per track ("The opponent's levels"): the Engineer track's are joint-layer programs on the camera model's fit (the Engineer reference's planner without its receive library; the same with the receive library and the hard-serve draw; a twin-trained rally controller with those serves, opp_l3_policy.npz), the Athlete track's the reference G1's styles short < ref < safe; level 1 changes at both tracks (it was the style safe, which at x1 returned nothing); the duel unchanged; [[asymmetry]] OP2 (the skill-layer opponent at the joint layer) dropped
- 12 (11-04): the right rubber hand is no longer drawn (the racket's grip ran through its fingers); the racket sits on the wrist's end face in an adapter (a flange and a clamp sleeve, scene.py racket_adapter). Drawing only (the players' head-camera images and the spectators' video): the hand had no collision geom and no mass of its own (its mass stays in the wrist_yaw_link's inertial), the adapter has neither; the physics, world.py's model and the GPU twin are unchanged
- 11 (11-04): format match takes the retest-only opponent levels 21 / 22 (the practice player as the opponent: "The practice player"); level 1 and every task unchanged in play
- 10 (11-04): the strings are the oval inside the frame (racket.xml ellipsoid 0.085 x 0.10 m; the hit test contact.rim <= 1 in rally.py and the twin), was a 0.10 m circle (the drawn strings a box) reaching the frame's outside edge
- 9 (G1PPTWIN 11-03): the practice player plays its rallies with a controller trained in the GPU twin (twinstroke:TwinStrokePartner, every control step; internal design notes)
- 8 (G1GATE 11-03): the Engineer reference (the oracle and the practice player) waits between shots 1.70 m from the net (was 1.45 m) and turns back to face the net twice as fast (practice_player/engref.py HOME, YAW_K): the gate drill's back-move feeds and wide returns. The toss for service follows BWF Law 6 (D7): a coin toss drawn from the match seed (plugin.toss_winner; as curling's hammer and billiards' break), its winner chooses to serve or receive first ({'type': 'service'}; default: serve); before, the side named first always served
- (PCAM 11-03, same revision:) every practice world observes its task format's keys (opponent_level in format match only; before, it followed the world's seat count); with core 0.5.21 every practice world draws the match's every-step camera (2 x 480 x 360, latency L)
- 7 (OURGAPS 11-03): the match's 400th hit ends the rally (a let) and the match at once (match.py _hit_cap; before, MAX_HITS was checked only at a point's end, so a rally had no finite length); [termination] declared from the rules; [safe_action] declared per track
- 6 (PPTRAIN 11-02): the practice player reads the shuttle's true state (declared: [devworld.practice_player] truth_state; truthpartner:TruthPartner); the variant hardserve:HardServePartner selectable
- 5 (11-02): the practice player receives (its own toss tracking, early flight fit, re-planned acts) and serves a legal normal / hard rotation, the practice world's first server alternates with the practice seed, and the Engineer reference plans its serve receive earlier (the other's toss tracked from its cameras, the serve's launch prior, its first fit from 2 frames, no walk home before it);
- (D-exg1, 11-02, same revision:) the Engineer reference serves a random legal serve each point; the referee calls shuttles outside the net posts (13.3.2), service positions at the ready step (9.1.3) and shuttles touching a body (13);
- (D-g1fix, 11-02, same revision:) the practice player is the Engineer reference, which anticipates a serve from the toss, has 0.6 / 0.7 x strokes and draws from 30 measured legal serves (12 right / 18 left) scattered per serve;
- (D-g1reach, 11-02, same revision:) the receiver chooses its stance within its service court (stance, Law 9.1.3), and the Engineer reference receives serves with short swings (0.14-0.44 s, rl/g1_recv.npz) from a chosen stance per court
- 4 (G1B1 11-01, the v0.1 release candidate): the Engineer track "nothing given" (10-30 / 10-31: the joint layer's G1 has no walking policy, walking or hold service, plan rows for all 29 joints saturated at the limits, no lifting within a rally (D10 rule D), one GPU per seat, 2 h of preparation, x1) and the pelvis gyro in the pelvis frame (d999f9b12 / #487: it changes what the Engineer observes); the skill layer unchanged.
- Earlier (1: the pilot, 2026-10-13: sports/badminton's opponent and its contact law of gain 4; 2: physical impact, peer opponents, the duel, both tracks, the new framework;
- 3 (10-27 takeover): one reference opponent at platform parity, forehand serve spots, the practice player;
- 3a (10-30): the Engineer track "nothing given" as an experiment; 3b is #492's Athlete x1 planner, not on main)

The practice player's variants (`[devworld.practice_player] player`): `twinstroke:TwinStrokePartner` (default, G1PPTWIN
11-03: the truth practice player's placement, receive stance and serves with a rally controller trained in the GPU twin,
from the serve's delivery or 0.3 s after its own serve to the end of the point; it walks every 2 steps, the controller
runs every step), `truthpartner:TruthPartner` (PPTRAIN-G1 11-02: the Engineer reference planning every shot from the
shuttle's true state), `refpartner:RefPartner` (cameras only), `hardserve:HardServePartner` (cameras, serves drawn
by how often they won reference duels outright), `truthpartner:TruthHardPartner` (both). The Engineer reference
(engref.py + walker_g1.py + rl/: the trained walking policy, the canned stroke library, the receive planned from the
toss, a random legal serve each point) plays robot B through refpartner.py (earlier it
was a held-out opponent).

## What is left

* **The match form (the decision).** At the seat's timing and information the matches are serve contests: in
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
