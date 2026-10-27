# badminton_g1: robot badminton with Unitree G1 humanoids

The main badminton configuration of Embodied Olympics (decided 2026-10-21: the Unitree G1 is the unified humanoid body;
`sports/badminton`, a Franka Panda on a gantry, stays as a test bed). Built from the G1 pilot of 2026-10-13..16
(`archive/20261020/local/g1-badminton`), with three changes:

1. **Physical racket-shuttle contact, no gain.** The strings meet the shuttle by a rigid-body impact (`contact.py`):
   the shuttle (5.1 g) and the robot's effective mass at the contact point (from its own MuJoCo model,
   `1 / (n' J M^-1 J' n)`: arm, racket and body, 0.05-0.3 kg along the face normal) exchange an impulse
   `(1 + e) u / (1/m_s + 1/m)` along the normal, Coulomb friction (0.4) along the face, the robot gets the opposite
   impulse. e = 0.52 at the head centre (falls by 30 % towards the frame). A resting shuttle leaves at ~1.4-1.5 x the
   head's normal speed. The pilot and the Franka sport used `4 x head speed` (a gain); that is gone.
2. **Peer opponents.** The scripted opponents of format match are G1s with the same racket and the same skill layer
   (`opponent.py`: decisions from the true state plus noise, lowered by the same `act.py` on a copy of their robot),
   planned off the world thread (`Match.platform_commands`).
3. **The new framework.** Gen-2 Tasks: formats `match-l1/-l2/-l3` (one Task per opponent level) and `duel`; tracks
   Athlete (skill layer: `act`, `move`, `toss`, `none`) and Engineer (joint layer: `plan` rows for the waist and
   arms, `walk`, `walk_to`, `release`, `toss`); a persistent (Series) variant of the L1 match on both tracks; the
   practice world with public opponents only (`none`: a shuttle machine; `self` in the duel; never L1-L3).

## Files

| File | What |
|---|---|
| `court.py` | the court at `SCALE` of BWF, the net, the shuttle's flight (drag), the launch solver, the serve's rules |
| `contact.py` | the impact law (`impact`) and its inverse for players (`solve`: the head state that sends a shuttle from v_in to v_out without slip) |
| `robot.py`, `world.py` | one G1 with the racket per MuJoCo model (FALCON on the legs, the library's arbiter); effective mass, impulses, previews, snapshots |
| `rally.py` | the shuttle between the two worlds: flight, the string-plane crossing, the impact |
| `match.py` | two worlds in lockstep, the referee (serve laws, feet rule, faults, scoring, caps) |
| `plan.py` | the swing planner (beach volleyball's, the racket as the tool, the head's full velocity, backswing profiles) |
| `act.py` | the skill layer's lowering: stance, swing, previews and corrections, execution scatter |
| `strokes.py` | the stroke search (contacts on the flight x stances the walk reaches x aims), the serve's options |
| `opponent.py` | the scripted peers (levels 1-3) and their serve repertoire (`opp_serves.json`) |
| `scene.py`, `perceive.py` | the head cameras' drawing; cork detection and the ray fit |
| `plugin.py`, `skill_api.py`, `sport.toml`, `grade.py`, `builtin_players.py` | contract 2, the skill contracts, the declarations, the grade hook, the reference player |
| `diag/gate.py`, `diag/mirror.py`, `diag/repertoire.py` | the feasibility gate, brain-vs-brain matches, the repertoire builder (not in the simulator) |

Walking: `navigate.py`, `waiting.py` (copies of beach volleyball's, byte-identical).

## The feasibility gate (B9)

Principle (decided): an upper-bound player under the real limits must return at least 90 % of the legal serves. Body and
venue are one unit, so the gate was run per court size, every serve and every return played in full simulation:

* **Legal serves** = what a G1 server delivers legally: at its spot, the toss 0.35 m above a contact at 0.95-1.10 m,
  a grid of 5 x 7 targets over the receiver's diagonal service court x 3 launch families (105 plans per court side),
  each served through the platform's act (`act.lower`: the swing previewed and corrected, execution scatter), the
  shuttle hit by the impact law; legal = hit below 1.15 m, upwards, landing in the service court, the feet within 3 cm.
* **Upper-bound receiver**: the true shuttle state at the serve's hit (reaction 0; also 0.2 s), the stroke search of
  `strokes.py` (contacts every 20 ms on the flight x 30 stance offsets the predicted walk reaches x 7 aims; IK screen),
  each try lowered by the same act (scatter on) and played in full on a copy; success = the return lands in the
  server's court with no fall and no self-collision warning; up to 40 tries.

Results (2026-10-21; README numbers from `diag/gate.py`, data in the review repo `screening/g1bm_v2/`):

| Court (x BWF) | Server's court | Receiver's reaction | Legal serves | Returned clean | Rate | Attempts | Per attempt | 1st attempt |
|---|---|---|---|---|---|---|---|---|
| 0.4 | right | 0 | 42 | 39 | 92.9 % | 147 | 26.5 % | 16 |
| 0.4 | left | 0 | 39 | 33; 35 with up to 120 tries | 84.6 % | 395 | 8.4 % | 2 |
| **0.4** | **both** | **0** | **81** | **72; 74 with up to 120 tries** | **88.9 %; 91.4 %** | 542 | 13.3 % | 18 |
| 0.4 | both | 0.2 s | 81 | 65 | 80.2 % | 535 | 12.1 % | 21 |
| 0.4 (earlier build: swing lead 0.2 s) | both | 0 | 97 | 89 | 91.8 % | 839 | 10.6 % | 12 |
| 0.45 (earlier build, right only) | right | 0 | 54 | 48 | 88.9 % | 330 | 14.5 % | 9 |
| 0.5 (earlier build, right only) | right | 0 | 36 | 29 | 80.6 % | 122 | 23.8 % | 6 |

"Attempts": strokes tried in full simulation (at most 40 a serve); "per attempt": clean returns / attempts. Most
failures are "no stance the walk reaches in time" (the deep corners of the left service court); two ran out of the
40 tries and were returned with up to 120 (44 tries each).

Verdict: the court at **0.4** of BWF (the pilot's), the net kept at 1.524 m, the serve rules and the shuttle unchanged,
is the configuration closest to BWF that reaches the line: 91.4 % of the 81 legal serves at reaction 0 with the upper bound's search allowed 120 tries (88.9 % if it stops at 40, 80.2 % with a 0.2 s reaction); 0.45 (88.9 %) and 0.5 (80.6 %) do not. Venue deviations: D8 (court x 0.4); no net, serve or
shuttle deviation was needed. Robot-model deviation: D9 (one self-collision pair of the library's G1 left out: the
torso's convex hull against the shoulder roll link's cylinder, which the hull swallows at any inward shoulder roll,
+0.05 rad, while the real G1 adducts to +1.59 rad; without it no fast underhand stroke was clean).

What the gate found about the body: the G1's racket head reaches 3-7 m/s in clean strokes (arms only; FALCON keeps
the feet within 0.3 cm during a serve); swings that also turn the torso (a port of tennis_h1's swing) reach the speed
more easily but make FALCON step 15-40 cm, which breaks the serve's feet rule, so the platform's stroke keeps the
waist still. Failures are mostly "no stance reachable in time" (deep corners) and racket poses the arm cannot take.

## Opponent levels

Peers: the same body, racket and skill layer, deciding from the true shuttle state plus noise, held to a planning
budget like a seat's (a decision takes effect 50 control steps later; a seat's act D + L = 22): L1 reacts 0.15 s
after your hit with 1 cm / 0.10 m/s of noise, aims deep and central, tries 2 strokes; L2 0.10 s, 0.6 cm / 0.06 m/s,
away from you, 3 strokes; L3 0.05 s, 0.3 cm / 0.03 m/s, every aim incl. short, 4 strokes. Each looks again 1 s
before its planned contact (a fifth of the noise) and plans that stroke again, and rehearses every candidate stroke on
a copy of its robot against the shuttle as it sees it (the platform's privilege; a seat's act is previewed on the
robot only). It serves from a repertoire of 97 serves a G1 delivered legally in the gate (`opp_serves.json`), high or
short by level. Winnability: brain-vs-brain matches in process (diag/mirror.py, both sides
scripted, the platform's skill layer for both; first side serves first): L3 vs L1 11:4, 11:2, 11:6 (seeds 1, 2, 6);
L1 vs L3 2:11; L2 vs L1 5:11; L1 vs L1 11:3; L2 vs L2 11:8 (no falls in any). So L1 is winnable by a stronger player
of the same body; the serve decides most points (8-12 of 13-19 a match end on a serve the receiver cannot reach in
time), rallies are short (0-12 rally hits a match). The camera reference (builtin_players.Reference) lost 1:11 to L1
in the eo smoke (it returns no serve yet: README "What is left").

## GPU tier (not built)

What a GPU training world for this sport needs:

1. **A batched world**: the G1 + racket model in MuJoCo Warp / MJX (the 25k visual meshes dropped; collision geoms as
   capsules / convex hulls; the 610 self-collision pairs reduced to the arm-vs-body set the stroke can reach), the
   library's arbiter servo (PD + Unitree's torque-speed curves) and FALCON's policy (a 5-frame MLP, weights in
   `bodies/unitree_g1/policy`) as batched GPU ops, 1 kHz physics (or 500 Hz validated against the 1 kHz CPU world).
2. **The shuttle and the impact on GPU**: the drag integrator and `contact.impact` with the effective mass from the
   batched `J M^-1 J'` (MJX has the mass matrix factor); the referee as a vectorised state machine (serve, faults,
   landing, scoring).
3. **Opponents that fit a GPU loop**: the scripted peers here plan with IK and previews on the CPU (seconds per
   decision); a training world needs the public shuttle machine (the practice `none` feeder, vectorised) and self-play.
4. **Observations**: proprioception and the true shuttle state for a teacher; for camera students a batched renderer
   (MuJoCo Warp's ray caster or Madrona) of the two head cameras at 480 x 360, or a distilled detector.
5. **Interface and checks**: a vectorised practice API (reset / step with the Engineer track's joint commands at
   100 Hz); a sim-to-sim check that a policy trained on the GPU world keeps its return rate in the CPU match world
   (the official world stays the CPU one: exact replays); seat resources with `gpus = 1` in the TaskSpec.

## What is left

* The camera reference player (the Athlete oracle) serves legally but does not return serves yet (its tracker fit and
  contact choice need the work the pilot's camera player had); the Engineer oracle walks and swings one canned
  forehand (a smoke oracle, not a strong player).
* The gate's left service court (84.6 %) and the 0.2 s reaction (80.2 %) are below the line: the deep corners are out
  of a walking G1's reach in time.
* The opponents' planning p90 is 12-23 s of CPU per decision on a loaded host (budget: 50 steps = 10 s at x20):
  late platform commands in real time on a busy host (none in the host-2 smoke: platform_late 0 of 10).
* L (skill 20 steps) and the camera latency (6) are provisional: re-measure on the task's image under the full load.
* Goldens: one (`duel-idle-s1-A`, the serve-fault path); a played golden (match-l1, reference) is still to record.
* tools/check stages 2-6 (the generic suite with full in-process matches, fairness, the reference check) not run.

