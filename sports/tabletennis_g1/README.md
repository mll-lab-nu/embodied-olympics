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
| Opponent | `sim/opponent.py` (private): a peer G1 on the same joint interface, driven by our learned whole-body striker (`lowlevel/reference/striker.py`, `g1tt_striker.npz` = branch g1-tt checkpoint p1_last, actor only) at 50 Hz, its commands at the seat's timing (core 0.5.0: e = r + L, L = 0); perception: levels 1-2 the ball's position at 100 Hz with the cameras' latency and 2.0 / 0.6 cm noise, level 3 the lagged true state with the true spin (declared asymmetry TP1), level 4 BOSS the true state (TP2; not an official level since g1tt-11); strokes chosen by the striker's measured capability (`lowlevel/reference/rallyplan.py`, `g1tt_capnet.npz`), serves from `lowlevel/reference/ttplan.py`, planned in their own process (`sim/opp_worker.py`); a platform seat (g1tt-10, core 0.5.6 `core/platform_seat.py`: `Match.platform_observe` after each step, `Sport.platform_program` on the seat's own CPUs off the world thread, its commands through `Match.apply`); platform parity (core 0.4.7 / 0.5.0): every command at the seat's L, the ball at the seat camera's latency (g1tt-2) |
| Oracle | `builtin_players.OpenReference`: camera-only decisions (the family's reference perception) + the striker driving all 29 joints (live: a 50 Hz control thread, `lowlevel/reference/control_loop.py`) |
| Practice | `sim/devworld.py`: the ball machine (opponent `none`: the other side is off the field, robot B is not built), the practice player (opponent `practice_player`, below), self-play in the duel (`self`); never the official opponent |
| Feasibility | `screen/b9.py` (the strict B9 in this world and interface) and its record `tests/b9_record.json`; `screen/serve_cal.py` (the G1 serve repertoire), `screen/levels.py` (the level matrix and the mirror matches) |

The handoff with every number: `review-notes/handoff/g1tt_v2_1021.md`.

## The opponent's decisions (not published to seats)

`sport.toml` is in every seat's practice tree, and `[spec] opponent` (in /spec, RULES.md and the instructions) is the
seats' whole description of the opponent: what it sees, how it acts, its level (BLACKBOX, Chi 11-04). How it decides
is recorded here, for the platform only (`sim/opponent.py LEVELS`):

| level | perception | decision after your contact | re-plans | aim (from the net, off the centre line) | serves |
|---|---|---|---|---|---|
| 1 | the ball at the cameras' latency (2 steps), 2.0 cm error per axis | 0.34 s | up to 4, every 0.06 s | 0.95 m, 0.05 m | one central serve |
| 2 | the same, 0.6 cm error | 0.26 s | up to 12, every 0.03 s, again after the bounce | 0.75 m, 0.40 m away from your stroke | two (seeded order) |
| 3 | TP1: the true position and velocity 2 steps old (0.6 cm, 5 cm/s error) and the true spin, rolled out in the venue's ball model | 0.14 s | up to 10, every 0.05 s | 0.80 m, 0.45 m away | three (seeded order) |
| 4 (BOSS, not official since g1tt-11) | TP2: the true state at its decision step | 0.10 s | up to 10 | 0.80 m, 0.45 m | three |

Every level: the learned whole-body striker at 50 Hz, the stroke chosen by the striker's measured capability
(`rallyplan.py`, `g1tt_capnet.npz`) preferring its level's aim, a seeded mixed choice among options within 0.03 of the
best (levels 2-3), every rally decision used 60 ms after the view it was planned from (its planning budget,
`PLAN_STEPS`), its own commands taking effect at the next control step after they are decided. Its level sets only what
it perceives and decides, never its robot or controller.

## The practice player

`[devworld.practice_player] player = "refpartner:RefPartner"` (g1tt-12, C3-strong, Chi 11-04: "the practice player is
our strongest program"): our reference program playing the other G1, with the ball's true position (declared
`truth_state`: its own seat in a practice world reads `state.robot.practice_truth`, the positions at the steps its
cameras' frames would show, latency 2 steps, while a ball comes to it; `realtime_images = false`). Its code is its own
copy of the reference (`practice_player/refplayer.py` from `builtin_players.py`, `practice_player/refkit/` from
`lowlevel/reference/`), built by `screen/make_refpartner.py`: no official module is imported and no file has an official
file's content (`framework/task/practice.py`), but **the striker's weights are the same network** as the reference's and
the platform opponent's body controller (`refkit/g1tt_striker.npz` re-saved from `lowlevel/reference/g1tt_striker.npz`).
Its decisions (perception, aim, serves) are the reference's, not any official level's. Strength: `sport.toml
[devworld.practice_player] strength` (`screen/practice_player_hooks.py`).

Re-test level 21 (11-04, Chi item 3, as badminton_g1 #665 / #661): `[devworld.practice_player] platform_levels = [21]`
copies `practice_player/` into the simulator directory (`[package] private_official`, never a seat). At level 21 the
world's opponent is `sim/opponent.py` `PartnerProgram`: RefPartner on robot B with its practice-world view (the
whitelisted state plus `state.robot.practice_truth`, no images) and /spec, every 2 control steps, its act checked by the
joint layer's `validate`, in the platform seat. Level 21 is used only by `retest.toml` (the strongest re-test tier); it
is never a task level (`tests/test_tabletennis_g1.py` `test_retest_level_is_never_offered`).

Variants: `partner:Partner` (up to g1tt-11: a camera-only program of its own with an earlier striker checkpoint,
`partner_body.npz`; vs L1 1/10 at g1tt-10, too weak for C3-strong), kept selectable.

## Revision history

What each `sport.toml` revision changed (moved here from sport.toml's comments on 11-04, BLACKBOX: the seats' practice
trees carry sport.toml, so it names no detail of the platform's players).

- g1tt-12 (2026-11-04, Chi 11-04): one game to 11 (from 10:10 a lead of 2, at 14:14 the next point wins; at most 29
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
