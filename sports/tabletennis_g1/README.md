# sports/tabletennis_g1 — table tennis on the Unitree G1 (Engineer track)

Table tennis's main configuration since the user's decision of 2026-10-21 (the G1 is the unified humanoid body; the
Franka-on-a-rail sport `sports/tabletennis` stays as a test bed). Body and venue are one unit: the venue is the ITTF
table, net and ball of the table-tennis family with the deviations of `sport.toml` (D13 and D14 are what the G1's
feasibility gate needed).

| | |
|---|---|
| Tasks | `tabletennis_g1-match-…-engineer-standard` (fixed opponent, levels 1-3 and the BOSS level 4), `…-duel-…-engineer-standard`, `…-match-…-engineer-persistent-standard` (the Series release); Engineer track only (no skill layer) |
| World | `sim/g1world.py`: the venue (`sim/scene/tt_venue.xml`: wallclock-15's ball, table, net, ball-table and ball-blade pairs) + two G1s of the robot library with the paddle re-weighed to a real racket (0.22 kg); 1 ms physics, 10 ms control steps |
| Robot interface | the library's open-control arbiter (`bodies/control/opencontrol.py`, gains `capped`): joint targets of 29 (or 17) joints, one row or up to 300, the player's kp / kd (any non-negative value, clipped at the simulator's stability bound) on the joint sensors' noisy reading (#417), saturated at the ranges and speed limits, the motors' torque-speed curves; no walking service (g1tt-10: the legs are the program's; `seat/lib/g1_hold.py`). Reflexes (speed, table), falls and self-collision as in `sport.toml` G2 |
| Referee | `sim/g1duel.py` (from `duel.py` duel-wallclock-12): the service by the players (`sim/serve.py`: ITTF 2.6 + D13 0.3 m + D14 the service zone), 2 serves each, lets, expedite (13 returns, 30 s a point), the 16-point guard; each point starts with both robots standing at home (G3) |
| Opponent | `sim/opponent.py` (private): a peer G1 on the same joint interface, driven by our learned whole-body striker (`lowlevel/reference/striker.py`, `g1tt_striker.npz` = branch g1-tt checkpoint p1_last, actor only) at 50 Hz, its commands at the seat's timing (core 0.5.0: e = r + L, L = 0); perception: levels 1-2 the ball's position at 100 Hz with the cameras' latency and 2.0 / 0.6 cm noise, level 3 the lagged true state with the true spin (declared asymmetry TP1), level 4 BOSS the true state (TP2); strokes chosen by the striker's measured capability (`lowlevel/reference/rallyplan.py`, `g1tt_capnet.npz`), serves from `lowlevel/reference/ttplan.py`, planned in their own process (`sim/opp_worker.py`); a platform seat (g1tt-10, core 0.5.6 `core/platform_seat.py`: `Match.platform_observe` after each step, `Sport.platform_program` on the seat's own CPUs off the world thread, its commands through `Match.apply`); platform parity (core 0.4.7 / 0.5.0): every command at the seat's L, the ball at the seat camera's latency (g1tt-2) |
| Oracle | `builtin_players.OpenReference`: camera-only decisions (the family's reference perception) + the striker driving all 29 joints (live: a 50 Hz control thread, `lowlevel/reference/control_loop.py`) |
| Practice | `sim/devworld.py`: the ball machine (opponent `none`: the other side is off the field, robot B is not built), the practice player (opponent `practice_player`, `practice_player/partner.py`), self-play in the duel (`self`); never the official opponent |
| Feasibility | `screen/b9.py` (the strict B9 in this world and interface) and its record `tests/b9_record.json`; `screen/serve_cal.py` (the G1 serve repertoire), `screen/levels.py` (the level matrix and the mirror matches) |

The handoff with every number: `review-notes/handoff/g1tt_v2_1021.md`.
