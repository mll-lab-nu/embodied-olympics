# sports/tennis_g1 — tennis on the Unitree G1 (Engineer track)

Tennis's G1 configuration for the release of 2026-10-21 (the G1 is the common body). The structure is tabletennis_g1's
(PR #293); the ball, the referee's rules and the cameras come from tennis_h1. Revision tennis_g1-4 (2026-10-27): the standard tie-break game to 7, D = 2 (20 ms), a 7 h task cap; tennis_g1-3: the
official opponents are our trained players (L1-L3 at a seat's parity, the BOSS on the true ball), on the court of
revision 2 (the owner's option A: the court on which the trained controller passed the court ladder and B9).
**Not published yet**: the trained weights' licence is pending.

**LICENCE PENDING**: `trained/` holds our trained G1 controllers (RL fine-tunes of ATHLETE's released m14_11 policy,
whose licence is unclear): local branch only, no push, `publish = false`; see `trained/LICENCE-PENDING.txt`.

| | |
|---|---|
| Tasks | `tennis_g1-match-…-engineer-standard` (the platform's G1: levels 1-3 and the BOSS, 4), `…-duel-…-engineer-standard`; Engineer track only |
| Venue | `sim/court.py` `VENUE_ID = "red_g1"`: 11.0 x 5.5 m (inside the ITF red court's range, Appendix VIII), the net 0.80 m flat, the yellow ball, the receiver placed 3.5 m from the net: exactly the court ladder's court (owner, 2026-10-27; deviation G0); the drop serve (D13, `referee.DROP_SERVE`) on. The red court of revision 1 (stage 3 red ball), the orange court, the full court and the wheelchair two-bounce rule are parameter sets; the racket (`HAND`, files in `seat/lib/rackets/`, mounted by `seat/lib/g1_racket.py`, not through bodies/hands): the ATHLETE G1 tennis robot's connector-mounted racket by default (owner, 10-21), the ITF junior 23 in and an adult racket switches; the `athlete` venue (ATHLETE's 10 x 5.5 m training court) a switch |
| World | `sim/g1world.py`: two G1s (g1-4) with the racket on a rigid wrist connector, 1 ms physics, 10 ms control steps; a solid net and posts; the ball beside the physics (`sim/ball.py`): drag, Magnus, Cross's bounce, the net cord, a swept string-plane hit, a two-body impact against the robot's effective mass with its reaction impulse on the racket |
| Robot interface | the library's open-control arbiter (`bodies/control/opencontrol.py`, gains `capped`): joint targets of 29 (or 17) joints, rows, the player's kp / kd within the caps, saturated at the ranges and speed limits, the motor curves; FALCON an optional walker. Reflexes, falls and self-collision as in sport.toml G2 |
| Referee | `sim/referee.py`: the ITF Rules of Tennis 2026 (service, faults, lets, foot faults, Rule 24) with the deviations of sport.toml, one tie-break game to 7 (lead 2, at 10:10 the next point wins); every point bounded (D9), the game too (D8) |
| Opponent | `sim/platform_side.py`: robot B driven through the same joint interface by `trained/g1player.py` in a process of its own (off the world thread): L1 = C1, L2 = C2, L3 = C3 rally network, each with the S1C2 drop serve, the ball from its two cameras (the frames a seat's observe delivers, 6 steps old; drawn and detected as each snapshot is taken); the BOSS (4) = C3 on the true ball (declared asymmetry TG1BOSS). Every command at the seat's D + L with its decision step. The level table: `screen/levels_record.json` (`screen/duel.py`, `screen/levels.py`): PRE-FINE-TUNE at D = 2 (revision 4; trained for D 0-1, weaker at 2; one combined fine-tune after PR #403): L1-L2 17-23, L1-L3 13-27, L2-L3 20-20, BOSS-L3 25-15 decided points; at D = 1 (revision 3) 12-28, 5-35, 26-52, 20-5 |
| Oracle | `builtin_players.TrainedReference`: the L3 program (C3 + S1C2) on the seat's side: the PNG tiles, its own real-time loop (`play`: an observer thread, `status` every 2 steps, non-blocking acts); the scripted baseline stays as the built-in `baseline` (OpenReference, `lowlevel/baseline`) |
| Trained controller | `trained/` (`weights.toml`, loaded only through `trained/g1policy.py`): C1-C3 (rally, training stages 1-3; C3 the best) and S1C2 (the drop serve). LICENCE PENDING. B9, the opponents L1-L3 and BOSS, the oracle |
| B9 | `tests/b9_record.json`, built by `tests/b9.py` from `tests/b9/` (gzipped copies of the runs' results; the runs and how to rerun them: `tests/b9.py`): on this court at the seat's reaction delay 1, four 20-point games of the trained controller: serves 80 / 80, returns of serve 79 / 80 (the gate: >= 90 %), rally shots from the third hit 2693 / 2721 in; the court ladder's game (delay 0) 19 / 20, reproduced point for point on this revision's default world |
| Practice | `plugin.py` practice_config / practice_truth, sport.toml `[devworld]`, `[options] practice_package = "open"`, `[package]`: opponents none (the seat serves every point: `[devworld] none_server`), npc, self (duel); always the duel's world, so no official opponent in practice; trained/, sim/platform_side.py, builtin_players.py, grade.py, lowlevel/ are private_official |
| Practice NPC | `npc/` (`[devworld.npc]`): a scripted camera player of its own in its own container (merged from the NPC branch); easy: against L1-L3 at revision 4 it serves 58/58 in and returns 0/64 of the levels' serves; L1 and L2 return its lob 0/13 and 1/13, L3 5/6 (`screen/npc_strength_record.json`) |
| Toolkit | `seat/toolkit.toml`: the robot-only model and simulator, the kinematics library, the robot library, FALCON / AGILE |

The build logs with every number: eo/tennis_build/WORKLOG.md (revision 1), eo/train/WORKLOG.md (the controller and
the court ladder), eo/tennis_rel/WORKLOG.md (the release build, revision 2).
