# sports/tennis_g1 — tennis on the Unitree G1 (Engineer track)

Tennis's G1 configuration for the release of 2026-10-21 (the G1 is the common body). The structure is tabletennis_g1's
(PR #293); the ball, the referee's rules and the cameras come from tennis_h1. Revision tennis_g1-2 (2026-10-27, the
owner's option A): the court on which our trained controller passed the court ladder and B9. **Not published yet**:
the real opponents L1-L3 / BOSS and the practice NPC are still to come (the opponent at every level is a scripted
placeholder), and the trained weights' licence is pending.

**LICENCE PENDING**: `trained/` holds our trained G1 controllers (RL fine-tunes of ATHLETE's released m14_11 policy,
whose licence is unclear): local branch only, no push, `publish = false`; see `trained/LICENCE-PENDING.txt`.

| | |
|---|---|
| Tasks | `tennis_g1-match-…-engineer-standard` (the platform's G1, levels 1-3: a placeholder at every level), `…-duel-…-engineer-standard`; Engineer track only |
| Venue | `sim/court.py` `VENUE_ID = "red_g1"`: 11.0 x 5.5 m (inside the ITF red court's range, Appendix VIII), the net 0.80 m flat, the yellow ball, the receiver placed 3.5 m from the net: exactly the court ladder's court (owner, 2026-10-27; deviation G0); the drop serve (D13, `referee.DROP_SERVE`) on. The red court of revision 1 (stage 3 red ball), the orange court, the full court and the wheelchair two-bounce rule are parameter sets; the racket (`HAND`, files in `seat/lib/rackets/`, mounted by `seat/lib/g1_racket.py`, not through bodies/hands): the ATHLETE G1 tennis robot's connector-mounted racket by default (owner, 10-21), the ITF junior 23 in and an adult racket switches; the `athlete` venue (ATHLETE's 10 x 5.5 m training court) a switch |
| World | `sim/g1world.py`: two G1s (g1-4) with the racket on a rigid wrist connector, 1 ms physics, 10 ms control steps; a solid net and posts; the ball beside the physics (`sim/ball.py`): drag, Magnus, Cross's bounce, the net cord, a swept string-plane hit, a two-body impact against the robot's effective mass with its reaction impulse on the racket |
| Robot interface | the library's open-control arbiter (`bodies/control/opencontrol.py`, gains `capped`): joint targets of 29 (or 17) joints, rows, the player's kp / kd within the caps, saturated at the ranges and speed limits, the motor curves; FALCON an optional walker. Reflexes, falls and self-collision as in sport.toml G2 |
| Referee | `sim/referee.py`: the ITF Rules of Tennis 2026 (service, faults, lets, foot faults, Rule 24) with the deviations of sport.toml, one game to 5 in the tie-break order; every point bounded (D9), the game too (D8) |
| Opponent | `sim/platform_side.py`: robot B driven through the same joint interface by `lowlevel/baseline/g1bot.py` (a scripted baseline: FALCON footwork, an arc swing planned with the kinematics library, learnt on rehearsals in the robot-only simulator), planned off the world thread (`Match.platform_commands`), true state (a declared privilege). PLACEHOLDER |
| Oracle | `builtin_players.OpenReference`: the same baseline on the camera images (detection, triangulation, a flight fit) |
| Trained controller | `trained/` (`weights.toml`, loaded only through `trained/g1policy.py`): C1-C3 (rally, training stages 1-3; C3 the best) and S1C2 (the drop serve). LICENCE PENDING. Used by B9 now; the platform's opponents next |
| B9 | `tests/b9_record.json`, built by `tests/b9.py` from `tests/b9/` (gzipped copies of the runs' results; the runs and how to rerun them: `tests/b9.py`): on this court at the seat's reaction delay 1, four 20-point games of the trained controller: serves 80 / 80, returns of serve 79 / 80 (the gate: >= 90 %), rally shots from the third hit 2693 / 2721 in; the court ladder's game (delay 0) 19 / 20, reproduced point for point on this revision's default world |
| Toolkit | `seat/toolkit.toml`: the robot-only model and simulator, the kinematics library, the robot library, FALCON / AGILE |

The build logs with every number: eo/tennis_build/WORKLOG.md (revision 1), eo/train/WORKLOG.md (the controller and
the court ladder), eo/tennis_rel/WORKLOG.md (the release build, revision 2).
