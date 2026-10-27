# sports/tennis_g1 — tennis on the Unitree G1 (Engineer track)

Tennis's G1 configuration for the release of 2026-10-21 (the G1 is the common body). The structure is tabletennis_g1's
(PR #293); the ball, the referee's rules and the cameras come from tennis_h1. **Not published yet**: the trained
whole-body controller, B9 and the real opponents L1-L3 are still to come; the opponent at every level is a scripted
placeholder.

| | |
|---|---|
| Tasks | `tennis_g1-match-…-engineer-standard` (the platform's G1, levels 1-3: a placeholder at every level), `…-duel-…-engineer-standard`; Engineer track only |
| Venue | `sim/court.py`: the ITF red court of Appendix VIII (10.97 x 4.27 m, net 0.80 m) with the stage 3 red ball (owner, 2026-10-21); the orange court, the full court and the wheelchair two-bounce rule are parameter sets (`VENUE_ID`); the racket (`HAND`, files in `seat/lib/rackets/`, mounted by `seat/lib/g1_racket.py`, not through bodies/hands): the ATHLETE G1 tennis robot's connector-mounted racket by default (owner, 10-21), the ITF junior 23 in and an adult racket switches; the `athlete` venue (ATHLETE's 10 x 5.5 m training court) a candidate; a drop-serve rule (D13, the ITF wheelchair rules c iii) behind a switch, off |
| World | `sim/g1world.py`: two G1s (g1-4) with the racket on a rigid wrist connector, 1 ms physics, 10 ms control steps; a solid net and posts; the ball beside the physics (`sim/ball.py`): drag, Magnus, Cross's bounce, the net cord, a swept string-plane hit, a two-body impact against the robot's effective mass with its reaction impulse on the racket |
| Robot interface | the library's open-control arbiter (`bodies/control/opencontrol.py`, gains `capped`): joint targets of 29 (or 17) joints, rows, the player's kp / kd within the caps, saturated at the ranges and speed limits, the motor curves; FALCON an optional walker. Reflexes, falls and self-collision as in sport.toml G2 |
| Referee | `sim/referee.py`: the ITF Rules of Tennis 2026 (service, faults, lets, foot faults, Rule 24) with the deviations of sport.toml, one game to 5 in the tie-break order; every point bounded (D9), the game too (D8) |
| Opponent | `sim/platform_side.py`: robot B driven through the same joint interface by `lowlevel/baseline/g1bot.py` (a scripted baseline: FALCON footwork, an arc swing planned with the kinematics library, learnt on rehearsals in the robot-only simulator), planned off the world thread (`Match.platform_commands`), true state (a declared privilege). PLACEHOLDER |
| Oracle | `builtin_players.OpenReference`: the same baseline on the camera images (detection, triangulation, a flight fit) |
| Toolkit | `seat/toolkit.toml`: the robot-only model and simulator, the kinematics library, the robot library, FALCON / AGILE |

The build log with every number: the WORKLOG of the build (eo/tennis_build/WORKLOG.md).
