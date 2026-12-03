# racing_full — full-size autonomous racing (A2RL / Indy Autonomous Challenge style)

A full-size autonomous single-seater (A2RL EAV24 / Super Formula SF23 class) on seeded 2.8–3.0 km night circuits,
driven through the drive-by-wire interface real autonomous race cars give their computers: throttle, brake,
steering angle and gear at 100 Hz, no traction control, no ABS. Alongside the 1:10 `racing` sport (RoboRacer).
Design, research and prototype: the review repository's internal design notes (reader `?doc=f1full`).

| file | what |
|---|---|
| `sport.toml` | the declarations: formats `time_trial`, `passing` (levels 1–3), `race` (six cars, racing-full-5) and `race7` (the same race with seven cars, racing-full-5.6), deviations D1–D21, exploits E1–E26, score |
| `plugin.py` | the core interface: match, drive-by-wire layer, observation (GNSS/INS, wheel speeds, race control), cameras, /spec |
| `world.py` | the world: scene (road, kerbs, run-off, barrier, floodlights; the physics look has none of them), cars, the scripted defender, the referee (laps by furthest progress, track limits, barrier and wrong-way DNF, yellow sector, contacts, slipstream, passes) |
| `car.py` | the car: one MuJoCo free body on four ray-cast suspension corners; combined-slip Magic-Formula tyres with load sensitivity, downforce and drag, engine, six-speed box, brakes, steering actuator; the formula look (visual meshes, mocap wheels) |
| `grandprix.py` | format `race`: six cars in one world, the grid and rolling start, the race referee (contact blame, track limits, stopped and wrong-way cars, blue flags, weaving, formation, time penalties) and the classification with F1 points |
| `RULES_race.md` | format `race`: the A2RL / FIA sources, every rule mapped to its referee call and constants, the design decisions |
| `series_stats.py` | the persistent series' previous-race feed (your result, lap times, the calls on your car, the classification) |
| `practice_player/racer.py` | the practice racer of every format's practice world (the reference driver with racecraft, fed the other cars' true positions; declared). Where it is strongest: as the passing defender it is harder to pass than the official level 4; in the time trial it drives the reference pace (0.940), below the best model run (Opus 5.5, 0.968); in the race it drives conservatively (follows, passes only on a straight in a free lane, gives way on blue flags, never moves towards a car beside it) |
| `track.py` | seeded circuits (pieces + clothoid ramps, closure, spacing check) and the minimum-curvature line (numpy) |
| `spectator_view.py` | the broadcast view (spectators and the persistent series' previous-race video): the whole circuit as a map with every car a numbered disc, the timing tower, a close view that follows the leader; `Sport.spectator_scene` + `Match.spectator_state`, spectators only |
| `driver.py` | the scripted driver (speed planner + pure pursuit) of the defender and the tests |
| `builtin_players.py` | the reference (camera + INS + /spec only; in `race` it finds the other cars in its camera and races them) and a random policy |
| `screen/` | the step-4 screening hooks and the stage-5 reference hook |
| `assets/formula/` | the full-size formula look: `gen/full.py` warps racing-v4's procedural 1:10 formula body (the user's choice) to SF23 proportions; `formula_full_lo.npz` (MuJoCo), `tex/` numbers |

Every vehicle number with its source or "est." is in `car.py` PARAMS and the design report §2.5.

Machine of format `race` (both race tasks): one GCP c4d-highcpu-96 (96 vCPU, 180 GB). Six 8-vCPU seats and a 16-vCPU
world (66 vCPU of 96); each seat has 28 GiB (player 23 + practice service 4 + practice racer 1), so 6 x 28 + the
world's 8 = 176 GiB of 180 (`sport.toml [machine.format_size.race]`). The 11-05 full-load runs on that machine held
each seat at a peak of about 14.5 GB (no OOM). The persistent series (three races, the seats' disks carried over)
needs at least 200 GB of disk on the machine.

Machine of format `race7` (one fresh race of seven): the same seats and world, 7 x 8 + 16 + 2 = 74 vCPU of 96 and
7 x 28 + 8 = 204 GiB, so one GCP c4d-standard-96 (365 GiB; the machine the official six-car races ran on), never a
c4d-highcpu-96 (`sport.toml [machine.format_size.race7]`).
