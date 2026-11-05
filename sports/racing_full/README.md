# racing_full — full-size autonomous racing (A2RL / Indy Autonomous Challenge style)

A full-size autonomous single-seater (A2RL EAV24 / Super Formula SF23 class) on seeded 2.8–3.0 km night circuits,
driven through the drive-by-wire interface real autonomous race cars give their computers: throttle, brake,
steering angle and gear at 100 Hz, no traction control, no ABS. Alongside the 1:10 `racing` sport (RoboRacer).
Design, research and prototype: the review repository's `screening/f1full_zh.md` (reader `?doc=f1full`).

| file | what |
|---|---|
| `sport.toml` | the declarations: formats `time_trial`, `passing` (levels 1–4) and `race` (six cars, racing-full-5), deviations D1–D19, exploits E1–E24, score |
| `plugin.py` | the core interface: match, drive-by-wire layer, observation (GNSS/INS, wheel speeds, race control), cameras, /spec |
| `world.py` | the world: scene (road, kerbs, run-off, barrier, floodlights; the physics look has none of them), cars, the scripted defender, the referee (laps by furthest progress, track limits, barrier and wrong-way DNF, yellow sector, contacts, slipstream, passes) |
| `car.py` | the car: one MuJoCo free body on four ray-cast suspension corners; combined-slip Magic-Formula tyres with load sensitivity, downforce and drag, engine, six-speed box, brakes, steering actuator; the formula look (visual meshes, mocap wheels) |
| `grandprix.py` | format `race`: six cars in one world, the grid and rolling start, the race referee (contact blame, track limits, stopped and wrong-way cars, blue flags, weaving, formation, time penalties) and the classification with F1 points |
| `RULES_race.md` | format `race`: the A2RL / FIA sources, every rule mapped to its referee call and constants, the design decisions |
| `series_stats.py` | the persistent series' previous-race feed (your result, lap times, the calls on your car, the classification) |
| `practice_player/racer.py` | the practice racer of format `race` (the reference race driver fed the other cars' true positions; declared) |
| `track.py` | seeded circuits (pieces + clothoid ramps, closure, spacing check) and the minimum-curvature line (numpy) |
| `driver.py` | the scripted driver (speed planner + pure pursuit) of the defender and the tests |
| `builtin_players.py` | the reference (camera + INS + /spec only; in `race` it finds the other cars in its camera and races them) and a random policy |
| `screen/` | the step-4 screening hooks and the stage-5 reference hook |
| `assets/formula/` | the full-size formula look: `gen/full.py` warps racing-v4's procedural 1:10 formula body (the user's choice) to SF23 proportions; `formula_full_lo.npz` (MuJoCo), `tex/` numbers |

Every vehicle number with its source or "est." is in `car.py` PARAMS and the design report §2.5.
