# racing_full — full-size autonomous racing (A2RL / Indy Autonomous Challenge style)

A full-size autonomous single-seater (A2RL EAV24 / Super Formula SF23 class) on seeded 2.8–3.0 km night circuits,
driven through the drive-by-wire interface real autonomous race cars give their computers: throttle, brake,
steering angle and gear at 100 Hz, no traction control, no ABS. Alongside the 1:10 `racing` sport (RoboRacer).
Design, research and prototype: the review repository's `screening/f1full_zh.md` (reader `?doc=f1full`).

| file | what |
|---|---|
| `sport.toml` | the declarations: formats `time_trial` and `passing` (levels 1–4), deviations D1–D9, exploits, score |
| `plugin.py` | the core interface: match, drive-by-wire layer, observation (GNSS/INS, wheel speeds, race control), cameras, /spec |
| `world.py` | the world: scene (road, kerbs, run-off, barrier, floodlights; the physics look has none of them), cars, the scripted defender, the referee (laps, track limits, barrier DNF, yellow sector, contacts, slipstream, passes) |
| `car.py` | the car: one MuJoCo free body on four ray-cast suspension corners; combined-slip Magic-Formula tyres with load sensitivity, downforce and drag, engine, six-speed box, brakes, steering actuator; the formula look (visual meshes, mocap wheels) |
| `track.py` | seeded circuits (pieces + clothoid ramps, closure, spacing check) and the minimum-curvature line (numpy) |
| `driver.py` | the scripted driver (speed planner + pure pursuit) of the defender and the tests |
| `builtin_players.py` | the reference (camera + INS + /spec only) and a random policy |
| `screen/` | the step-4 screening hooks and the stage-5 reference hook |
| `assets/formula/` | the full-size formula look: `gen/full.py` warps racing-v4's procedural 1:10 formula body (the user's choice) to SF23 proportions; `formula_full_lo.npz` (MuJoCo), `tex/` numbers |

Every vehicle number with its source or "est." is in `car.py` PARAMS and the design report §2.5.
