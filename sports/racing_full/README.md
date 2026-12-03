# racing_full — full-size autonomous racing (A2RL / Indy Autonomous Challenge style)

A full-size autonomous single-seater (A2RL EAV24 / Super Formula SF23 class: 750 kg, 405 kW, six gears, downforce,
slick tyres) on seeded 2.8–3.0 km night circuits, driven through the drive-by-wire interface real autonomous race cars
give their computers: throttle, brake, steering angle and gear at 100 Hz, no traction control, no ABS. The rule sources
are A2RL's published race format, the Indy Autonomous Challenge passing-competition rules and FIA practice
(`sport.toml [rulebook]`, `RULES_race.md`), with the deviations D1–D21 of `sport.toml`. All tasks are Engineer tasks in
real time with 1 h of preparation: `time_trial`, `passing`, `race` (fresh and persistent) and `race7`.

## Tasks

The committed Tasks of this sport, all on the Engineer track, and the board each one is ranked on (README,
"The 18 sports"). An unranked variant plays the same way, but no board ranks it.

| Task (directory under `tasks/`) | Task key | Board |
|---|---|---|
| `racing_full-passing-engineer-standard` | `racing-full-passing-engineer` | unranked variant |
| `racing_full-race-engineer-persistent-standard` | `racing-full-race-engineer-persistent` | Continual board |
| `racing_full-race-engineer-standard` | `racing-full-race-engineer` | unranked variant |
| `racing_full-race7-engineer-standard` | `racing-full-race7-engineer` | Episodic board |
| `racing_full-time_trial-engineer-standard` | `racing-full-time-trial-engineer` | unranked variant |

One match with the built-in reference player in every seat (Docker; machine and images: docs/QUICKSTART.md):

```bash
./eo run --task racing-full-time-trial-engineer --entry oracle
```

A Continual series on a persistent Task: `./eo series` (tools/continual/README.md). Athlete-track Tasks
(the skill layer, unranked) are not committed; `python3 tools/generate.py ensure <task key>` writes one into
`build/tasks/` on demand.

## Formats

| Format | What it is |
|---|---|
| `time_trial` | two runs of two timed laps alone; track limits delete a lap, the barrier ends the run, run 2 has a double-yellow sector; the score is the reference lap time over your best valid lap |
| `passing` | overtake a scripted defender on its own racing line, after the IAC passing competition; levels 1–3: the defender at 0.80 / 0.94 / 0.96 of the reference pace (`screen/levels_1106.json`) |
| `race` | six cars, one per seat, one circuit, one world (`grandprix.py`): rolling start, 10 laps for the leader, the race referee, F1 points; persistent as a series of three races |
| `race7` | the same race with seven cars (points 25-18-15-12-10-8-6), one fresh race |

## Interface

- Actions: throttle, brake, steering and gear through the drive-by-wire layer (`plugin.py`), every 10 ms control step.
- Observation (`[observation]`, `[spec] sensors`): a GNSS/INS fix with white noise, the four wheel speeds, engine rpm,
  gear, the applied commands, lap timing, the referee's calls on your car and race control (flags, penalties, the
  timing screen). One front onboard camera on the roll-hoop sensor crown (480 x 270, 60 deg vertical), every frame 2
  control steps (20 ms) old. No other car's position: the other cars only from the camera.

## Files

| File | What it is |
|---|---|
| `sport.toml` | the declarations: formats, deviations D1–D21, exploits E1–E26, score, machine sizes |
| `plugin.py` | the core interface: match, drive-by-wire layer, observation (GNSS/INS, wheel speeds, race control), cameras, /spec |
| `world.py` | the world: scene (road, kerbs, run-off, barrier, floodlights; the physics look has none of them), cars, the scripted defender, the referee (laps by furthest progress, track limits, barrier and wrong-way DNF, yellow sector, contacts, slipstream, passes) |
| `car.py` | the car: one MuJoCo free body on four ray-cast suspension corners; combined-slip Magic-Formula tyres with load sensitivity, downforce and drag, engine, six-speed box, brakes, steering actuator; the formula look. Every vehicle number with its source or "est." is in `PARAMS` |
| `grandprix.py` | formats `race` and `race7`: the cars in one world, the grid and rolling start, the race referee (contact blame, track limits, stopped and wrong-way cars, blue flags, weaving, formation, time penalties) and the classification with F1 points |
| `RULES_race.md` | format `race`: the A2RL / FIA sources, every rule mapped to its referee call and constants |
| `track.py` | seeded circuits (pieces + clothoid ramps, closure, spacing check) and the minimum-curvature line (numpy) |
| `driver.py` | the scripted driver (speed planner + pure pursuit) of the defender and the tests |
| `builtin_players.py` | the reference (camera + INS + /spec only; in `race` it finds the other cars in its camera and races them) and a random policy |
| `practice_player/racer.py` | the practice racer of every format's practice world (below) |
| `spectator_view.py` | the broadcast view (spectators and the persistent series' previous-race video): the circuit as a map with every car a numbered disc, the timing tower, a close view that follows the leader |
| `series_stats.py`, `retest.toml`, `retest_metrics.py` | the persistent series' previous-race feed (your result, lap times, the calls on your car, the classification); the Checkpoint Evaluation's metrics |
| `grade.py` | reward fields |
| `screen/` | the screening hooks, the stage-5 reference hook, the track-cut gain study (`cut_gain.py`) and the passing levels' measurement (`levels_1106.json`) |
| `assets/formula/` | the full-size formula look: `gen/` builds the procedural formula body warped to SF23 proportions; `formula_full_lo.npz` (MuJoCo), `tex/` numbers |
| `tests/` | the exploits, the race and race7 referees, the practice racer, the platform seat, the spectator view, the spec leak check |
| `golden/`, `fullload.json`, `seed_commitments.json` | the golden replays; the full-load measurement; the hidden seed commitments |

## Running its checks

```
PYTHON=python3.11 tools/check racing_full
python3 tools/golden.py replay racing_full
```

## The practice racer

The platform's reference driver with racecraft, fed the other cars' true positions (declared, `truth_state`). As the
passing defender it is harder to pass than official level 3. In the time trial it drives the reference pace (score
0.940; the best model run scored 0.968). In the race it drives conservatively: it follows, passes only on a straight in
a free lane, gives way on blue flags and never moves towards a car beside it.

## Machines

| Format | Machine | Seats and world | Memory |
|---|---|---|---|
| `race` (both race tasks) | one GCP c4d-highcpu-96 (96 vCPU, 180 GB) | six 8-vCPU seats and a 16-vCPU world: 66 of 96 vCPU | each seat 28 GiB (player 23 + practice service 4 + practice racer 1): 6 x 28 + 8 = 176 GiB of 180 |
| `race7` | one GCP c4d-standard-96 (365 GiB); a c4d-highcpu-96 is too small | the same seats and world: 7 x 8 + 16 + 2 = 74 of 96 vCPU | 7 x 28 + 8 = 204 GiB |

In the full-load runs (`fullload.json`) each race seat peaked at about 14.5 GB (no OOM). The persistent series (three
races, the seats' disks carried over) needs at least 200 GB of disk on the machine (`sport.toml [machine.format_size]`).
