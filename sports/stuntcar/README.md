# stuntcar: rocket (cold-gas) stunt car

A simulated 2.4 t stunt car after Tesla's published Roadster thruster package (ten cold-gas nozzles: four rear bells
over 80 kN, one down at each corner, two front yaw; COPV tanks of 200 L and 400 L, every run filled to the rated
690 bar) takes off from the flat floor of a closed indoor arena over a row of parked vehicles and lands. The released
task is the trick show (`trickopen`, Engineer track, real time x1), fresh and persistent (a series ranked by the mean
of its rounds). The scoring follows the FIS Big Air rule and FIS Aerials' difficulty x execution, adapted to a stunt
car (`sport.toml [rulebook]`), with the deviations D1-D11 of `sport.toml`.

## Tasks

The committed Tasks of this sport, all on the Engineer track, and the board each one is ranked on (README,
"The 18 sports"). An unranked variant plays the same way, but no board ranks it.

| Task (directory under `tasks/`) | Task key | Board |
|---|---|---|
| `stuntcar-trickopen-engineer-persistent-standard` | `stuntcar-trickopen-engineer-persistent` | both boards (Episodic: its first round; Continual: all rounds) |
| `stuntcar-trickopen-engineer-standard` | `stuntcar-trickopen-engineer` | unranked variant |

One match with the built-in reference player in every seat (Docker; machine and images: docs/QUICKSTART.md):

```bash
./eo run --task stuntcar-trickopen-engineer --entry oracle
```

A Continual series on a persistent Task: `./eo series` (tools/continual/README.md). Athlete-track Tasks
(the skill layer, unranked) are not committed; `python3 tools/generate.py ensure <task key>` writes one into
`build/tasks/` on demand.

## Rules of the trick show

- 2 practice + 3 scored runs, levels 1-3 (seeded courses). The best two scored jumps of different tricks count;
  "different" is judged by novelty: the rotation profile, and a substantial hold (1.0 s or more at 75 deg or more)
  with its share of the content.
- Points = difficulty x execution. The difficulty is measured from the attitude trajectory in the air: 0.8 per turn for
  3 turns, then 0.4; 3.0 per reversal (at most one counts per jump), 4.0 per axis change, 4.0 per combo turn; a link
  needs a stop between its rotations. A jump's second link earns +3.0 once and its third link +6.0 more once. A hold
  is worth 0.3 per s up to 2 s x (1 + tilt / 90 deg), at most 1.2 per jump.
- A rotation's turns are the attitude's net turn about its axis, so a wobble inside a spin adds none.
- A vehicle of the row is cleared only when the car lifted off before the row and flew over it.
- The execution comes from the landing: load, sink, attitude, and the heading to the course axis (0.02 per deg up to
  10 deg, 0.1 beyond, 0 beyond 45 deg). A hard landing (sink at touchdown above 5.0 m/s or a landing load above 10 g)
  is a crash that scores 0 and ends the run.
- A jump touches down on the floor, a ramp or the deck; a tyre that brushes a parked vehicle is a crash with that
  vehicle.
- The objective is open (score as high as possible); the success line `score_at_least = 19` is the Judge's record.

The distance flight (`distanceflight`), `trick` and the ramp formats (bigair, precision, slopestyle, standard) stay
playable as previews without a task.

## Interface

- Engineer (`[modes.low]`, open robot control): thrust commands through /act at any time: the ten nozzle fractions,
  the four wheel torques, brake, steering and a duration; a command takes effect at the next control-step boundary.
- Observation (`[observation]`): an INS + GNSS estimate (10 ms old), the run and jump results, the referee's
  information. The driver's camera (320 x 240) is delivered 2 control steps after its frame; every picture draws the
  thrust plumes, sized by each nozzle's thrust.
- Each nozzle's thrust bias and direction error and each circuit's regulator set point are drawn per event and not
  published (D9); practice runs and the practice world (`[devworld]`) are how a program measures them.
- The seat toolkit (`seat/toolkit.toml`): the thrust interface, the car model library (`seat/lib/stunt_lib.py`, models
  and numerics only, no control law) and the game spec.
- Athlete (`[modes.high]`, no task in this release): the platform's skills drive, boost, attitude, roll, land, line,
  main and cut (`skill_api.py`).

## Files

| File | What it is |
|---|---|
| `sport.toml` | the declarations (formats, timing, observation whitelist, spec, scoring, exploits) |
| `plugin.py` | the match (stunt.Event), the low (thrust) and high (skills) action layers, observation, cameras, /spec |
| `stunt.py` | the world: car, gas and nozzles, MJCF, the run, the referee (jumps, landing, scoring) |
| `course.py` | the seeded course generator and course geometry |
| `skills.py`, `skill_api.py` | the platform's skills (the high level): drive, boost, attitude, roll, land, line, main, cut; their contracts |
| `builtin_players.py` | the reference program (point-mass planner + skills; the flat formats: FlatReference / FlatPilot, whose "moves" fly attitude sequences such as the nose-up hold hold80) and a random player |
| `features.py`, `fan.py`, `replica.py`, `replica_render.py` | replica stunts of the car's reference video (course elements, the underbody suction fan, scripted stunts, a rough preview render); no rules or scoring |
| `grade.py` | reward fields |
| `series_stats.py`, `retest.toml`, `retest_metrics.py` | the persistent series' previous-run feed; the Checkpoint Evaluation's metrics |
| `lowlevel/`, `seat/` | the optional skill diagnostic (evaluator, reference and boundary controllers, public cases); the seat's toolkit |
| `screen/` | screening hooks, the stage-5 reference hook, feasibility numbers of the thruster hardware, the trick analysis of a run (`trick_analysis.py`), the regenerator of the reference's skill controller (`sync_pilot.py`) |
| `tests/` | exploit tests, the replica stunts, the series feed, the spec leak check |
| `golden/`, `fullload.json` | the golden replays; the full-load measurement |
| `seed_commitments.json`, `calibration_commitments.json` | the hidden official seed set's and the calibration pool's public registrations |

## Running its checks

```
PYTHON=python3.11 tools/check stuntcar
python3 tools/golden.py replay stuntcar
python3 sports/stuntcar/screen/trick_analysis.py RUN_DIR      # every jump of one run, from its measured content
```

## Revision history

- `stuntcar-10` (2026-11-01): the first release is the trick show only (trickopen, Engineer, real time x1), after the
  FIS Big Air rule (2 practice + 3 scored runs, the best two scored jumps of different tricks, judged by novelty);
  every other format a preview.
- `stuntcar-12` (2026-11-02): the heading at touchdown is judged; the row is cleared only by flying over every vehicle
  after a lift-off before the row; novelty from the rotations alone; the rear motors' top speed (320 rad/s at the
  wheel).
- `stuntcar-13` (2026-11-02): the reference measures each front yaw jet alone and brakes its yaw 360 at 0.7 of the
  measured braking jet; world, rules and observation unchanged.
- `stuntcar-14` (2026-11-02): a rotation's turns are the attitude's net turn about the segment's axis.
- `stuntcar-17` (2026-11-03): a hold is worth 0.3 per s, up to 2 s, at most 1.2 per jump; a substantial hold is part of
  the trick in novelty; rotation 0.8 per turn for 3 turns then 0.4, reversal 3.0, axis change 4.0, combo turn 4.0; a
  reversal or axis change counts only when the rotation stops between its segments.
- `stuntcar-18` (2026-11-04): at most one reversal counts per jump.
- `stuntcar-20` (2026-11-04): a jump's second counted link earns +3.0 once.
- `stuntcar-22` (2026-11-05): a jump's third counted link earns +6.0 more once; a fourth earns no bonus.
- `stuntcar-23`: a hard landing (sink above 5.0 m/s or load above 10 g) is a crash (stunt.py SCORE `crash_sink_m_s`,
  `crash_land_g`).
- `stuntcar-24`: every picture draws the thrust plumes; physics and scoring unchanged.
- `stuntcar-29`: a jump touches down on the floor, a ramp or the deck (a tyre on a parked vehicle is only a crash with
  that vehicle); the display label names the counted rotations; points unchanged.
