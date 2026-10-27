# stuntcar: rocket (cold-gas) stunt car

A simulated 2.3 t stunt car with ten cold-gas nozzles (one 600 L tank of ~430 bar air) jumps parked vehicles off a
curved kicker in a closed indoor arena and lands; seeded courses (course.py), four formats (bigair, precision,
slopestyle, standard) and levels 1-4. Design, sources and estimates, realism review and screening: reader doc
`stuntcar` (review-notes read/docs/stuntcar_design_zh.md) and screening/stuntcar_walkthrough_zh.md.

| file | what |
|---|---|
| `sport.toml` | the declarations (formats, timing, observation whitelist, spec, scoring, exploits) |
| `plugin.py` | the match (stunt.Event), the low (thrust) and high (skills) action layers, observation, cameras, /spec |
| `stunt.py` | the world: car, gas and nozzles, MJCF, the run, the referee (jumps, landing, scoring) |
| `course.py` | the seeded course generator and course geometry |
| `skills.py` | the platform's skills (the high level): drive, boost, attitude, roll, land, line, main, cut |
| `builtin_players.py` | the reference program (point-mass planner + skills) and a random player |
| `grade.py`, `tests/`, `screen/` | reward fields, exploit tests, step-4 screening hooks |
