# stuntcar: rocket (cold-gas) stunt car

A simulated 2.4 t stunt car after Tesla's published Roadster thruster package (ten cold-gas nozzles: four rear bells
over 80 kN, one down at each corner, two front yaw; COPV tanks of 200 L and 400 L, every run filled to the rated
690 bar) takes off from the flat floor of a closed indoor arena over a row of parked vehicles and lands. The released
task is the trick show (`trickopen`, Engineer track, real time x1): the FIS Big Air rule, 2 practice + 3 scored runs,
the best two scored jumps of different tricks count (judged by novelty), the difficulty measured from the attitude
trajectory in the air. The distance flight (`distanceflight`), `trick` and the ramp formats (bigair, precision,
slopestyle, standard) stay playable as previews without a task. Design, sources and estimates: reader doc `stuntcar`
(review-notes read/docs/stuntcar_design_zh.md); release: screening/stuntx1_1101_zh.md.

| file | what |
|---|---|
| `sport.toml` | the declarations (formats, timing, observation whitelist, spec, scoring, exploits) |
| `plugin.py` | the match (stunt.Event), the low (thrust) and high (skills) action layers, observation, cameras, /spec |
| `stunt.py` | the world: car, gas and nozzles, MJCF, the run, the referee (jumps, landing, scoring) |
| `course.py` | the seeded course generator and course geometry |
| `skills.py` | the platform's skills (the high level): drive, boost, attitude, roll, land, line, main, cut |
| `builtin_players.py` | the reference program (point-mass planner + skills) and a random player |
| `grade.py`, `tests/`, `screen/` | reward fields, exploit tests, step-4 screening hooks |
