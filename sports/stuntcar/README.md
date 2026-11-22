# stuntcar: rocket (cold-gas) stunt car

A simulated 2.4 t stunt car after Tesla's published Roadster thruster package (ten cold-gas nozzles: four rear bells
over 80 kN, one down at each corner, two front yaw; COPV tanks of 200 L and 400 L, every run filled to the rated
690 bar) takes off from the flat floor of a closed indoor arena over a row of parked vehicles and lands. The released
task is the trick show (`trickopen`, Engineer track, real time x1): the FIS Big Air rule, 2 practice + 3 scored runs,
the best two scored jumps of different tricks count (judged by novelty: the rotation profile, and a substantial
hold, 1.0 s or more at 75 deg or more, with its share of the content; revision 17: a hold is worth 0.3 per s up to 2 s
x (1 + tilt / 90 deg), at most 1.2 per jump; harder tricks worth much more: 0.8 per turn for 3 turns then 0.4,
3.0 per reversal, 4.0 per axis change, 4.0 per combo turn, a link needs a stop between its rotations;
internal design notes; a jump's second link earns +3.0 once, revision 20, and its third link +6.0 more once,
revision 22, internal design notes), the difficulty measured from the attitude trajectory in
the air, the execution from the landing (load, sink, attitude, the heading to the course axis: 0.02 per deg up to
10 deg, 0.1 beyond, 0 beyond 45 deg); a hard landing (sink at touchdown above 5.0 m/s or a landing load
above 10 g) is a crash that scores 0 and ends the run (revision 23). A vehicle of the row is cleared only when the car lifted off before the row and
flew over it (revision 12, internal design notes). A rotation's turns are the attitude's net turn about its
axis, so a wobble inside a spin adds none (revision 14). The distance flight (`distanceflight`), `trick` and the ramp formats (bigair, precision,
slopestyle, standard) stay playable as previews without a task. Design, sources and estimates: reader doc `stuntcar`
(internal design notes); release: internal design notes. Every picture (the driver's camera, the practice and match videos) draws the thrust plumes, sized by
each nozzle's thrust (revision 24). A jump touches down on the floor, a ramp or the deck: a tyre that brushes a parked vehicle is a crash with that
vehicle, not a landing (revision 29). The label of a jump names its counted rotations (revision 29).

| file | what |
|---|---|
| `sport.toml` | the declarations (formats, timing, observation whitelist, spec, scoring, exploits) |
| `plugin.py` | the match (stunt.Event), the low (thrust) and high (skills) action layers, observation, cameras, /spec |
| `stunt.py` | the world: car, gas and nozzles, MJCF, the run, the referee (jumps, landing, scoring) |
| `course.py` | the seeded course generator and course geometry |
| `skills.py` | the platform's skills (the high level): drive, boost, attitude, roll, land, line, main, cut |
| `builtin_players.py` | the reference program (point-mass planner + skills; the flat formats: FlatReference / FlatPilot, whose "moves" fly attitude sequences such as the nose-up hold hold80) and a random player |
| `grade.py`, `tests/`, `screen/` | reward fields, exploit tests, step-4 screening hooks |
