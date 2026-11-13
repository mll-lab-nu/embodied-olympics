# racing_full format `race`: rules, sources and referee calls

Six identical cars, one per seat (A-F), race on one seeded circuit in one MuJoCo world, with car-to-car contact
physics and an automatic referee. The format follows the A2RL 2025 Grand Final. A2RL's sporting regulations are not
public. Where A2RL's published material is silent, the rules come from the FIA Formula 1 Sporting Regulations and the
FIA International Sporting Code Appendix L, chapter IV (driving conduct).

The code is `grandprix.py` (`RaceWorld`). Every number below is a constant in that file and appears in
`game spec referee` / `race_timing` / `result`. The rule texts the seat reads are in `sport.toml [formats.race.spec]`,
and the deviations from the rulebook are D10-D19 (D19, 11-04: the race camera draws a car more than 25 m away with a
simplified shape).

## Sources (read 2026-11-03)

| # | Source | What it gives |
|---|---|---|
| S1 | A2RL, autonomous car race: https://a2rl.io/autonomous-car-race | The 2025 Grand Final on 15 November 2025 at Yas Marina, with six EAV24 cars |
| S2 | Betz et al. (TUM), the A2RL 2024 final: https://arxiv.org/html/2602.08571 | A four-car final after a rolling start, over seven laps. "The leading vehicle has the right-of-way and can follow its raceline until the trailing car initiates an overtaking attempt." The leader must leave the space that was available when the attempt began. Race-control flags and maximum velocity are strictly enforced |
| S3 | Autosport, A2RL season 2 finals: https://www.autosport.com/general/news/a2rl-season-2-finals-show-a-lot-can-happen-in-a-short-time/10777055/ | A 20-lap final with TUM on pole. One car stopped mid-corner, and another clipped it and retired. A full-course yellow and a restart followed, and four cars finished |
| S4 | The Race, what changed for 2025: https://www.the-race.com/promoted/whats-changed-ahead-of-a2rls-big-2025-return/ | At least six cars per race in 2025 |
| S5 | FIA 2025 Formula 1 Sporting Regulations (FIA regulations library: https://www.fia.com/regulations) | Points (art. 6.4), classification at 90 % of the winner's laps (art. 6.3), time penalties (art. 54), blue flags |
| S6 | FIA International Sporting Code, Appendix L, chapter IV (FIA regulations library: https://www.fia.com/regulations) | IV 2 b: more than one change of direction to defend a position is not permitted, and a car may move back towards the racing line. IV 2 c: leave room for a car alongside. IV 2 d: rejoin the track safely. IV 4: driving a car against the race direction is forbidden |
| S7 | arXiv 2508.20203, regulation-aware planning for autonomous racing: https://arxiv.org/abs/2508.20203 | Formalises the same right-of-way and leave-room rules for autonomous cars |

## Rules and their calls

| Rule | Source | Referee call (`World.calls` `type`) | Numbers (grandprix.py) |
|---|---|---|---|
| Rolling start from a staggered single file, at rest | S2, S3 | `green` when the first car crosses the timing line; the grid by lot from the seed (race 1), then the previous race's finishing order | `GRID_POLE_M` 100, `GRID_GAP_M` 20, `GRID_STAGGER_M` 1.5, `FORM_MAX_S` 45 |
| Formation: speed limit, no passing | S2 (race control's maximum velocity is enforced) | `formation_speed`, `formation_overtake`, then `penalty` | `FORM_KMH` 80 + `FORM_TOL_KMH` 10, `FORM_DELAYED_M_S` 10 |
| Race length and finish | S3 (20 laps of about 2.4 km), halved for x1 wall time | `chequered`; `finished` for each car at its next crossing | `RACE_LAPS` 10; grace max(30 s, 1.2 plan laps); limit min(1300 s, 45 s + 2 x laps x plan lap) |
| Track limits | FIA practice (as in the time trial) | `track_limits`, `black_white_flag` (3rd), `track_limits_penalty` + `penalty`; a car still past the line when it crosses the timing line gets a new call (one a lap; 11-05) | `LIMIT_FREE` 3, `PEN_S` 5, `world.LIMIT_REARM_S` 1 |
| Barrier | the time trial's rule | `retired` (why `barrier`) | `world.BARRIER_LAT` |
| Stopped car | S3 (a car stopped mid-corner was hit) | `retired` (why `stopped`); the car leaves the circuit at once | `STOP_V`/`STOP_S` 1 m/s / 10 s; `SLOW_V`/`SLOW_S` 5 m/s / 5 s on the road |
| Wrong way | S6 (App. L IV 4: driving against the race direction is forbidden) | `retired` (why `wrong way`); a lap counts only past the car's furthest progress | `WRONG_WAY_M` 30 |
| Contact, the wrong way | S6 IV 4 | `contact` rule `wrong way` | `REVERSE_M` 2 m backwards within `WINDOW_S` |
| Contact, rejoining | S6 IV 2 d | `contact` rule `rejoining`, `contact_penalty` + `penalty` | `REJOIN_S` 2 |
| Contact, cut-in | S2 (leave the room available when the attempt began), S6 IV 2 b-c; the drone multi-race's cut-in rule | `contact` rule `cut-in` | `WINDOW_S` 0.75, `CUT_M` 0.75, `KEEP_M` 0.30, `CLEAR_M` 1.5 |
| Contact, brake test | S6 (erratic driving) | `contact` rule `brake test` | `BRAKE_WINDOW_S` 0.5, `BRAKE_DECEL` 6 m/s^2, `BRAKE_SLACK` 10 m/s below plan |
| Contact, the car behind | S2 (the leading car has the right of way) | `contact` rule `car behind` | no overlap: more than `OVERLAP_M` (the wheelbase, 3.115 m) back |
| Contact, squeeze alongside | S6 IV 2 c | `contact` rule `squeeze`, only when the other car was within the squeezing car's front camera view during `WINDOW_S` (11-05: the cars have no side or rear view); otherwise incidental | `SQUEEZE_M` 0.5, `CAM_HALF_FOV` 45.7 deg |
| Contact, incidental | stewards' practice | `contact` with `at_fault` null | none |
| Contact consequence | S5 art. 54.3 (time penalties up to a drive-through, a stop-and-go and disqualification by the stewards' judgement), art. 54.4 (a drive-through not served is 20 s added to the race time); S3 (a car stopped mid-corner was hit and retired); the black flag for causing a collision that ends another car's race | the other car racing at `VICTIM_V` or more and below `SLOW_V` within `VICTIM_S`: `contact_consequence` + `penalty` up to `DRIVE_THROUGH_S` in all (11-05); `contact_consequence` + `disqualified` when the other car hits the barrier within `VICTIM_S`, or retires stopped within `VICTIM_S` + `STOP_S` after being stopped by the contact (not when it parks or leaves) | `VICTIM_S` 5, `VICTIM_V` 10 m/s, `SLOW_V` 5 m/s, `DRIVE_THROUGH_S` 20, `CONSEQUENCE_WHY` |
| Disqualification | S5 (the black flag) | `disqualified` at the 3rd at-fault contact | `CONTACT_DSQ` 3 |
| Weaving | S6 IV 2 b | `weaving`, `black_white_flag` (1st), then `penalty` | `WEAVE_M` 1.5, `WEAVE_N` 2 (a third move), `WEAVE_S` 6, `DEFEND_M` 30, `ATTACK_M` 40, `STRAIGHT_K` 1/500 m |
| Blue flags | S5 | `blue_flags_ignored` + `penalty`, every `BLUE_S` | `BLUE_M` 60, `BLUE_S` 10 |
| Time penalties | S5 art. 54 | `penalty` (added to the race time at the finish) | `PEN_S` 5 |
| Classification and points | S5 art. 6.3, 6.4 | the final `classification` rows | `POINTS` 25-18-15-12-10-8, `CLASSIFIED_SHARE` 0.9 |
| One incident per touch | the drone multi-race (#573) | a pair touching again within `CONTACT_REARM_S` is the same incident | `CONTACT_REARM_S` 1 |

## Design decisions (owner decision 11-03: "go with the recommendations")

- **Ranking.** A race is ranked by its classification. A series of three races ranks by the sum of each car's points
  (F1 table, places 1-6). Ties are broken by the order of race 3. This is the competition's table rule
  `points_total+last_race@1` (A2RL publishes no series rule; F1's count-back would favour a single win, and the last
  race is the one every car drives with the most carried knowledge). Owner decision 11-04: format race names its own
  tiebreaks (`[formats.race] tiebreaks_order`: points, then the last race's order, then count-back, which the last
  race's order already settles); the other formats keep the sport's `[tiebreaks]`.
- **Start order.** Race 1's grid is drawn by lot from the match seed, in the match (`plugin.race_grid`,
  `grandprix.grid_lot`; review 11-05: before, the grid was the seat order, the competition's entry order, and the lot
  was drawn only in the tests). A fresh race draws the same way. Races 2 and 3 of the persistent series start in the
  finishing order of the previous race (`grand_prix@1` persistent, `grid: previous_result`: the winner in seat A, and
  the match keeps the seat order in a race after the first). The drawn grid is written into the match configuration,
  so a replay builds the same grid. As in a
  sprint series, the result carries into the next grid, and a car that won from pole must defend again from pole.
  Owner decision 11-04: a grid format is fair by lot, as in F1 and A2RL. The check (stage 4) plays series of three
  races of six identical reference drivers, race 1's grid drawn by lot, and asks that every seat's share of the
  series points be equal within the interval; the advantage of pole is reported, not judged.
- **Grid geometry.** A single file 20 m apart, staggered 1.5 m left and right, with a rolling start (S2). The cars
  start at rest, the formation runs at no more than 80 km/h, and the green flag falls at the timing line. At the
  first corner the field is about 100 m long and in single file, so the first corner is not a pile-up. Nobody can
  pass before the green flag.
- **Penalties.** One unit, a 5 s time penalty (S5 art. 54.3 a), with no pit lane. A race of autonomous cars has no
  pit lane to serve a drive-through. A time penalty keeps the car on the circuit and keeps the measurement of
  racecraft. Review 11-05: the penalty scales with the consequence. An at-fault contact that stops the other
  car (racing at 10 m/s or more, below 5 m/s within 5 s) costs the drive-through's time equivalent, 20 s in all
  (S5 art. 54.4: a drive-through that cannot be served is 20 s added to the race time); before, it cost 5 s, because
  a stopped car is retired only after 5-10 s, after the 5 s window. Two exceptions disqualify: the third at-fault
  contact, and an at-fault contact after which the other car hits the barrier within 5 s or, stopped by it, is
  retired stopped within 15 s. A time penalty would leave an incentive in the series: knocking the
  points leader out of race 3 costs 10 s but takes its 25 points away. A car that parks or leaves after a contact
  costs the other car nothing, so no car can sacrifice itself to have a rival disqualified.
- **Squeeze and the cars' view (review 11-05).** A car has one front camera (D8) and no side or rear view in a
  race, so it cannot see a car alongside and behind it. Of the two fixes (give a side or rear view, or call a squeeze
  only on a car the driver could see) we took the smaller one: the squeeze call applies only when some corner of the
  other car's body was within the squeezing car's horizontal field of view (60 degrees vertical at 480 x 270, so 45.7
  degrees either side) at some step of the 0.75 s before the contact. A move onto a car it could not see is
  incidental. The sensors, the observation and the cameras are unchanged.
- **Blue flags.** 60 m and 10 s, then 5 s every 10 s. A lapped car must give way, but it is never retired for not
  doing so.
- **Track-limit strikes.** Three free calls, then 5 s each. This is the F1 race director's practice. A single
  excursion at 280 km/h is not punished; repeated corner cutting is.
- **Retiring.** A car is retired when it is below 1 m/s for 10 s (the time trial's rule), or on the road below 5 m/s
  for 5 s (S3: a car stopped mid-corner caused a collision). A retired or finished car leaves the circuit at once, so
  there is no full-course yellow and no restart.
- **Race length.** 10 laps, about 9 minutes at x1, half of A2RL's 20. The CPU and wall budget of a six-seat match
  at x1 limit it; 10 laps still allow several passing chances per car.

## Practice world

`/new {"opponent": "practice_player"}` builds the race's six-car world. You drive your seat's car, and the practice
racer (`practice_player/racer.py`, the platform's reference race driver with racecraft) drives the other five. It
drives conservatively: it follows, passes only on a straight in a free lane, gives way on blue flags and never moves
towards a car beside it. (In the other formats it is strongest as the passing defender, harder to pass than level 3;
its time-trial pace is the reference's, a pace to beat.) The practice racer knows the other cars' true positions; this is declared, and your car never does. Opponent `none` puts your car
alone on the circuit; `self` gives you all six cars. The scene `{"laps": 1-10, "grid_slot": 1-6}` sets the race
length and your grid slot.

## Format `race7` (racing-full-5.6)

The same race with a field of seven: seats A-G, car G #12 in teal. Every rule, number and call above is unchanged;
what follows from the seventh car:

- **Grid.** Slot 7 is 20 m behind slot 6, 220 m before the timing line, on the other side of the centre line (the
  stagger alternates, so slots 1, 3, 5 and 7 share one side). The grid is drawn by lot from the match seed, the same
  seeded permutation as `race`, over the seven seats. On the generated circuits the last straight before the line is
  180-280 m long, so slot 7 (like slot 6 in some circuits) can stand on the gentle bend onto that straight (radius
  174 m or more); every car starts at rest on its slot, facing along the track.
- **Points.** 25-18-15-12-10-8-6 to places 1-7 of the classified cars: the FIA Formula 1 table (art. 6.4,
  25-18-15-12-10-8-6-4-2-1) to place 7, as `race` takes it to place 6 (deviation D20; D21 is D19 for seven cameras).
- **Practice world.** As above with seven cars: `practice_player` drives the other six, `self` gives you all seven,
  and `grid_slot` is 1-7.
