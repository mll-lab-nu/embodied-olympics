# kit: the shared physics toolbox

Physics that several sports use (docs/framework_zh.md §9, sport rule 10: a sport never imports another sport). A sport
imports from `kit` (`from kit import aero`); `tools/sportlib.py` copies `sports/_kit/` into the simulator of every sport
that does, as `<sim>/kit/`, so the import name stays `kit` (the leading underscore keeps the directory out of the sport
list: it has no sport.toml). Like `core/`, a change to `sports/_kit/` is its own pull request, bumps `kit.VERSION`, and
must keep the golden replays of every sport that uses it. This copy holds only what the throws use.

Offline tooling that builds a sport's data files (the throws' technique search) is not here: it is in
`sports/_kit_offline/` (imported as `kit_offline`; its `__init__.py` has the run line), which no simulator, seat or
practice sandbox gets.

| Module | One job | Used by |
|---|---|---|
| `aero` | air loads on a flying implement, applied every physics step: `Disc` (lift and drag against the angle of attack, stall), `Slender` (crossflow force at the centre of pressure, axial drag, pitch damping), `Ball` (drag) | shot put, discus, hammer, javelin |
| `wind` | the wind of a unit of play, drawn by name from `core.rng`; windsocks that show it | shot put, discus, hammer, javelin |
| `grip` | holding an implement (a weld) and letting go (`eq_active`), with the spin a discus gets from the fingers | shot put, discus, hammer, javelin |
| `contact` | contact events for referees: which geom touched which, where, how fast | shot put, discus, hammer, javelin |
| `bodies` | robots from a joint table (range, speed, acceleration, or an electric motor: peak torque falling to zero at the free speed), the target sequence check, the joint servo | shot put, discus, hammer, javelin |
| `timeline` | plans on the match's control-step timeline, as tabletennis's `traj`: the optional `k0` of a plan command (row i = the target at the end of step k0 + i), `join` (until k0 the current plan goes on, rows of past steps skipped), the refusals (`too_far`, `stale`); a long motion sent in parts joins exactly; `Plan`: one robot's rows, the straight line between them | shot put, discus, hammer, javelin |
| `throwing` | the throwing events as one configurable sport: implements (disc, javelin, shot, hammer: grip, wire and head), venue rules (stepping out, the stop board, falling, sector, tip first), the shot put's rule on the put (`put`), the series of trials (TR 25), one trial in MuJoCo, techniques as data, the scripted field, the scene and cameras, the high level's library of throws (`library`), the match and its two action layers | shot put, discus, hammer, javelin |

