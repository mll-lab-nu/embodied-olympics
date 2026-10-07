# hello: the example sport

The smallest complete sport of the v0.2 framework (docs/framework_zh.md §4.2, §8) and the core's test fixture.
Copy this directory to start a new sport (CONTRIBUTING.md, "Add a sport").

**Rules** (this file is hello's rule book; the constants are in `sport.toml [spec]`). A target is painted on the ground
4-6 m ahead of a fixed release point (the seed places it). Each ball is a throw (`yaw`, `pitch`, `speed`, with seeded
execution scatter); it flies, lands and rolls to rest. Points by the ring the ball rests in: 10 / 8 / 6 / 4 / 2 for
radii 0.10 / 0.25 / 0.45 / 0.70 / 1.00 m, else 0. Single: 5 balls, success = at least 30 points. Duel: 5 balls each,
alternating (the first side throws yellow, the other blue); the higher total wins; if level, sudden-death pairs (up to
3), then the side whose best ball is closest to the centre, then (last resort) the side that threw second.

| File | Part of contract ② | What it is |
|---|---|---|
| `sport.toml` | declarations | rule book and deviations, formats, modes, timing, `game` shortcuts, observation whitelist and renderer, rule constants, tiebreaks, exploit list, players, fairness, golden, tasks |
| `plugin.py` (202 lines) | world, actions, referee, observation | `Hello` (MatchBase): `state_digest`, `schema`/`apply`, `phase`/`scores`/`tiebreaks`/`to_move`, `observe`/`cameras`/`render_state`, the optional `reply_views` (the reply to a throw shows the ball at rest); `AimLayer` (the high level: `lower` an aim point to a throw); `HelloSport.scene()` for the renderers |
| `builtin_players.py` | built-in players | `Reference` (camera-only: finds the target disc and its own balls in the overhead image, corrects by its last errors), `Random` (check policy) |
| `grade.py` | reward fields | `evaluate(final)` -> numbers (the common fields come from core/grading.py) |
| `tests/test_hello.py` | exploit list | one test per `[[exploits]]` entry |
| `golden/` | golden replays | recorded matches + expected results (`tools/golden.py record`) |

Run everything: `PYTHON=python3.11 tools/check hello`. Generate its tasks: `python3 tools/generate.py hello`
(into `build/tasks/`, since `publish = false`: the example is not part of the benchmark).
