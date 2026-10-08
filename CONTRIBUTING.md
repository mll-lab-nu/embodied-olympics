# Contributing to RoboOlympics

The design is [docs/framework_zh.md](docs/framework_zh.md) (v0.2): four parts (`players/`, `sports/`, `core/`,
`tools/`), the engines underneath (one physics engine per sport, pluggable `renderers/`), and three contracts between
them: ① the player protocol, ② the sport interface, ③ the match record. **Each kind of change touches one place**, and
every boundary has a machine check:

| You want to | Change only | Do not touch | Check |
|---|---|---|---|
| add a sport | `sports/<sport>/` | core, players, tools | `tools/check <sport>` |
| add a model or a harness | `players/` (adapter + one row of `players/players.toml`) | sports, core | smoke match + no-code red-team test |
| add a renderer | `renderers/<name>/` + one registry line | sports, core | `renderers/test_renderers.py` |
| open a season | `seasons/<name>.toml` | all code | version freeze |
| add a viewer or a report | `tools/` | anything that affects a match | runs on existing records |
| change match rules (protocol, formats, validity) | `core/` in its own PR, with a version bump | the sports | every sport's golden replay |
| add or change a robot (model, limits, attachment, control library) | `bodies/` (the robot library) | core; the sports that use it change in their own PRs | `python -m bodies.conformance <robot>`, `ci_checks/check-robot-limits.py` |

A pull request touches **one** part (`ci_checks/check-pr-scope.sh`, run with `RO_PR_BASE=<target>`); documentation
may come with it. Python >= 3.11 on the host (the tools use `tomllib`) and Docker (the simulators run in their images).

## Add a sport

**Before you start: the five entry gates** (docs/framework_zh.md §8; state each one in the PR description):
1. **Physics is credible**: the engine simulates the sport for real (swimming and figure skating fail here).
2. **The model has real decisions**: the result is not decided by a low-level controller alone.
3. **Playable from the cameras only**.
4. **An official rulebook**, and a referee can judge by it.
5. **A reference player wins, and the duel is fair**.

The PR also states **what the sport adds**: a new physics type, a capability that is covered too little, or which
exhibition sport it replaces (docs/capabilities_zh.md §7).

**Capability declaration** (docs/capabilities_zh.md, v3): `sport.toml [capabilities]` gives seven values, each 2
(primary), 1 (secondary) or 0 (none), in this order: `a1` 3D 空间理解, `a2` 物理动力学理解, `a3` 具身与执行, `a4` 时间与延迟
(real-time sports only: a turn-based sport declares 0, and tools/check requires it), `b1` 规则, `b2` 策略与读对手,
`b3` 团队协作; and `physics`, the physics types tested, from the fixed vocabulary `ballistics` (弹道), `wind` (风),
`spin_bounce` (旋转与弹跳), `drag` (空气阻力), `friction_rolling` (摩擦与滚动), `collision` (碰撞), `inertia_latency` (惯性与延迟),
`locomotion` (行走与移动), `contact` (接触); the Chinese names of docs/capabilities_zh.md map onto it as in
`tools/capabilities.py` (`PHYSICS_ZH`). C1 实时编程 and C2 在比赛中学习 apply to every sport and are not declared. The
modes are not declared either: they come from `[modes]`. **Evaluation settings (modes, slowdown) never introduce new
abilities**: they change who does an ability and how hard it is, so a sport's capabilities are the same in every
setting. `tools/check` stage 1 requires the section; `python3 tools/capabilities.py` prints the sport x capability
matrix (JSON) the site uses.

1. **Copy the example**: `cp -r sports/hello sports/<sport>`; rename in `sport.toml` and `plugin.py`; delete
   `golden/`. hello is target throwing, turn-based, single + duel, a high and a low action level, < 200 lines.
2. **Write the five required items**:
   - `sport.toml`, the declarations (data, not code): `[sport]` (protocol `turn` or `realtime`, revision, physics
     engine, simulator image), `[rulebook]` + every `[[deviations]]` entry (id, rule-book article, text,
     `affects_result`), `[formats.*]` (seats, first orders; a solo single format has a `success` line),
     `[modes]` (`low` is required), `[timing]`, `[observation]` (the **whitelist** of `observe()` fields, the players'
     renderer, the frame budget), `[spec]` (the rule constants, shown in `/spec` and the prompt), `[tiebreaks]`
     (order and text; the last rule always decides), `[[exploits]]`, `[players]`, `[fairness]`, `[[tasks]]`.
   - **world + referee** (`plugin.py`, a `MatchBase` subclass): `step()` (realtime), `state_digest()`, `phase()`,
     `scores()`, `tiebreaks()`, `to_move()` (turn). Random numbers only from `core.rng.stream(cfg, name)`; the
     referee judges physical events and never edits the physics to produce a result.
   - **low-level actions**: `schema(seat)` + `apply(seat, cmd)`; the core validates bodies against the schema
     (`SchemaLayer`). A high level is optional: an `ActionLayer` whose `lower()` turns it into a low-level command (the
     episode logs low-level commands only).
   - **observation**: `observe(seat, query)` (own body + referee information, nothing else) and `cameras(seat, query)`
     (camera definitions; the task's renderer draws them from `Sport.scene(cfg)` and `render_state()`).
   - **reference player** (`builtin_players.py`): plays from the camera images and `/spec` only, imports no
     simulator, and wins the default configuration. It is also the task's oracle (`solution/`).
   Optional: a high-level plugin, scripted opponents (single format), the robot's own model (low level), a broadcast
   adapter. Stage-0 hooks a sport may use (all optional, defaults in `core/sport.py`): several seats per side and
   `entities()` (one act in flight per entity), more than two sides with `ranking()` and `retire()`, `delay_steps`
   on an action layer, observation queries, a `[team_channel]`, reply images (`reply_views(seat, cmd, info)`: the
   cameras, or a short strip of frames, that show an action's result in its reply; declare them in
   `[observation] reply_images`; `sports/hello` shows the overhead view of the ball at rest).
3. **Tests**: `tests/test_*.py` with one test per `[[exploits]]` entry (e.g. "stalling gains nothing", "an
   out-of-range command is refused"). The generic suite (determinism, no draw, mirror symmetry, whitelist, purity,
   malformed actions, frame budget) comes from `core/testkit.py`; you do not write it.
4. **Golden matches**: `python3 tools/golden.py record <sport> <case> --format duel --seed 1 --first A` (built-in
   players); for a sport migrated from the legacy tree add `golden/convert.py` so that the legacy records of the
   golden-data store (`RO_GOLDEN_DATA`) replay identically.
5. **Check**: `PYTHON=python3.11 tools/check <sport>` runs (1) the `sport.toml` contract, (2) the generic tests in the
   sport's image, (3) the golden replays in a fresh process, (4) the fairness check (built-in players, both first
   orders: the first-mover and the seat advantage with their 95% confidence intervals; it fails only if an interval
   lies entirely beyond ±5 percentage points; an interval wider than ±5 pp (too few matches) also fails for a turn-based
   sport and only warns for a realtime one; N is
   reported; set `[fairness] matches_per_order` so that N gives an interval within ±5 pp, about 400 per order), (5) a live run of the generated tasks (reference on
   every seat = success 1, nop = 0; `--harbor` runs it through Harbor). All must pass. A slow sport may raise the time
   limits in sport.toml `[check]`: `stage_timeout_s` (each in-image stage, default 3600) and `live_player_timeout_s` (the
   offline live run's players, default 3000).
6. **Generate and open the PR**: `python3 tools/generate.py <sport>` writes `tasks/<sport>-*` (tasks are never
   edited by hand); refresh `tasks/dataset.toml` (`cd tasks && harbor add --scan .`); the PR changes only
   `sports/<sport>/` and its generated tasks.

## Add or change a robot (the robot library, `bodies/`)

Robots are a shared resource library, not a fifth part: `bodies/README.md` (机器人资源库) has the three concepts (the
robot's base model with its real limits; optional control libraries; modes declared by the sport), how a sport uses a
robot and an attachment (`sport.toml [body]`, or `[arm] body` for the limits-only arms), and the admission rules:

1. Source and licence: the model and meshes are redistributable (a licence file in the robot's directory, a line in
   `NOTICE`); `tools/make_model.py` records where they come from and every change; fine meshes stay out of git. A robot
   whose licence is not cleared is `status = "test-use"` and may not be used by a published sport.
2. Real limits with sources (binding, 2026-10-08): every limit in `body.toml` has a source in `[limits.<group>.source]`
   (the SDK / controller value over the URDF's; an unpublished value is `ESTIMATE:` with its method, or `NOT
   PUBLISHED:` with the reason it is not limited). Change a number: bump the robot's `revision`.
3. One limit / servo path: the robot's servo is built in `bodies/servo.py`; nothing else writes its actuators, and a
   sport drives it through its rig. `ci_checks/check-robot-limits.py` fails a sport that bypasses or loosens it.
4. Conformance: `python -m bodies.conformance <robot>` passes in a sport image (limits declared, servo reaches
   targets, limits enforced, appearance meshes, deterministic replay, the assembled configuration's hash).

A sport that adopts a new robot revision re-records its goldens in its own PR.

## Add a player

A player = a model + its harness + its play configuration (program or no-code play). Put the harness adapter in
`players/harnesses/` (a Harbor agent class) and add one `[[player]]` row to `players/players.toml` (model, harness,
pinned version, play modes, the structural no-code restriction for direct play, account **variable names** only,
`config_version`); `python3 players/players.py check`. Evidence: one smoke match per play mode and, for no-code play,
the red-team test (the gateway / tool whitelist blocks code execution; the audit `players/nocode/nocode_audit.py` finds
nothing). Players never know a sport and never reach match state. See [players/README.md](players/README.md).

## Add a renderer

Implement `renderers.base.Renderer` (`render(state, cameras) -> images`) in `renderers/<name>/` and register it in
`renderers/__init__.py`. Rules: it never changes physics or match state; it draws the same scene (geometry and camera
poses equal to the default MuJoCo renderer's, checked before drawing); for the players' images it meets the task's
frame budget (`renderers/budget.py`) and declares a GPU; re-rendered frames are labelled with its name. See
[renderers/README.md](renderers/README.md).

## Change the core

`core/` names no sport and no harness (`ci_checks/check-core-purity.sh`), computes no physics, and changes in its own
PR with a version bump (`core/__init__.py`), the core tests (`core/tests/test_core.py`) and every sport's golden replay
(`tools/golden.py replay <sport>`) passing.

## Legacy sports (until they migrate)

The 18 sports of Season 1 still run on their own code paths: sources in `scripts/olympiad/<sport>/` and
`scripts/olympiad/shared/<sport>/`, generated by `scripts/olympiad/generate.py`, checked by
`ci_checks/check-olympiad.py` against [docs/benchmarks/roboolympics-rules.md](docs/benchmarks/roboolympics-rules.md).
For a fix to a legacy sport the old process holds: change the sources, `python3 scripts/olympiad/generate.py`, then
`python3 scripts/olympiad/generate.py check`, `python3 ci_checks/check-olympiad.py` (0 FAIL), `bash ci_checks/run_all.sh
tasks/<sport>-*`, the sport's unit tests, Harbor evidence (reference valid with a deterministic replay, nop = 0, both
first players). Darts and table tennis also have stage-0 wrappers in `sports/` (status `wrapper`: the duel on the
v0.2 core, wrapping the legacy simulator, golden replays only); migrating a sport turns its wrapper or a new directory
into a full sport and moves its tasks to `tools/generate.py` (the order is in docs/framework_zh.md §10).

## Rules for every contribution

- Generated tasks are never edited by hand; change the sources and regenerate.
- Pin everything (`FROM` digests, pip versions); no network during verification; the verifier runs in a separate
  sandbox and grades only declared artifacts.
- Shared metering files stay byte-identical (`ci_checks/check-v02-shared.sh`, rule I2).
- No credentials (only variable names), personal absolute paths, large binaries (> 5 MB), job directories, videos or
  agent transcripts in the repository (`ci_checks/check-no-host-paths.sh` for the v0.2 parts).
- New Python code is formatted with `ruff format` (line length 120).
- Before any PR: `bash ci_checks/run_all.sh` (all checks passed).
