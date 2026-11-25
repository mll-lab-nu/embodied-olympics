# Contributing to Embodied Olympics

Setup and the everyday commands: [docs/QUICKSTART.md](docs/QUICKSTART.md); what each directory holds: [README.md](README.md).

**Framework v0.1 (sport owners)**: hard rules and the release PR checklist: [docs/UPDATE_v0.1.md](docs/UPDATE_v0.1.md).

**Before you submit (every sport PR)**: the common standards and the shared resource settings: [docs/STANDARDS.md](docs/STANDARDS.md).

The design is [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): the parts (`players/`, `sports/`, `core/`, `framework/`,
`tools/`), the engines underneath (one physics engine per sport, pluggable `renderers/`), and three contracts between
them: (1) the seat protocol, (2) the World plugin contract, (3) the match record. **Each kind of change touches one place**, and
every boundary has a machine check:

| You want to | Change only | Do not touch | Check |
|---|---|---|---|
| add a sport | `sports/<sport>/` | core, players, tools | `tools/check <sport>` |
| add a model or a harness | `players/` (adapter + one row of `players/players.toml`) | sports, core | smoke match + no-code red-team test |
| add a renderer | `renderers/<name>/` + one registry line | sports, core | `renderers/test_renderers.py` |
| open a competition | `competitions/<id>.yaml` | all code | `./eo comp check`; version freeze ([competitions/PREP.md](competitions/PREP.md)) |
| add a viewer or a report | `tools/` | anything that affects a match | runs on existing records |
| change match rules (protocol, formats, validity) | `core/` in its own PR, with a version bump | the sports | every sport's golden replay |
| add or change a robot (model, limits, attachment, control library) | `bodies/` (the robot library) | core; the sports that use it change in their own PRs | `python -m bodies.conformance <robot>`, `tools/ci/check-robot-limits.py` |
| give a sport the two modes (high / low) | `sports/<sport>/` (uses the shared `framework/skilleval/` library) | core, `framework/skilleval/` | `tools/check <sport>` (stages 1 and 6), `tools/ci/check-skilleval.py` |

A pull request touches **one** part (`tools/ci/check-pr-scope.sh`, run with `RO_PR_BASE=<target>`); documentation
may come with it. Python >= 3.11 on the host (the tools use `tomllib`) and Docker (the simulators run in their images).

## Add a sport

> **Before a sport enters a release** it goes through the construction and screening process
> ([docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), section 7): six steps, each ending with a check. Open **one pull
> request per sport**, with its screening evidence in the PR description.

**Before you start: the five entry gates** (docs/ARCHITECTURE.md section 7; state each one in the PR description):
1. **Physics is credible**: the engine simulates the sport for real (swimming and figure skating fail here).
2. **The model has real decisions**: the result is not decided by a low-level controller alone.
3. **Playable from the cameras only**.
4. **An official rulebook**, and a referee can judge by it.
5. **A reference player wins, and the duel is fair**: against a scripted opponent, the reference with truth
   perception wins the lowest level and camera-only play can win (the camera reference, or a model in step 5); the
   camera reference plays every format end to end ("The reference check" below).

The PR also states **what the sport adds**: a new physics type, a capability that is covered too little, or which
sport it replaces ([docs/capabilities.md](docs/capabilities.md), section 5).

**Capability declaration** ([docs/capabilities.md](docs/capabilities.md)): `sport.toml [capabilities]` gives seven
values, each 2 (primary), 1 (secondary) or 0 (none), in this order: `a1` 3D space, `a2` physical dynamics, `a3`
embodiment and execution, `a4` time and latency (real-time sports only: a turn-based sport declares 0, and tools/check
requires it), `b1` rules, `b2` strategy and reading the opponent, `b3` teamwork; and `physics`, the physics types
tested, from the fixed vocabulary `ballistics`, `wind`, `spin_bounce`, `drag`, `friction_rolling`, `collision`,
`inertia_latency`, `locomotion`, `contact`. C1 (real-time programming) and C2 (learning during the match) apply to
every sport and are not declared. The
modes are not declared either: they come from `[modes]`. **Evaluation settings (modes, slowdown) never introduce new
abilities**: they change who does an ability and how hard it is, so a sport's capabilities are the same in every
setting. `tools/check` stage 1 requires the section; `python3 tools/capabilities.py` prints the sport x capability
matrix (JSON) the site uses.

1. **Copy the example**: `cp -r sports/hello sports/<sport>`; rename in `sport.toml` and `plugin.py`; delete
   `golden/`. hello is target throwing, turn-based, single + duel, a high and a low action level, about 200 lines, and the two modes (the skill `aim`; the section "Add the two modes to a sport" below).
2. **Write the five required items**:
   - `sport.toml`, the declarations (data, not code): `[sport]` (protocol `turn` or `realtime`, revision, physics
     engine, simulator image), `[rulebook]` + every `[[deviations]]` entry (id, rule-book article, text,
     `affects_result`), `[formats.*]` (seats, first orders; a solo format has a `success` line),
     `[modes]` (`low` is required), `[timing]` (a real-time sport: `layer_delay_steps`, below), `[observation]` (the **whitelist** of `observe()` fields, the players'
     renderer, the frame budget), `[spec]` (the rule constants, shown in `/spec` and the prompt), `[tiebreaks]`
     (order and text; the last rule always decides), `[[exploits]]`, `[players]`, `[fairness]`, `[[tasks]]`, and
     `[score]`, the continuous score (below, "Freeze a sport").
   - **world + referee** (`plugin.py`, a `MatchBase` subclass): `step()` (realtime), `state_digest()`, `phase()`,
     `scores()`, `tiebreaks()`, `to_move()` (turn). Random numbers only from `core.rng.stream(cfg, name)`; the
     referee judges physical events and never edits the physics to produce a result.
   - **low-level actions**: `schema(seat)` + `apply(seat, cmd)`; the core validates bodies against the schema
     (`SchemaLayer`). A high level is optional: an `ActionLayer` whose `lower()` turns it into a low-level command (the
     episode logs low-level commands only).
   - **observation**: `observe(seat, query)` (own body + referee information, nothing else) and `cameras(seat, query)`
     (camera definitions; the task's renderer draws them from `Sport.scene(cfg)` and `render_state()`).
   - **reference player** (`builtin_players.py`): plays from the camera images and `/spec` only, imports no
     simulator, and plays every format end to end. It is also the task's oracle (`solution/`). A sport with a
     scripted opponent (or a one-side format with graded levels) also declares `[reference] match`, a function that plays the reference with truth or camera
     perception for the opponent calibration ("The reference check" below); for a realtime sport the
     shared hook makes it two lines in `sports/<sport>/screen/reference.py` (`from reference_hook import hook`,
     `match = hook(...)`; "The shared hook" below). Without a truth variant the camera reference
     stands in for the truth matches: a NOTE before the freeze, a FAIL once the sport is frozen.
   Optional: a high-level plugin, scripted opponents (solo format), the robot's own model (low level), a broadcast
   adapter. Stage-0 hooks a sport may use (all optional, defaults in `core/sport.py`): several seats per side and
   `entities()` (one act in flight per entity), more than two sides with `ranking()` and `retire()`, `delay_steps`
   on an action layer, observation queries, a `[team_channel]`, reply images (`reply_views(seat, cmd, info)`: the
   cameras, or a short strip of frames, that show an action's result in its reply; declare them in
   `[observation] reply_images`; `sports/hello` shows the overhead view of the ball at rest).
3. **Tests**: `tests/test_*.py` with one test per `[[exploits]]` entry (e.g. "stalling gains nothing", "an
   out-of-range command is refused"). The generic suite (determinism, no draw, mirror symmetry, whitelist, purity,
   malformed actions, frame budget) comes from `core/testkit.py`; you do not write it.
4. **Golden matches**: `python3 tools/golden.py record <sport> <case> --format duel --seed 1 --first A` (built-in
   players; `--action-level low` for the low action level; `--opponent-level N` for a one-side format against the
   scripted opponent, e.g. `--format match --opponent-level 3`: any playable level, warm-up levels outside `[official]
   levels` included; checked against the format's own `levels` if it declares them, else by the sport's plugin; the
   level is recorded in the episode header, so `replay` needs no option); for a sport migrated from the legacy
   tree add `golden/convert.py` so that the legacy records of the golden-data store (`RO_GOLDEN_DATA`) replay
   identically.
5. **Check**: `PYTHON=python3.11 tools/check <sport>` runs (1) the `sport.toml` contract, (2) the generic tests in the
   sport's image, (3) the golden replays in a fresh process, (4) the fairness check (built-in players, both first
   orders: the first-mover and the seat advantage with their 95% confidence intervals; it fails only if an interval
   lies entirely beyond ±5 percentage points; an interval wider than ±5 pp (too few matches) also fails for a turn-based
   sport and only warns for a realtime one; N is
   reported; set `[fairness] matches_per_order` so that N gives an interval within ±5 pp, about 400 per order), (5) a live run of the generated tasks (nop on
   every seat = success 0; reference on every seat = success 1 in a duel and a solo format, a valid match to its end
   against a scripted opponent or in a one-side format with levels; `--harbor` runs it through Harbor) and, for those
   formats, the reference check (truth reference >= 20 seeds per level, camera-only evidence, camera playability
   reported; `[reference]`, "The reference check" below; without the declaration a warning until the sport is frozen). All must pass. A slow sport may raise the time
   limits in sport.toml `[check]`: `stage_timeout_s` (each in-image stage, default 3600) and `live_player_timeout_s` (the
   offline live run's players, default 3000), and a generated task's post-match limits in `[timing]`: `replay_timeout_s`
   (the fresh-process replay, default 600; stage 2's fresh-process replays take it too when it is above their 1800 s,
   so a long match also needs a `stage_timeout_s` that holds two plays and the replay) and `video_timeout_s` (the
   spectator video, default 300). A sport with the
   two modes also runs (6): the post-match evaluator on our implementation, the low level's reference skill and
   boundary baseline, the B9 test and the isolation probe (next section).
6. **Generate and open the PR**: `python3 tools/generate.py <sport>` writes `tasks/<sport>-*` (tasks are never
   edited by hand); refresh `tasks/dataset.toml` (`cd tasks && harbor add --scan .`); the PR changes only
   `sports/<sport>/` and its generated tasks. Git holds only each task's own files (`taskspec.json`,
   `instruction.md`, `manifest.json`, `manifest.lock.json`, `release.json`); the Harbor package next to them is
   a build product (`.gitignore`): after a checkout `python3 tools/generate.py` writes every package, and
   `python3 tools/generate.py ensure <task>` writes and checks one before a match.

### Act timing (real-time sports, core 0.5.0)

An act received at control step r (the step the world is at when the service admits it) takes effect, and is lowered
by the action layer, at **e = r + L**: L is the action layer's planning budget (`sport.toml [timing]
layer_delay_steps`, by layer: the skill layer's from the planning time's p99 at the official slowdown; the joint layer's
is 0). The program's own compute and transport time is the program's business: the world does not wait for it. There
is no declared reaction delay: `[timing] reaction_delay_steps` (D, core 0.2.18 to 0.4.9) was removed in core 0.5.0 and
`tools/check` stage 1 refuses it. `/spec` shows `action.layer_delay_steps` and `action.in_flight_per_robot` (K = L + 1
by default), the act's reply `received_step` and `effect_step`. A layer's `delay_steps` and the sport's own leads
(e.g. a planned stroke's start) count from the effect step. In-process play (`core/local.py`, the golden recordings,
`tools/screen/play.py`) has no compute time: an act takes effect at once. To screen with a realistic program,
`tools/screen/play.py --program-latency P` (or `--program-latency-dist measured.json`) simulates the program's latency
(a tool option, off by default, recorded in `result.json`; the hooks' `DELAY` is the sport's own default).

### Freeze a sport: hidden official seeds and the continuous score (core 0.2.14)

Step 6 of the construction process (freeze; [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), section 7): before the
official matches of a season, the sport owner does three things, in the sport's own PR (the design: "Seeds" and
"Continuous score" in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), section 3; the seed policy, with the reveal once
a board version closes and a fresh set for the next: [docs/SEEDS.md](docs/SEEDS.md)).

1. **Declare the continuous score** in `sport.toml [score]`. **One principle for every sport**: one number per side,
   **higher is better, in the same direction as winning**, and a **fixed `forfeit` value** (the worst value the
   definition allows) for a side that forfeits (no_show, abandoned, clock, review time) or retires, so that nobody keeps
   a good number by walking away. Within it the owner picks one of four kinds:
   ```toml
   [score]
   name = "point_share"                  # an id: [a-z][a-z0-9_]*
   text = "points won / points played"   # the definition in one sentence (README, site)
   from = "share"                        # share | margin | own (from Match.scores()) | hook (Match.continuous_score())
   forfeit = 0.0                         # the fixed value of a side that forfeits: the worst one
   range = [0, 1]                        # optional; the generic tests check the values against it
   ```
   `share` = own score / every side's score (0.5 if nothing was scored), `margin` = own score minus the best other
   score, `own` = own score; for anything else implement `Match.continuous_score() -> {side: number}` and declare
   `from = "hook"` (`sports/hello` is the example: the mean points per ball). Suggested choices:

   | sport | what `scores()` counts | suggested `[score]` |
   |---|---|---|
   | table tennis, badminton | points of the game (single: with `opponent`) | `share` (point share), `forfeit = 0`, `range = [0, 1]` |
   | tennis | points | `share` (a `hook` on points if `scores()` counts games or sets) |
   | soccer, baseball | goals / runs | `margin` (goal or run difference), a fixed `forfeit` floor (e.g. the mercy rule's margin, -10) |
   | curling | points | `share` or `margin` |
   | billiards | **balls left (lower is better)** | `hook` (e.g. the share of own balls pocketed); never `share` |
   | javelin, drone, racing | distances, times and the like, not always higher-is-better | a `hook` that makes higher better (e.g. minus the time) |

   `tools/check` stage 1 checks the declaration (a sport with hidden seeds must have one); the generic test
   `continuous_score` checks the values (finite, within `range`, never below `forfeit`; a no-show gets `forfeit`).
2. **Generate the hidden seed set.** The set is partitioned by **format x level**: one cell per level of a solo format
   with levels (`match/L1`, `match/L2`, ...) and one per other format (`duel`, `team`, ...), each with its own seeds.
   - **Where the private file lives**: only on the official run host, in a restricted directory (directory mode
     0700, files 0600; set `RO_SEEDS_DIR` to it). **The maintainers hold it and keep the backup**; it never goes into
     the repository, a job directory, a chat or an e-mail. Without it no official
     match can be run, and the registration cannot be changed without a new sport revision.
   - **Who generates it**: on the official run host, `RO_SEEDS_DIR=<that directory> python3 tools/seeds.py new <sport>
     --count N` (N seeds per cell, e.g. 20; `--counts match/L3=40` for single cells; `--from FILE` keeps seeds
     generated earlier, `{"<format>": [seeds] | {"<level>": [seeds]}}`, with fresh salts). A collaborator who owns a
     sport asks a maintainer to run it and commits only what it writes into the repository:
     `sports/<sport>/seed_commitments.json` and `sport.toml [official.hidden_seeds]` (`sha256`, `counts`).
     `python3 tools/seeds.py check <sport>` checks the three agree.
   - **Collaborators develop with the public seeds** (`[official] seeds`): they never need the private set. Official
     matches are run on the official run host with `--seed hidden:I` (the run scripts resolve it in the match's cell:
     `tools/seeds.py resolve`); `tools/olympiad/plan.py show <sport>` lists `hidden:0..N-1` per cell. A hidden seed
     is always played under an existing official competition that lists the task: `--competition NAME` (or
     `$EO_COMPETITION`; `tools/olympiad/run_round.py --competition NAME`), the state directory `eo comp plan` made
     (`$EO_COMPETITIONS_DIR/NAME`); without one the Runner's legacy entry refuses `hidden:I`.
   - **Nothing shows a hidden seed**: the sim gets it through its environment only; the episode, `final.json`,
     `replay_check.json`, the broadcast log, `reward.json` (`seed = -1`) and the players' replies carry the commitment
     and the index (`hidden_seed_index`), never the seed or its salt. An offline replay of such an episode works only
     on the host with the private set (`RO_SEED`, `RO_SEED_SALT` from `tools/seeds.py resolve`).
3. **Regenerate and check**: `python3 tools/generate.py <sport>` (the verifier's `contract.json` gets the commitments),
   `PYTHON=python3.11 tools/check <sport> --stages 1`, `bash tools/ci/check-hidden-seeds.sh`. From now on only the
   hidden seeds of the right cell are official (`official_config = 1` needs `hidden_seed = 1`).

**Calibration seeds (the reference check's own hidden set).** `tools/check` stage 5 (the opponent calibration and
the camera evidence, "The reference check" below) must not be passed on seeds the sport was tuned on.
Each sport therefore registers a second hidden set, the calibration pool, used by stage 5 only and never by an
official match:

- **Register** (on the official run host, next to the official set, in the same restricted directory):
  `RO_SEEDS_DIR=<that directory> python3 tools/seeds.py new <sport> --pool calibration --count 20`
  (at least `[reference] seeds` per cell, default 20). The same cells, range and salts as the official set; its seeds
  avoid the public `[official] seeds` and, when the official private set is on this host, every official seed.
  It writes the private part to `$RO_SEEDS_DIR/<sport>.calibration_seeds.json` (0600; never committed,
  `.gitignore`) and the registration to `sports/<sport>/calibration_commitments.json` (sha256, counts, commitments;
  commit it). sport.toml is not touched, so registering moves no task release.
- **Check**: `python3 tools/seeds.py check <sport> --pool calibration` (registration = commitments; with the private
  part here, private = registration); `tools/ci/check-hidden-seeds.sh` verifies every registration in CI.
- **Use**: stage 5 plays, per official level, the first `[reference] seeds` entries of that level's cell (the camera
  reference the first `camera_seeds` of the lowest level's), as their world seeds (`core.seeds.world_seed`), the
  worlds a hidden-seed match of those seeds would build. The seeds never leave `tools/seeds.py`; the report names the
  matches `<cell>#<i>`. Without a registered set, or without its private part on the host, stage 5 falls back to the
  public seeds `1..N` with a loud WARN.

**Frozen = registered hidden seeds.** A sport is frozen (official) exactly when its `sport.toml` has
`[official.hidden_seeds]` and `sports/<sport>/seed_commitments.json` verifies against it (core/seeds.py: the
commitments hash to the registered `sha256`, one commitment per seed in each cell's count). A release's official part
takes only frozen sports; every other published sport is in screening. `python3 tools/frozen.py` lists every sport
with its status, `publish`, frozen yes/no, revision and registered cells (`--json` for release tooling, `--names` for
the frozen ones); a registration that does not verify is reported as not frozen and the tool exits 1.

## The reference check

`tools/check` stage 5 checks the reference player in two parts:

- **Opponent calibration** (one-side formats against a scripted opponent, and one-side formats with graded levels of
  their own such as baseball batting and drone racing): the reference with **truth perception** (the true state, with
  the noise the sport declares) plays at least 20 seeds per official level; it wins the majority at the lowest level
  and its wins do not rise with the level. Plus evidence that **camera-only play can win**: the camera-only reference
  wins the majority of the lowest level, **or** a model won a trial match with cameras only.
- **End to end** (every format): the camera-only reference's matches run normally (seen through the platform's
  interface, in time); report its playability, e.g. the legal return rate (with the truth reference's for comparison).
  There is no numeric gate; a clearly low rate is explained and fixed.
- A duel only has to be playable: the reference on every seat plays a valid match.

It runs from two `sport.toml` declarations:

```toml
[reference]                                 # tools/check stage 5, the reference check
match = "builtin_players:reference_match"   # a function in sports/<sport>/ (run in the sport's image)
seeds = 20                                  # per level: a count n (seeds 1..n) or a list; at least 20 (with a
                                            # calibration set: that many of its worlds, "Calibration seeds" above)
camera_seeds = 10                           # the camera reference's matches at the lowest level (default: the first 5 seeds)

[[reference.camera_wins]]                   # optional, one per trial match a model won with cameras only
format = "match"
level = 1                                   # one of the format's levels
who = "<model> (<harness>)"
score = "14:12"
evidence = "sports/<sport>/README.md"       # a file in the repository (an #anchor may follow)
```

`function(format=..., level=..., seed=..., perception="truth" | "camera")` plays one match of the reference (platform
skills only) against the scripted opponent at that level, with `MatchConfig` seed `seed`, and returns
`{"won": bool, "scores": [ours, theirs], "report": {name: [count, of], ...}}`; `report` holds the playability counters
(e.g. `"legal returns": [102, 201]`), summed over the matches. With `"camera"` it plays the sport's `[players]
reference` unchanged (camera images only); with `"truth"` the same player with its perception replaced by the true
state. Calibration passes with >= 20 matches per level, a majority at the lowest level and wins not rising;
"camera-only can win" passes with a camera-reference majority at the lowest level or a valid `camera_wins` entry; the
camera matches and the live task run must play to their end. `tools/check --jobs N` runs N containers at once.

### The shared hook

Most real-time sports need no loop of their own: the shared hook (`tools/screen/reference_hook.py`) plays each match
with `tools/screen/play.py`, the screening loop (effect delay, lowering at the effect step, one action in flight), so
stage 5 and the screening record agree. The hook lives in the sport's screening directory (`sports/<sport>/screen/`,
not part of a task's simulator):

```python
# sports/<sport>/screen/reference.py
from reference_hook import hook                  # tools/screen/reference_hook.py (stage 5 provides it)

match = hook()                                   # [players] reference_class, camera only (no truth variant yet)
# or, with screening hooks (tools/screen/README.md) that have a truth variant:
match = hook("hooks.py", camera="reference", truth="reference_truth", delay=5)
```

```toml
[reference]
match = "screen.reference:match"
seeds = 20
```

The sport chooses the hooks file with its camera and truth variants, `delay` / `every` / `action_level` (default: the
hooks' `DELAY` and `ACTION_LEVEL`, else delay 0 observing every 5 steps, the high level if the sport has one), and how
to read the score (`read=lambda result: {...}` over play.py's `result.json`, e.g. for racing, whose scores are
per-side dicts). Without a truth variant the camera reference stands in for the truth matches and stage 5 prints a
NOTE; once the sport is frozen a stand-in fails: add a truth variant before the freeze
(`sports/badminton_g1/screen/reference.py` is the example, about 30 lines). A sport that does not declare `[reference]
match` gets a warning until it is frozen, then a failure.

## Add the two modes to a sport

The two modes (tracks) are defined in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) (section 4) with the robot and mode
rules of section 6. What they share lives in [`framework/skilleval/`](framework/skilleval/README.md); a sport writes
only what is its own. The smallest complete example is `sports/hello` (the skill `aim(x, y)`: on the high level the
platform lowers a landing point to one throw; on the low level the player implements it from the launcher's flight
model).

**The Engineer mode is open robot control**: the platform gives the robot model, the legal joint / actuator interface,
proprioception, physics and generic engineering tools, never a task motor skill, and does not prescribe which skills
the player implements; a walking policy is a resource the task may declare (optional, its use recorded, the same in
the CPU and GPU tiers); tiers restrict resources, never methods; the official score is the match result. The skill
contract, the deliverable and the skill in the loop (items 4-12 below) are kept as an **optional diagnostic entry
point**; the "boundary baseline about 0" of item 8 becomes "a tools-only program loses most of its matches" (the API
test's number is a diagnostic). Each item has an automatic check:

1. **Choose the robot**: one from `bodies/` (`sport.toml [body]`; a fixed-base arm uses `[arm] body`); the assembled
   configuration (robot + hand or tool + controller) gets a version hash from `bodies/assembly.py`. A sport without a
   robot declares its own machine in `[modes.low] machine` (a launcher, a car). `declare.py` requires
   exactly one of the two.
2. **Real limits**: every robot command goes through the shared limit and servo modules (`bodies/servo.py`,
   `bodies/limits.py`); the platform's high-level skills and the player's low-level commands pass the same check;
   `tools/ci/check-robot-limits.py` checks that nothing bypasses or loosens it. The toolkit manifest's `[limits]` names
   the source and the executor (`bodies/` for a library robot); a declared machine is limited by its command schema.
3. **Feasibility test**: `[modes] b9_test` names a test in `tests/`: under real limits an upper-bound player (knowing
   the true state) performs the sport's basic actions (racket sports: at least 90 % of legal serves returnable); at
   least every request of the API test must be shown feasible. `tools/check` stage 6 runs it in the sport's image.
4. **Skill API contract**: a contract module (hello: `skill_api.py`) exports `CONTRACTS = {"<skill>":
   SkillContract(...)}` (`framework/skilleval/contract.py`): request fields and ranges, what it returns, how it is
   measured, tolerance, success condition, why every request is feasible. The high-level action schema **is generated
   from the contract** (one source); `[modes.high]` gives `skills`, `contract` and `implementation` (our
   implementation, `file.py:name`). The sport's `Sport.spec()` puts `skill_contract` into `/spec`.
5. **Toolkit manifest**: `seat/toolkit.toml` (format in `framework/skilleval/toolkit.py`) lists everything the low
   level provides: each tool (model, library, policy, controller, interface) with its seat path, source file, sha256,
   version, API and licence; `[limits]`; `[forbidden]` (core skills, and modules that never enter the seat, such as the
   platform's implementation); `[boundary]`. `[seat.low] files` copies the manifest's files, the manifest itself
   (`toolkit_path`) and the practice set into the seat unchanged; `python3 -m skilleval.toolkit check
   sports/<sport>/seat/toolkit.toml --fix` refreshes the sha256. The manifest is part of the task version: a change
   bumps `[toolkit] version` and the sport's `revision`, and the reference solutions are re-run.
6. **Deliverable** (robot and mode rule 10): `[modes.low.deliverable]` gives `path`
   (`/app/output/skill/<skill>.py`), `signature` (`<skill>(..., *, state, spec)`), optional functions, `allowed`,
   `time_limits_s` (`load` and each function) and `memory` (`per_run`: one process per evaluation; `per_case`: a new
   process per request). The generator adds an "engineering task" section to the low-level prompt and writes the
   deliverable path and the evaluation command into `task.toml`.
7. **Reference solutions for both modes** (robot and mode rule 4): high = the platform's implementation + `[players]
   reference` (wins from the cameras only); low = `lowlevel/reference/`, implementing the skill with the manifest's
   tools only, API test >= `thresholds.reference_min`, deterministic.
8. **Boundary baseline** (robot and mode rule 5): `lowlevel/boundary/` is the simplest implementation that uses only
   the tools and develops no skill (a racket sport: IK holds the racket in the ball's path; hello: aim and a fixed
   release speed); API test <= `thresholds.boundary_max` (= the manifest's `[boundary] threshold`). If that fails,
   tighten the contract's success condition; never remove tools.
9. **Hidden requests**: sampled from our reference player's real matches, keeping only those feasible under real
   limits (the platform's implementation completes them); `skilleval.cases.split` splits them by a hash of the id into
   `hidden` (simulator side only: not in the generated task, never in the seat) and `public` (the practice set,
   requests only, placed at `practice_path` through `[seat.low] files`). hello: `python3
   sports/hello/lowlevel/evaluator.py make-cases` (in the sport's image).
10. **Evaluator hooks**: the `[modes.low] evaluator` module provides `skill_spec()` (the `spec` each skill call gets,
    i.e. the low-level seat's `/spec`), `platform()` (our implementation, the same functions), `api_case(case, skill)`
    (runs one request and returns the measurement), and optionally `competition_match(skill, seed)`,
    `COMPETITION_SEEDS`, `fallback`. A turn-based sport's competition test uses `skilleval.layer.SkillLayer` directly
    (the fixed reference strategy's high-level actions lowered by the player's implementation); a real-time sport
    writes its own loop in `competition_match` with the same `skill.call(...)` interface.
11. **Check**: `tools/check <sport>`: stage 1 checks the declarations (`framework/skilleval/declare.py`), stage 6 runs
    in an isolated container the platform implementation (every hidden request feasible, contract = high-level
    schema), the reference solution, the boundary baseline, the feasibility test and the isolation probe. `python3
    tools/skill_eval.py <sport> platform|reference|boundary --record` writes the reference rows into
    `lowlevel/reference_results.json` (every report includes it). To evaluate one trial after the match: `python3
    tools/skill_eval.py <sport> <trial>/artifacts/app/output/skill --out DIR`.
12. **Skill in the loop** (`framework/skilleval/inloop.py`): when a low-level match must go through the player's own
    skill, `sport.toml` adds `[modes.low.inloop]` (`skills`, `step_every`, `free`: low-level command types allowed at
    any time even while the ball is in play, `noop`: the command applied on failure, the skill container's `cpus` /
    `memory`, `reference_class`: the oracle that issues the reference player's decisions as skill calls, `raw_rule`:
    the prompt's sentence on when raw joint commands are refused; format in `framework/skilleval/declare.py`). The
    plugin's `action_layer("low")` returns `skilleval.inloop.layer_from_env(<the original low layer>, CONTRACTS, decl,
    spec=..., control_dt=..., raw_allowed=...) or <the original low layer>` (`raw_allowed(seat, match, cmd)` sees the
    command and may allow it by type, e.g. walking at any time, arm motions only through the skill; a multi-robot seat
    may give `state_of(seat, match, cmd)`), and `apply` accepts `noop`. `tools/generate.py` then gives every seat of
    the low-level tasks a skill container (no network, read-only, cannot see the simulator, the skill runs as nobody,
    its compute time counts as match time). A local live run: `python3 tools/live.py tasks/<low-level task> OUT
    oracle` (one container). Badminton is the example (`sports/badminton_g1`).

The mode switch introduces no new abilities (`[capabilities]` is the same for both modes). A change to
`framework/skilleval/` itself is a separate PR (every two-mode sport uses it; run stage 6 of each afterwards).

## Add or change a robot (the robot library, `bodies/`)

Robots are a shared resource library, not a separate part: `bodies/README.md` has the three concepts (the
robot's base model with its real limits; optional control libraries; modes declared by the sport), how a sport uses a
robot and an attachment (`sport.toml [body]`, or `[arm] body` for the limits-only arms), and the admission rules:

1. Source and licence: the model and meshes are redistributable (a licence file in the robot's directory, a line in
   `NOTICE`); `tools/make_model.py` records where they come from and every change; fine meshes stay out of git. A robot
   whose licence is not cleared is `status = "test-use"` and may not be used by a published sport.
2. Real limits with sources (binding): every limit in `body.toml` has a source in `[limits.<group>.source]`
   (the SDK / controller value over the URDF's; an unpublished value is `ESTIMATE:` with its method, or `NOT
   PUBLISHED:` with the reason it is not limited). Change a number: bump the robot's `revision`.
3. One limit / servo path: the robot's servo is built in `bodies/servo.py`; nothing else writes its actuators, and a
   sport drives it through its rig. `tools/ci/check-robot-limits.py` fails a sport that bypasses or loosens it.
4. Conformance: `python -m bodies.conformance <robot>` passes in a sport image (limits declared, servo reaches
   targets, limits enforced, appearance meshes, deterministic replay, the assembled configuration's hash).

A sport that adopts a new robot revision re-records its goldens in its own PR.

## Add a player

A player = a model + its harness + its play configuration (program play; direct, no-code play was removed and is kept on
branch `archive/direct-play`). Put the harness adapter in `players/harnesses/` (a Harbor
agent class) and add one `[[player]]` row to `players/players.toml` (model, harness, pinned version, play modes,
account **variable names** only, `config_version`); `python3 players/players.py check`. Evidence: one smoke match.
Players never know a sport and never reach match state. See [players/README.md](players/README.md).

## Add a renderer

Implement `renderers.base.Renderer` (`render(state, cameras) -> images`) in `renderers/<name>/` and register it in
`renderers/__init__.py`. Rules: it never changes physics or match state; it draws the same scene (geometry and camera
poses equal to the default MuJoCo renderer's, checked before drawing); for the players' images it meets the task's
frame budget (`renderers/budget.py`) and declares a GPU; re-rendered frames are labelled with its name. See
[renderers/README.md](renderers/README.md).

## Change the core

`core/` names no sport and no harness (`tools/ci/check-core-purity.sh`), computes no physics, and changes in its own
PR with a version bump (`core/__init__.py`), the core tests (`core/tests/test_core.py`) and every sport's golden replay
(`tools/golden.py replay <sport>`) passing. A core change also needs a short, user-facing entry for the new version at
the top of [CHANGELOG.md](CHANGELOG.md) (what changes for someone running or judging matches).

## Environment variables

Every environment variable is listed in [docs/ENV.md](docs/ENV.md) (checked by `tools/ci/check-env-doc.py`); a new
variable uses the `EO_` prefix and gets a row there in the same pull request.

## Legacy sports

Every sport of Season 1 is migrated to `sports/<sport>/` and `tools/generate.py`. The legacy generator
(`tools/olympiad/generate.py`), its rule check (`ci_checks/check-olympiad.py`), the stage-0 `wrapper` status and the
legacy metering reference copies were removed; they are in the git history.

## Rules for every contribution

- Generated tasks are never edited by hand; change the sources and regenerate.
- Pin everything (`FROM` digests, pip versions); no network during verification; the verifier runs in a separate
  sandbox and grades only declared artifacts.
- Shared metering files stay byte-identical (`tools/ci/check-v02-shared.sh`, rule I2).
- No credentials (only variable names), personal absolute paths, large binaries (> 5 MB), job directories, videos or
  agent transcripts in the repository (`tools/ci/check-no-host-paths.sh` for the v0.2 parts).
- New Python code is formatted with `ruff format` (line length 120).
- Before any PR: `bash tools/ci/run_all.sh` (all checks passed).
- A sport PR also goes through [docs/STANDARDS.md](docs/STANDARDS.md) item by item (evidence in the PR description).
