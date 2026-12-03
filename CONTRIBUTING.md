# Contributing to Embodied Olympics

Setup and the everyday commands: [docs/QUICKSTART.md](docs/QUICKSTART.md); what each directory holds: [README.md](README.md).

**Before you submit (every sport PR)**: the common standards and the shared resource settings, at the end of this
page ([Standards for a sport pull request](#standards)).

The design is [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): the parts (`players/`, `sports/`, `core/`, `framework/`,
`tools/`), the engines underneath (one physics engine per sport, pluggable `renderers/`), and three contracts between
them: (1) the seat protocol, (2) the World plugin contract, (3) the match record. **Each kind of change touches one place**, and
every boundary has a machine check:

| You want to | Change only | Do not touch | Check |
|---|---|---|---|
| add a sport | `sports/<sport>/` | core, players, tools | `tools/check <sport>` |
| add a model or a harness | `players/` (adapter + one row of `players/players.toml`) | sports, core | `python3 players/players.py check` + one smoke match |
| add a renderer | `renderers/<name>/` + one registry line | sports, core | `renderers/test_renderers.py` |
| open a competition | `competitions/<id>.yaml` | all code | `./eo comp check`; versions frozen for the season |
| add a viewer or a report | `tools/` | anything that affects a match | runs on existing records |
| change match rules (protocol, formats, validity) | `core/` in its own PR, with a version bump | the sports | every sport's golden replay |
| add or change a robot (model, limits, attachment, control library) | `bodies/` (the robot library) | core; the sports that use it change in their own PRs | `python3 -m bodies.conformance <robot>`, `tools/ci/check-robot-limits.py` |
| give a sport a skill contract (the Engineer seat's optional skill diagnostics) | `sports/<sport>/` (uses the shared `framework/skilleval/` library) | core, `framework/skilleval/` | `tools/check <sport>` (stages 1 and 6), `tools/ci/check-skilleval.py` |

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
sport it replaces ([docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), section 1.6).

**Capability declaration** ([docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), section 1.3): `sport.toml [capabilities]`
gives `a1`-`a4` and `b1`-`b3`, each 2 (primary), 1 (secondary) or 0 (none), and `physics`, the physics types tested
from a fixed vocabulary. `tools/check` stage 1 requires the section; `python3 tools/capabilities.py` prints the sport x
capability matrix (JSON) the site uses.

1. **Copy the example**: `cp -r sports/hello sports/<sport>`; rename in `sport.toml` and `plugin.py`; delete
   `golden/`. hello is target throwing, turn-based, single + duel, about 200 lines, with the skill contract `aim` (the section "The Engineer mode and its skill diagnostics" below).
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
   spectator video, default 300). A sport with a
   skill contract also runs (6): the post-match evaluator on our implementation, the low level's reference skill and
   boundary baseline, the skill feasibility test (the contract's `b9_test`) and the isolation probe (next section).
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

## The Engineer mode and its skill diagnostics

The Engineer track is defined in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) (section 4) with the robot and mode rules
of section 6. What sports share lives in [`framework/skilleval/`](framework/skilleval/README.md); a sport writes only
what is its own. The smallest complete example is `sports/hello` (the skill `aim(x, y)`: the player implements it from
the launcher's flight model; the platform's own implementation lowers a landing point to one throw).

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
7. **Reference solutions** (robot and mode rule 4): the platform's implementation + `[players] reference` (wins from
   the cameras only), and `lowlevel/reference/`, implementing the skill with the manifest's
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

A skill contract introduces no new abilities (`[capabilities]` is unchanged). A change to `framework/skilleval/`
itself is a separate PR (every sport with a skill contract uses it; run stage 6 of each afterwards).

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
4. Conformance: `python3 -m bodies.conformance <robot>` passes in a sport image (limits declared, servo reaches
   targets, limits enforced, appearance meshes, deterministic replay, the assembled configuration's hash).

A sport that adopts a new robot revision re-records its goldens in its own PR.

## Add a player

A player = a model + its harness + its play configuration (program play). Put the harness adapter in `players/harnesses/` (a Harbor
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
- A sport PR also goes through the [standards below](#standards) item by item (evidence in the PR description).

<a id="standards"></a>
## Standards for a sport pull request

**Readers**: sport owners and your coding agents. Before you open a sport PR, go through this section item by item
and give the evidence for each item in the PR description. These are the common standards (14 standards in five
categories A-E, plus the resource settings every sport shares, R, and the submission process, P); code comments and
sport files cite them by their ids ("STANDARDS C4", "A4-persist"). How the platform fits together:
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

Each standard states two things: the **rule** and **how to check** (command, evidence, who looks). The items of the [copy-this checklist](#howto)
have three more parts: **do** (what to implement), **check** (the commands that verify it) and **example** (our code
and PRs that already do it); copy the example's code into your sport.

### One-page checklist

| Category | In one line | Main checks |
|---|---|---|
| [R Resources](#res) | one set of numbers for seats, world, platform seat, practice player, GPU, memory and pids limits; a sport declares only a few measured values | `python3 tools/generate.py machine <sport>`, `python3 tools/generate.py check` |
| [A Competition & evaluation](#a) | rules close to the rulebook; strong reference and opponents; controlled evidence per capability; fixed review windows; hidden seeds for claims | sport card (the sport's page on the project website) sections 2-4, `tools/check <sport>` |
| [B Simulation realism](#b) | real data A+B+C; real-time sports always at real time x1 (hard), camera L = 2; time statements match reality | `tools/prompt_smoke.py`, a full x1 match's `final.json` |
| [C Interface & resources](#c) | one rule for track conditions; prompts generated from config; the practice player is our strongest program | `tools/prompt_matrix.py`, `tools/practice_check.py` |
| [D Fairness & integrity](#d) | the seat gets no truth, opponent internals or seeds; a leak test on every endpoint | leak tests, `tools/ci/check-hidden-seeds.sh` |
| [E Verification & operations](#e) | hunt exploits yourself before model runs; goldens, CI, replay memory; per-seat usage recorded | `tools/check <sport>`, `tools/ci/runner/sport_tests.sh --only <sport>` |
| [P Submission process](#p) | one PR per feature, draft first, full CI run by the maintainers before merging; no site names in code; keep raw data | `RO_PR_BASE=origin/main tools/ci/check-pr-scope.sh` |

Host Python must be >= 3.11 (the tools use `tomllib`).

<a id="howto"></a>
#### Copy-this checklist

Each item's do and example parts are in the standard (follow the ID). Run the commands at the code repo's root, with
`<sport>` the sport id and `<task>` the task directory's name.

| ID | Item | Check |
|---|---|---|
| [A4-unit](#a4-unit) | Match unit | `unit_noun` prints the unit (not `None`); `grep -l "After every scoring unit" tasks/<sport>-*/instruction.md` prints nothing |
| [A4-persist](#a4-persist) | Persistent Engineer task | `python3 tools/generate.py check <sport>`; the lock `provenance.gaps` of every `tasks/<sport>-*-persistent-*` is `[]`; `python3 -m pytest sports/<sport>/tests/test_series_stats.py` |
| [C3-strong](#c3-strong) | Strongest practice player | `[devworld.practice_player] strength` gives multi-seed measurements; `python3 tools/practice_check.py tasks/<task> practice_player` exits 0 |
| [C3-rt](#c3-rt) | Realtime practice | `python3 tools/practice_check.py tasks/<task> --realtime practice_player 1 --seconds 120`, then `self` and `none` |
| [C4-kit](#c4-kit) | Seat kits: environments and libraries only | `PYTHONPATH=framework python3 -m skilleval.toolkit check sports/<sport>/seat/toolkit.toml`; `grep -rniE "WalkTask\|bodies\.gpu\.rl\|\bppo\b\|reward\|curricul\|self.?play" sports/<sport>/seat/` |
| [C4-twin](#c4-twin) | GPU training twin = the match | `python3 -m pytest sports/<sport>/tests -k "are_the_match or between_worlds"` |
| [D1-feed](#d1-feed) | Persistent feed between matches | `python3 -m pytest framework/run/tests/test_series_feed.py sports/<sport>/tests` |

<a id="res"></a>
### R. Shared resource settings (every sport)

#### R.1 The match machine

**A match must run on one 48-vCPU machine (a hard requirement)** (3 L3 cache domains of 16 vCPU; formats with more than 2 player seats use a 96-vCPU machine, see the exception below). The table gives the default split; if x1 cannot be reached with it, the parts' CPU counts can be adjusted (e.g. a few more for the world, fewer for the platform seat), but the total must still fit this 48-vCPU machine. Bring the measurements and discuss it with us first; the platform makes the change. 1 vCPU = one hardware thread (with SMT one physical
core = 2 vCPU).

| Part | vCPU | Memory | pids limit | GPU | Set in | Can a sport change it? |
|---|---|---|---|---|---|---|
| Player seat | 16 = one whole L3 domain, a seat never spans domains; all of a seat's containers (player, practice service, skill) share this one cpuset | see R.2 | see R.2 | see R.3 | `framework/task/defaults.toml [seat.cpus]` | no; the generator refuses `[pool] cpus` |
| World container | 12, fixed inner split: physics+referee 2 / rendering 8 / plan workers 2 (an action layer that plans: 1 exclusive per seat; without one the 2 go to rendering) | 8g | 256 | none (camera images rendered on CPU) | `core/machine.py` (`WORLD_VCPU`, `WORLD_SPLIT`); memory and pids in the sim service of `tools/generate.py` | no; `sim_cpus`, `plan_cpus` refused |
| Platform seat (a scripted opponent's program) | default = the track's seat size, 16; a measured sport declares its value | inside the world container | inside the world container | none | `core/platform_seat.py TRACK_CPUS`; `sport.toml [platform_seat] cpus` + `measured`, `level_cpus` | yes, only from measurements (R.5) |
| Practice player container (one per seat) | default 1; with `cpuset = "seat"` pinned onto the seat's own vCPUs | default 1g | default 64 | none | `sport.toml [devworld.practice_player] resources` | yes, in `resources` |
| System | 2 | - | - | - | `core/machine.py SYSTEM_VCPU` | no |

- A duel (two player seats): 16 + 16 + 12 + 2 = 46 <= 48. One player seat against a platform opponent: 16 + platform
  seat + 12 + 2.
- **Exception: formats with more than 2 player seats use one 96-vCPU machine**: the c4d-highcpu-96 class
  (6 L3 domains of 16 vCPU). Every seat keeps its 16 vCPU (one whole L3 domain) and the world its 12; e.g. the drone
  heat 3 x 16 + 12 + 2 + 3 = 65 and the final 4 x 16 + 12 + 2 + 4 = 82, both <= 96. The TaskSpec's `machine` says
  `machine_vcpu = 96`, `machine_class = "c4d-highcpu-96"` and `fits` against 96 (set in `framework/task/defaults.toml
  [machine.multi]`). Such a task's compose has no default cpusets; `tools/pool_alloc.py` places the seats on the host's
  L3 domains. Duels and single-seat formats keep the 48-vCPU machine. Engineer team formats with one seat per robot
  still have no machine; a format that does not fit 96 either (e.g. 6 seats, 110) is marked `fits = false`.
- Minimums for outside users only (never the official setting): the minimum stable seat `[seat.min_cpus]`
  Engineer 8 (a sport that differs writes `sport.toml [machine] min_seat_vcpu`); the minimum stable world
  `[machine] min_world_vcpu` and its render config `min_render` (the minimum stable world measurement below;
  `"VCPUMIN"` when not measured).

#### R.2 Containers in a seat: memory and pids

| Seat | Memory | pids | Set in |
|---|---|---|---|
| Engineer seat | one 32g pool, split per container: practice service 4g, skill 2g, the rest to the player | player 8192 / practice service 256 / skill 64 | `defaults.toml [seat.memory]`, `[seat.pids]`; a sport's `[pool]` may raise, never lower them |
| Disk | 40GiB (not enforced today) | - | `defaults.toml [seat] disk` |
| Persistent snapshot | soft cap 20 GB, `game status` warns at 80 % | - | `defaults.toml [series]` |
| Network | package installs during preparation (egress); during play only the world and the model gateway | - | TaskSpec `seat_resources.network` |

Every container has `memswap_limit` = `mem_limit` (no swap).

#### R.3 GPU

- **GPUs are not limited to humanoids: any sport may have a GPU tier, decided by evidence**: build it on CPU first;
  then try a GPU; a GPU tier is set (and written on the sport card) only if GPU training brings a match benefit in the
  same preparation time (controlled evidence). The humanoid / legged Engineer track gets a GPU by default today.
- **GPU class**: per seat half an NVIDIA RTX PRO 6000 Blackwell, one MIG
  `2g.48gb+gfx` instance, 48 GB, about 1.1 x an RTX 4090. The task says `[pool] gpus = 1` (or
  `[[tasks]] pool = { gpus = 1 }`); the TaskSpec writes `gpu_class = "rtxpro6000/mig-2g.48gb+gfx"` and `gpu_slice`.
  A whole card or another slice is not this class. The class is in `defaults.toml [seat.gpu]`.
- **A GPU tier needs evidence**: with the same preparation time, GPU training must bring a match gain. SSL
  measured no gain from budget-matched GPU training against L2 / L3 and the champion Sumatra, so no GPU tier is
  recommended there.
- The world container uses no GPU: camera images are rendered on CPU, one fixed way per official configuration.

#### R.4 Where the CPUs are pinned

- Layout in `framework/task/defaults.toml [machine.layout]`: the system on core 0 (`"0,24"`), the world on cores 1-6
  of domain 0 (`"1-6,25-30"`), every player seat and the platform seat one whole domain each (`"8-15,32-39"`,
  `"16-23,40-47"`, in the order seat A, B, ..., platform seat).
- On another host `tools/pool_alloc.py` reads the L3 domains from sysfs and places the same layout. Run-time variables:
  `RCB_POOL_CPUS_<SEAT>` (seats), `RCB_SIM_CPUS` (world), `RO_PLATFORM_CPUS` (platform seat, `last:N` of the world
  container).
- When the platform seat's pinned CPUs are fewer than its declared `cpus`, a real-time match refuses to start (core
  0.5.13); `RO_PLATFORM_UNDERSIZE=allow` only for measurements.

#### R.5 How to measure and declare

| What | How to measure | Where |
|---|---|---|
| Platform seat vCPU | pin the opponent program to 1 / 2 / 4 / 8 / 16 vCPU, a few matches each (several seeds); look at per-step time, late replies and scores; take the smallest size where nothing changes, add a margin at a knee | `[platform_seat] cpus = N` + `measured = "report id: one-line evidence"` (1 to the seat size, checked by the generator); a level that needs another size: `level_cpus = { "4" = 8 }` |
| Minimum stable world | At x1, L = 2, lower the world vCPU to the fewest that still pass the x1 gate, with its render config | `[machine] min_world_vcpu`, `min_render = {workers, procs, threads}` |
| Request size limit | default 64 KiB; for more, measure two things: the x1 latency with the largest request, and the post-match replay memory of the longest match | `[limits] request_max_kib = N` + `measured = "report id: one-line evidence"` (a whole number from 64 to 1024, checked by the generator and `tools/check`; the match and practice services both take requests up to it, `game spec` states it in `request_limits.body_max_kib`; core 0.5.20) |
| Practice player container | measure its program (single-threaded = 1) | `[devworld.practice_player] resources = { cpus, memory, pids, cpuset? }` |
| Limits of a heavy sport in local checks | peak of the largest check stage | `[check] pids_limit`, `memory` (read by `tools/docker_limits.py`) |

Platform seats today: soccer_hsl 4, soccer_ssl 2 (L4 Sumatra 8), badminton_g1 2, drone 2; measured suggestions for
other sports: 6 for a heavy humanoid planner, 2 for single-thread planners, 1 for light opponents. A sport whose opponent still runs in the world thread
moves it into its own process first; until then `cpus` only adds CPUs to the world.

Check: `python3 tools/generate.py machine <sport>` prints each task's machine table (seats, world, platform seat,
practice players, total, `fits`); regenerate after a change (`python3 tools/generate.py <sport>`) and pass
`python3 tools/generate.py check`.

A practice player with `cpuset = "seat"` (pinned onto its seat's vCPUs) adds no vCPU in the machine table
(`practice_players.vcpu_each = 0`; its `cpus` is only a cap inside the seat's 16); an unpinned one still counts its
`cpus`. SSL duel: 16 + 16 + 12 + 2 = 46, `fits = yes`.

#### R.6 Containers on your host, in tests and on clusters

- **Every `docker run` carries `--pids-limit` and `--memory`** (one fork loop once froze a whole shared machine). The
  tools use `tools/docker_limits.py`: default `--pids-limit 1024 --memory 16g`; a sport's `sport.toml [check]
  pids_limit` / `memory` overrides; the operator overrides with `RO_DOCKER_PIDS_LIMIT` / `RO_DOCKER_MEMORY`. Fork,
  stress and isolation tests run only in limited containers.
- Bulk experiments, golden re-recording and rendering run on clusters or dedicated hosts, never on the CI hosts.

#### R.7 Usage to report per seat

For every model match and every seat record: preparation used (wall clock and share of the limit), GPU-busy minutes
and peak GPU memory, what was trained, program restarts, review actions, input / output / cached tokens, subscription
quota. It goes into the sport card's "model experiments" section (appended per round, with charts). See [E2](#e2).

<a id="a"></a>
### A. Competition & evaluation

<a id="a1"></a>
#### A1 Match and competition rules

**Rule**
1. A match's rules (Part A) belong to the sport; a competition's scoring, ranking, tie-breaks and continuity (Part B)
   belong to the competition.
2. Rules follow the real rulebook (`sport.toml [rulebook]`); every deviation has an id, a reason and whether it affects
   the result (`[[deviations]]`).
3. A round-robin draw in regular time is a draw; play-offs and the open boards' matches must produce a winner. The tie-break order is
   frozen before the season.
4. **A rule fix is the smallest change closest to the rulebook.** E.g. an HSL robot removed while fallen lies
   on its back at the touchline and returns once it stands; a pushed-over call needs >= 60 N s of contact within
   0.5 s; the G1 receiver may choose its stance
   inside its service court, as BWF allows.
5. **Measure the physical upper bound before changing a rule**, to know whether the problem is capability or
   setup. E.g. nearly every legal G1 serve is physically returnable, so serve dominance is mainly the reference's
   capability gap and the serve rule stays.
6. **Where real match data exist, compare outcome statistics with them.** E.g. SSL goals within 10 s after a
   free kick against 78 real Division A 2023-26 logs.
7. **A contact that cannot happen physically is a fault or a call**, written into the rules (e.g. a shuttle
   passing through a G1 body becomes a body-touch call).

**Check**: each deviation has a test or a replay clip; draws, penalties and the half-time window checked in CPU smoke
matches; standings recomputed from stored replays, bit-identical; the card's "rules and deviations" agrees with
`game rules`.

<a id="a2"></a>
#### A2 Opponents

**Rule**
1. Platform opponents run as player seats: own process and CPUs, observation L steps late, commands in effect at
   r + L (`core/platform_seat.py`). Information asymmetry is allowed
   when declared in `[[asymmetry]]`.
2. Every sport has L1-L3 scripted opponents, weakened only in decisions; **strength strictly increases,
   L1 < L2 < L3**, and when a recognised champion program exists it is the top level (SSL: TIGERs Sumatra as L4).
3. **The reference must beat naive baselines** (e.g. SSL's shoot-on-sight) and is measured against the
   strongest opponent: against the champion Sumatra the naive baseline no longer beats the SSL reference.
4. **Strengthen a weak opponent before measuring with it.** Weak opponents hide capability effects (A3).
5. Difficulty target: the strongest model wins at most 50 % against the reference opponent.
6. The platform seat's CPUs are declared from measurements ([R.5](#res)).

**Check**: a table of the reference's win rate against every level and the naive baselines (several seeds per cell,
with intervals) on the sport card; `final.json integrity.platform_seat` present; re-calibrate after any
match-changing change.

<a id="a3"></a>
#### A3 Task necessity and capability evidence

**Rule**
1. Every capability in the card's capability contract has a role (primary / secondary / candidate / not tested);
   "verified" needs evidence.
2. Release gate E2: every primary capability has at least one controlled comparison (ablation); evidence carries
   `supports: yes | no | pending` and only `yes` with `current` (or `compatible` with `compatible_check`) counts.
3. **Measure against strong opponents.** Weak opponents hide effects: wheeled soccer's ablations run against the
   champion software (Sumatra), and a G1 sport's ablation was re-run against its strengthened reference.
4. **Enough paired seeds to see the effect**: size the seed count to the effect, more seeds for small effects (e.g. one wheeled soccer ablation used 80; not a fixed number), with intervals; an
   effect that does not robustly clear significance stays `pending`.
5. **Clean comparisons**: switch off one mechanism at a time, nothing else changes.

**Check**: evidence rows per primary capability in card section 2; the website's card check (at freeze every primary
capability needs at least one supporting statement).

<a id="a4"></a>
#### A4 Agent autonomy and improvement

**Rule**
1. Four phases stated: prepare -> run -> review -> improve; programs may be replaced during the match; editing files
   does not change the running program.
2. **Review windows follow the task configuration and are not changed because of exploits** (in-match
   self-improvement is a design goal).
3. **A player cannot create extra review windows**, e.g. by forcing dropped balls or stoppages to buy review
   time. HSL gives no review after a dropped ball. The exploit hunt ([E1](#e1)) tries this
   explicitly.
4. Every program update and controller snapshot is recorded (`controllers/<seat>/snap_NNN.json`, weights included);
   snapshots let you evaluate the program's strength after each review, separating starting strength
   from in-match improvement.

5. **Every sport declares its match unit**: when one scoring unit ends the world pauses and the players review. The
   unit is the sport's own scoring unit, e.g. a goal in soccer, a point in badminton, a flight in the drone time
   trial, a lap in racing, an at-bat in baseball, a throw in javelin.
6. **Every sport has a Persistent Engineer task, solo sports too**: one model plays several matches in a row, each
   with the previous match's program, post-match statistics and its own diagnosis. Head-to-head sports add a
   persistent duel; solo sports add a solo series (one line per entrant), ranked by the rule the task declares.

**Check**: CPU smoke matches check the review windows and `game program` start / stop; the exploit report has a
"review farming" result; items 5 and 6: see the two entries below.

<a id="a4-unit"></a>
**Copy this, A4-unit: the match unit**
- **Do**: in the `sport.toml [spec]` rule text about stoppages or scoring, write "after each <unit> the world freezes"
  (or "the world freezes after each <unit>"), with the sport's own noun: point, goal, round, lap, at-bat, throw. The
  generator reads the unit from that sentence into the prompt ("After every point the world freezes ...") and the
  Sport Card.
- **Check**:
  ```
  python3 -c "import sys,tomllib; sys.path.insert(0,'.'); from framework.task import rules; print(rules.unit_noun(tomllib.load(open('sports/<sport>/sport.toml','rb'))))"
  grep -l "After every scoring unit" tasks/<sport>-*/instruction.md
  ```
  The first prints the unit (`None` means undeclared); after regenerating the tasks the second prints nothing; the
  Sport Card's "Simulation & interface" page shows no "not declared".
- **Example**: badminton_g1 `match` ends with "after each point the world freezes for the players' reviews";
  soccer_hsl and soccer_ssl `stoppages` say "the world freezes after each goal"; drone `real_time` says "after each
  round or heat the world freezes". The code that reads the unit: `framework/task/rules.py` `unit_noun`.

<a id="a4-persist"></a>
**Copy this, A4-persist: the Persistent Engineer task**
- **Do**:
  1. Add a `[[tasks]]` for the Engineer task in `sport.toml`: `id` ending in `-persistent-standard`,
     `continuity = "persistent"`, format, track, action level and preparation time as in the fresh task.
  2. A solo series ranks by the mean of its rounds by default (`mean_round@1`: the mean of the N rounds, a round
     without a valid result counting 0, ties by the best round, then lots). The older rules
     `last_round@1` (the last round) and `best_round@1` (the best round) can still be declared with
     `series_rule = "..."`; the release uses neither.
  3. Add `sports/<sport>/series_stats.py`: `series_stats(ctx)` computes the sport's post-match statistics from the
     event summary in `final.json` (no replay), with a test `sports/<sport>/tests/test_series_stats.py`.
  4. Regenerate the tasks (`python3 tools/generate.py <sport>`).
- **Check**:
  ```
  python3 tools/generate.py check <sport>
  python3 -c "import json,glob; [print(p, json.load(open(p))['provenance']['gaps']) for p in sorted(glob.glob('tasks/<sport>-*-persistent-*/manifest.lock.json'))]"
  python3 -m pytest sports/<sport>/tests/test_series_stats.py
  ```
  At least one persistent Engineer task is listed and each prints `[]` (no lock gaps);
  `python3 tools/prompt_matrix.py --out DIR` reports 0 problems.
- **Example**:
  - Solo series: the drone time trial (`drone-racing-engineer-persistent-standard`,
    `sports/drone/series_stats.py`); stuntcar (`sports/stuntcar/series_stats.py`), with `series_rule` added
    by the framework and the stuntcar revision, now `mean_round@1`.
  - Duels: badminton_g1 (`badminton_g1-duel-engineer-persistent-standard`,
    `sports/badminton_g1/series_stats.py`).

<a id="a5"></a>
#### A5 Evaluation protocol and validity

**Rule**
1. Competition results come from the competition rules; claims about capability, improvement or generalisation need
   experiments under comparable conditions (seeds, side swaps, controls, intervals).
2. **Official matches and model experiments always use hidden seeds.** E.g. the drone's dev seed 1 course can
   be computed from the public `race.py`.
3. **Every model match is rendered and watched**: deterministic replay (hash match) -> CPU render -> a 2-4 min
   highlight reel + key clips; before cross review, a first pass on q1 (legal, sensible core interaction), q2 (did
   the target capabilities get a chance to matter), q3 (any degenerate mechanism that breaks the measurement).
4. **The sport card has a "model experiments" section**: per round GPU use and windows, preparation used,
   what was trained, program restarts, review actions, tokens, with charts, appended per round.

**Check**: TaskSpec `seeds` and `[official.hidden_seeds]` (`tools/ci/check-hidden-seeds.sh`); videos, highlights and
q1-q3 in card section 4; the model experiments section has this round's data.

<a id="b"></a>
### B. Simulation realism

<a id="b1"></a>
#### B1 Physical realism A+B+C

**Rule**: A bodies from vendor data; B actuation: the platform's PD, players may send any non-negative kp / kd and
feed-forward torque, only torque is limited, humanoid PD damping integrated implicitly; C objects and contact
calibrated on real data, actions with real scatter carry seeded execution error. What is not modelled (heating, bus
power, back-EMF, custom curves) is listed. Rule and physics changes follow measurements: the physical upper
bound first ([A1](#a1) item 5), outcome statistics against real data where they exist ([A1](#a1) item 6).

**Check**: `body.toml`, `sport.toml [sport] physics`, `[[deviations]]`; comparisons with real robots (get-up time,
kick speed, gait); equipment sports: >= 90 % of balls returnable.

<a id="b2"></a>
#### B2 Time and latency

**Rule**
1. **Every real-time sport plays in real time (x1, a hard requirement)**: one second of game time is one second of wall time and the world never waits for the player's program; a format that cannot run at x1 is not released for now. If it truly cannot, bring the measurements and discuss it with us. One camera frame per control
   step, latency L = 2 steps; commands in effect at r + L; the world does not wait.
2. **What the seat is told about time must be true.** `game time` gives the current phase and the time left in
   one line (core 0.5.14); the real-time `game status` carries `deadlines` (`prepare_left_s`, `review_left_s`,
   `match_left_s`, `wall_cap_left_s`, core 0.5.13). In one test a model could not find the time left and started the
   match after 331 s of its 1800 s preparation.
3. The expected match length is declared in `typical_sim_s` so the prompt can state it.

**Check**: `python3 tools/prompt_smoke.py tasks/<task> OUT --competition championship|arena|board` checks the
prompt's statements one by one (time included); a full x1 match's `final.json`: late frames <= 0.05 %, world lag p99
< 10 ms, `integrity.late_acts` = 0, replay bit-identical.

<a id="c"></a>
### C. Agent interface & resources

<a id="c1"></a>
#### C1 Track conditions

| Track | Gets | GPU | Preparation |
|---|---|---|---|
| Engineer (non-legged) | nothing (`[seat.low] policies = []`) | none by default; a GPU tier with evidence ([R.3](#res)) | 30-60 min |
| Engineer (humanoid / legged) | nothing; gets up by itself after a fall | half an RTX PRO 6000 ([R.3](#res)) | 2 h |

- Only when "nothing" is impossible does a sport list one fallback policy from `bodies/policies.toml`, with the reason
  on the sport card.
- **Preparation time is set by a ladder experiment** (e.g. humanoid 1 / 2 / 4 h, others 30 / 60 min), reporting
  how much of the preparation each cell actually used. Ladder task variants live on experiment
  branches only, never in a release.

**Check**: TaskSpec `track`, `seat_resources`, `timing.prepare_s`; the Engineer seat holds only what its toolkit
declares (the generator's `weights` / `skills` / `policies` checks).

<a id="c2"></a>
#### C2 Seat prompt

**Rule**: prompt = task template + competition brief + match facts, 8 chapters, every number read from configuration,
no sentence written for one sport. Say "practice player", never NPC. A sport whose practice world takes `set` gets a short-scene line (generated from `[devworld] set_scene`, see
[C3](#c3)); time statements are true ([B2](#b2)).

**Check**: `python3 tools/prompt_matrix.py --out DIR` reports 0 problems. **CI does not run `prompt_matrix`**:
run it yourself on your branch and put the result in the PR description.

<a id="c3"></a>
#### C3 Practice environment and practice player

**Rule**
1. Three practice opponents: `none` / `practice_player` / `self`; the practice world has the match's physics; state
   whether it resets, whether it gives truth and when it is available.
2. **The practice player is our strongest program** (the agent learns from it; both seats of a duel get the
   same practice player, so a strong one is fair). Measure how far the current practice player is from our strongest
   program first, then replace it (SSL uses the champion Sumatra).
3. The practice player is a black box: its own container, reached only through the practice service, never an
   official opponent, no official files (`official = false`). **It may read its own side's truth** when
   declared in `[devworld.practice_player] truth_state = true` and in its note; the seat's own observation never
   carries truth and its files never enter the seat.
4. **Practice must let the seat drill the match's hard parts**: e.g. the badminton practice world alternates
   the first server by seed so the seat can practise receiving (G1 used to let the seat always serve and the match
   became a serve contest).
5. **Scene setting**: the practice world can set up short scenes with `set` (`[devworld] set` documents the
   arguments, `set_scene` says what it places; the plugin implements `practice_set` / `practice_scene`), so a seat need
   not play whole matches.
6. **Weaker modes stay as options** (e.g. HSL `strong` / `loco` / `camera`, drone `strong` / `fair` /
   `moderate`, strongest by default).
7. The wall time of one practice game must fit the preparation time (one SSL game against Sumatra takes about 20 min,
   so 1 h of preparation allows about 3); state it on the card.

8. **A real-time sport's practice world can practise against the practice player and against
   itself in real time**: the practice player acts through the realtime service as a seat does and pays its own
   latency (also when it sits at another action level than the seat); against itself one program controls both
   sides.

**Check**: `[devworld.practice_player] strength` gives the measured strength (against L1-L3 and the reference, several
seeds); `python3 tools/practice_check.py` (numeric consistency); the seat's `/opt/practice` in the generated task holds
no practice player file; the release check in `framework/task/practice.py` passes; items 2 and 8: see the two entries
below.

<a id="c3-strong"></a>
**Copy this, C3-strong: the practice player is our strongest program**
- **Do**: measure the current practice player against every program we have (reference, L1-L3, a champion program)
  on several seeds, then put the strongest into `[devworld.practice_player]`. When it reads its own side's truth,
  write `truth_state = true` and say so in its note; weaker older modes stay as scene options, the strongest is the
  default.
- **Check**: `[devworld.practice_player] strength` gives the measurements (opponent, seeds, wins and scores), and it is
  no weaker than the reference and the top level there; `python3 tools/practice_check.py tasks/<task> practice_player`
  exits 0.
- **Example**:
  - soccer_hsl: vs L3 10/10 and 8/10, vs L4 5/10 and 4/10, vs the Engineer camera reference 10/10 (36:0); the
    old practice player 0/10 vs L3.
  - drone: alone it finishes 30/30, 30/30, 25/30 rounds at L1-L3 (the old one 3/30, 2/30, 0/30); in duels it
    beats the camera + IMU reference 7/10.
  - soccer_ssl: the champion Sumatra, vs L3 8-4-4 (24:11), vs the reference 20-0-0 (97:0).
  - How to write it: `[devworld.practice_player] strength` in `sports/soccer_ssl/sport.toml`, `sports/drone/sport.toml`.

<a id="c3-rt"></a>
**Copy this, C3-rt: realtime practice against the practice player and self**
- **Do**:
  1. A practice player that reads no images gets `realtime_images = false` in `[devworld.practice_player]` (or its
     variant): the realtime practice world draws no frames for it and it gets the state only. If one of its modes
     reads images, add `realtime_images_scene = { practice_player = ["<mode>"] }`.
  2. Practising against itself with cameras, both sides observe and the practice container's memory grows. Give
     practice its measured share of the seat pool: `pool = { memory = "...", gpus = ..., split = { practice = "..." } }`;
     the player's share stays as before.
- **Check**:
  ```
  python3 tools/practice_check.py tasks/<task> --realtime practice_player 1 --seconds 120
  python3 tools/practice_check.py tasks/<task> --realtime self 1 --seconds 120
  python3 tools/practice_check.py tasks/<task> --realtime none 1 --seconds 120
  ```
  All three exit 0; pace >= 0.98; the practice player has 0 faults and does act; peak memory fits the practice share.
- **Example**: `core/practice.py` `RTPracticePlayer`, `core/realtime.py` `Lane` (an action layer per seat level);
  `realtime_images = false` in badminton_g1 and soccer_hsl, soccer_hsl
  `realtime_images_scene = { practice_player = ["camera"] }`; the soccer_hsl Engineer seat
  `pool = { memory = "36g", gpus = 1, split = { practice = "12g" } }`.

<a id="c4"></a>
#### C4 Compute and training resources

All values and fields: [R. Shared resource settings](#res). A seat with a GPU has a pinned training environment
(/opt/train), the robot's GPU twin and a parity test ([docs/gpu_training_kit.md](docs/gpu_training_kit.md)).

**Seat kits give environments and general libraries only**: environments (the twin, its observation /
action API, the minimal referee, physics, samplers of legal incoming balls, parity tests, scripted opponents that are
part of the world) and general libraries (a ready RL trainer: rsl_rl, PyTorch, mjlab, Warp) may ship; training
examples (e.g. WalkTask, PPO example scripts), reward functions, curricula or drill presets and example policies may
not. As before, Engineer seats get no pretrained skill policies (walking, kicking, ...; [C1](#c1)). Instruction and doc
text states what the environment supports and never recommends a method.

<a id="c4-kit"></a>
**Copy this, C4-kit: seat kits give environments and general libraries only**
- **Do**: `seat/toolkit.toml` lists environments and general libraries only; its `api` and texts state what the
  environment can do. Remove training examples, rewards, curricula, drill presets, example policies and pretrained
  skill policies; then run the toolkit check below with `--fix` to refresh the sha256, bump `[toolkit] version` and
  regenerate the tasks.
- **Check**:
  ```
  PYTHONPATH=framework python3 -m skilleval.toolkit check sports/<sport>/seat/toolkit.toml
  grep -rniE "WalkTask|bodies\.gpu\.rl|\bppo\b|reward|curricul|self.?play" sports/<sport>/seat/
  python3 tools/generate.py check <sport>
  ```
  The toolkit check prints `ok`; grep leaves only version notes and sentences such as "written by the caller", no
  file, class or function that provides these things; the generator passes (its `weights` / `skills` / `policies`
  checks included).
- **Example**: `bodies/gpu/rl.py` without WalkTask and the PPO script; in
  `sports/badminton_g1/seat/toolkit.toml` and `sports/soccer_hsl/seat/toolkit.toml`, `TwinEnv(twin)` is an rsl_rl
  VecEnv whose observations, rewards, terminations and resets are the caller's; ssltwin without the PPO example,
  the trained-policy runner and the drill preset.

**Twin support principle**: the training twin contains everything that physically exists in the official
match, and none of the decisions a competitor makes. Four layers:

| Layer | What | Rule |
|---|---|---|
| 1 Body | the robot batched on the GPU, executed as in the match, with parity tests | must provide |
| 2 What exists in the match | ball / shuttle, net, field, the other robots' bodies, contacts; rule events (goal, out, fault) as data; a placement / reset API | should provide (re-implementing match physics is not what we measure) |
| 3 Neutral utilities | state read / inject, coordinate mirror, time advance, legal-state samplers with range arguments (no recommended distribution) | may provide |
| 4 Methods | self-play schedulers, opponent pools, pairing / orchestration wrappers, rewards, curricula, training loops, example policies | never |

Three questions per tool: does the real match contain it (provide); is it a neutral multi-use utility (may provide);
does it make a training decision for the competitor (do not provide). Seat text states what the twin contains and can
do, never recommends a method; utilities are not named after a method (no "SelfPlay API"; a neutral name such as
cross-world state transfer). Sports whose players physically interact (soccer) keep all robots in one world; sports
where the only coupling is the ball over a net (badminton) may use one robot per world plus state transfer, which is
physically equivalent.

**Twin defaults are the match**: a sport twin's defaults build the official match configuration
(everything that physically exists in the match: e.g. HSL 3 v 3, SSL 11 v 11, the court, net and shuttle), so a
default never sets a seat up to train alone; fewer robots stay a parameter. The seat text lists the match world's
twin before the robot-only twin and words both neutrally ("defaults to the match: 3 v 3; robots per team can be
set"). A body's generic twin (bodies/gpu) stays the robot alone.

<a id="c4-twin"></a>
**Copy this, C4-twin: the GPU training twin = the match**
- **Do**:
  1. Write the sport twin in `sports/<sport>/seat/lib/`: the body (the GpuTwin of `bodies/gpu`) plus everything that
     physically exists in the match (ball, net, table, field, track, hurdles, cue, the opponents' robots), rule events
     as data, a placement and reset API.
  2. The constructor's defaults build the official match configuration (team sizes, field); fewer robots per team
     stay a parameter.
  3. Sports with body contact keep all robots in one world; sports coupled only by the ball over a net may use one
     robot per world plus cross-world state transfer.
  4. Self-play only as a neutral capability (both teams controllable, cross-world state transfer); no scheduler,
     opponent pool, pairing wrapper, reward or training loop.
  5. Describe what the twin holds and can do in `[seat.low.train_kit] world` (the seat text lists it before the
     robot-only twin); declare its files in `seat/toolkit.toml`.
  6. Add two kinds of tests: defaults = the match (`test_*defaults_are_the_match`) and parity with the match world.
- **Check**: `python3 -m pytest sports/<sport>/tests -k "are_the_match or between_worlds"` passes; the sport card lists
  every twin utility and its layer, layer 4 empty.
- **Example**:
  - soccer_hsl: `sports/soccer_hsl/seat/lib/soccer_twin_gpu.py` `SoccerTwin`, 3 v 3 by default; test
    `sports/soccer_hsl/tests/test_gpu_kit.py::test_soccer_twin_defaults_are_the_match`.
  - badminton_g1: `sports/badminton_g1/seat/shuttle_gpu.py` `ShuttleTwin` with the shuttle, net, court and
    cross-world state transfer (`hit`, `mirror`, `advance`, `launch(..., at_step=k)`); tests
    `sports/badminton_g1/tests/test_gpu_kit.py::test_twin_files_are_the_match`, `::test_shuttle_shot_between_worlds`.
  - soccer_ssl: `sports/soccer_ssl/seat/ssltwin/twin.py` `SSLTwin`, 11 v 11 by default; test
    `sports/soccer_ssl/tests/test_gpu_twin.py::test_defaults_are_the_match`.
  - The `[seat.low.train_kit] world` key: (`framework/task/instruction.py`; see `sports/soccer_hsl/sport.toml`,
    `sports/badminton_g1/sport.toml`). The four layers: the table above.

<a id="d"></a>
### D. Fairness & integrity

<a id="d1"></a>
#### D1 Information and permission isolation

**Rule**
1. The Engineer seat holds only toolkit-declared files and listed policies; outside the seat only `game` and the model
   gateway; both sides of a duel have equal information, latency and resources.
2. **Leak-test every endpoint a seat can reach**: `game spec`, `game status`, `game observe` and every
   practice service endpoint, compared step by step during a match, so that nothing beyond the observation contract
   comes out. E.g. `game spec` used to return the true pose of cameras that move with a body, leaking the drone's true
   position; since core 0.5.14 a camera
   mounted on a robot declares `mount`.
3. Hidden seeds cannot be inferred from early observations or public code ([A5](#a5) item 2).
4. The practice player's truth and files never enter the seat ([C3](#c3)).

5. **The feed between matches of a Persistent series**: from earlier matches a seat gets only its
   own data, the referee's events and the broadcast video; never the opponent's commands, a seed or a record a world
   could be rebuilt from. The sport's own statistics reach the seat only through its `feed_fields` hook, which picks
   the seat-safe fields. The opponent's alias stays fixed within a competition (the framework does this; nothing to do
   in a sport).

**Check**: leak tests (a program reading each endpoint against the reference: a program with extra information plays
stronger, after the fix it falls back to the reference level); `tools/ci/check-seat-isolation.sh`,
`check-hidden-seeds.sh`; the generator's `weights` / `skills` / `policies` checks; item 5: see the entry below.

<a id="d1-feed"></a>
**Copy this, D1-feed: the Persistent feed between matches**
- **Do**: add `feed_fields(ctx) -> dict` to `sports/<sport>/series_stats.py`: a whitelist that picks from
  `ctx["final"]["sport_fields"]` the public fields both sides see (score, fouls, scoring record, results) and this
  seat's own fields; the opponent's internals (command timing, racket speed, contact point, the practice player's
  decisions) and the world's digests stay out. Without the hook no `sport_fields` reach the seat.
- **Check**: `python3 -m pytest framework/run/tests/test_series_feed.py sports/<sport>/tests` passes; `feed_fields` lists
  each field it gives of another seat (a whitelist); a solo sport may give every field but the world's digests.
- **Example**: `sports/soccer_ssl/series_stats.py` (whitelist `PUBLIC`: what the game controller shows both
  teams); `sports/stuntcar/series_stats.py` (solo: every field but the world's digest);
  `sports/badminton_g1/series_stats.py` (no opponent racket speed, contact point or offset, toss refusals or practice
  player decisions); `sports/soccer_hsl/series_stats.py` (no opponent kick timing).

<a id="e"></a>
### E. Verification & operations

<a id="e1"></a>
#### E1 Tests and reproducibility

**Rule**
1. Every sport passes the required stages of `tools/check <sport>`; golden replays are bit-identical (golden replays
   are recorded in the native float mode on a CPU with AVX-512 and reproduce on such CPUs, the CI hosts; on another CPU
   `tools/golden.py` reports them as different); the sport's own
   tests run in CI (add them to `FILES` of `tools/ci/runner/sport_tests.sh`).
2. **Hunt exploits yourself before model runs.** For every sport and after every rule or scoring change, use
   many cheap scripted programs on CPU to find ways to score without the target capability, to stop the opponent
   scoring, or to make the platform misjudge or be gamed. Method: list 15+ candidates (rule and referee edge cases,
   scoring, the observation and action interface, physics, opponents and practice player, the framework: preparation
   time, review windows, wall-clock caps, voids on purpose), write the cheapest script per candidate, run paired seeds
   to see the effect, classify (exploit / nuisance / platform bug / not reproducible), rank by damage, propose the fix
   closest to the rulebook, re-test after the fix. Report format: see Check below.
3. **Record and judge goldens only on AVX-512 hosts**: numpy's AVX-512 kernels change the numbers
   (`core/floatmode.py`); judging goldens on another CPU class shows mismatches unrelated to the code.
4. **Post-match replay memory is bounded**: in the world's 8g, the replay of the longest match (played to the
   wall-clock cap) must peak far below the limit; since core 0.5.16 the replay streams the file line by line. A sport with dense commands measures
   the replay peak of one longest match.
5. A match-changing change bumps the revision; platform failures void and replay, separate from agent failures.

**Check**: `tools/check <sport>`; `tools/ci/runner/sport_tests.sh --only <sport>`; the exploit report (ranked table:
exploit, gain, how easily a model finds it, fix, verification).

<a id="e2"></a>
#### E2 Cost records

**Rule**: every match records preparation and match wall clock, input / output / cached tokens, subscription quota,
GPU-busy minutes and peak GPU memory; **per seat, in the sport card's "model experiments" section**
([R.7](#res)).

**Check**: the run records (episode, `rate_limit_event`) -> the card's cost table and model experiments section have
this round's data.

<a id="p"></a>
### P. Submission process

1. **One PR per feature**, touching one part (core / sports / players / tools ...):
   `RO_PR_BASE=origin/main tools/ci/check-pr-scope.sh`.
2. **Open a draft PR from your fork** and run the tests locally ([docs/QUICKSTART.md](docs/QUICKSTART.md), section 5). A PR
   from a fork runs the static checks only; the maintainers run the full test suite before merging, often for several
   PRs at once. Nothing merges without a maintainer's review.
3. After a core PR, regenerate every task (`python3 tools/generate.py`).
4. Run `python3 tools/prompt_matrix.py` yourself (CI does not, [C2](#c2)).
5. **Generic code, no site names**: code, command-line flags, docs and PR text name generic mechanisms (container
   runtime `apptainer`, scheduler `slurm`, `--site <file>`), never our own clusters, partitions, accounts or paths;
   site details live in a config file outside the repository.
6. **Keep raw data**: downloaded real match logs and other raw source data go to a named dataset directory, a backup or
   a private dataset; never delete them because a parsed table exists. Data files stay out of the repository (no file over
   5 MB, no videos, no agent transcripts).
7. PR description: evidence per item of this document (R, A-E); name one contributor who did not develop the sport as
   cross reviewer; what cannot be met goes into the card's "blockers", listed in the PR description.
