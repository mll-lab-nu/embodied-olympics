# framework/skilleval/ — the shared skill-evaluation library

In the repository it lives at `framework/skilleval/`; in a generated simulator directory it is `skilleval/` (copied
there by `tools/sportlib.py`), so sport code keeps writing `from skilleval.contract import ...`.

The Engineer track (action level `low`) is **open robot control**: the player gets the robot model, a joint / actuator
interface with real limits, proprioception, physics and generic engineering tools (IK / FK / Jacobians, optimizers,
planners), **no task motor skill** (no hit, kick, throw or fly), and **no prescribed set of skills to implement**. A
pretrained walking policy is a resource the task declares: the player may use it or not, and its use is recorded. The
CPU and GPU tiers of a task have the same toolkit and differ only in compute; tiers restrict resources, never
methods. **The official score is the match result only.** A sport's skill contract (e.g. the drone's `fly`, hello's
`aim`) also defines the platform's own skill layer (action level `high`), which the platform's reference
implementation and the evaluator below use.

**Where this library stands: a skill contract is an optional diagnostic entry point, not the definition of the
engineer.** If the player leaves a skill under `/app/output/skill/` (e.g. the drone's `fly.py`), the evaluator here can
run the hidden-request test and the competition test on it after the match; the result is reported separately as a
capability diagnostic and never enters the official score. Without one, the match is played and scored as usual. The
"mandatory deliverable" and the "skill in the loop" (the core action in a match must go through the player's skill)
described below are an earlier form that some existing low-level tasks still use. The open form (in the skill-in-the-loop
open mode, raw commands always pass and the skill file becomes an optional on-board controller entry point; the
deliverable becomes optional in the instructions) is a separate code change.

**The hidden requests are not distributed with this release.** The paper uses no skill-diagnostic result and no
official result depends on one, so the sports' `lowlevel/cases/hidden.jsonl` files are not in the tree; `sport.toml`
still names the path (`[modes.low.cases] hidden`; the key goes with the next lock revision of the Tasks).
`tools/skill_eval.py` then runs the API test on the public practice requests (`--set public`, its default when the
hidden file is absent), and `tools/check` and `tools/ci/check-skilleval.py` accept the missing file. A seat never
received the hidden requests, so matches are played and scored exactly as before.

The name: this is the **mechanism of skill evaluation** (the contract base class, the toolkit manifest, hidden requests,
the sandbox, the evaluator); the skill APIs themselves (contracts, platform implementations, hooks) stay in each sport.
The sections in `sport.toml` are `[modes.high]` (the skill layer) and `[modes.low]` (the Engineer track).

Like `bodies/`, `framework/skilleval/` is a library that the framework defines and all sports share, **not a fifth part
of the framework**: the core does not know it; sports and tools use it. It names no sport (`tools/ci/check-skilleval.py`).
How to give a sport a skill contract: [docs/DEVELOPING.md](../../docs/DEVELOPING.md); the smallest complete example is
[`sports/hello`](../../sports/hello/README.md).

## What is in it

| File | What it does | Who uses it |
|---|---|---|
| `declare.py` | the format of `[modes.high]` / `[modes.low]` in `sport.toml` and their cross-checks (standard library only, imports no sport) | `tools/check` step 1, `tools/ci/check-skilleval.py`; on this release run `python3 tools/skilleval_release.py SPORT_DIR` instead of `declare.py` directly (the hidden requests are withheld; declare.py's own row names their declared file until the next lock revision) |
| `toolkit.py` | the format and sha256 check of the toolkit manifest `seat/toolkit.toml`: `python3 -m skilleval.toolkit check <manifest> [--fix]` | as above; sport authors |
| `contract.py` | `SkillContract`: request fields and ranges (the high-level action's schema in the core's format: number, vector, enum), how to measure, tolerances, the success of one request, summary metrics | the sports' contract modules, the simulator (`skill_contract` of `/spec`), the evaluator |
| `cases.py` | API-test requests: split by a hash of the id into a hidden set and a public practice set; the practice set gives the requests only | the sports generate cases; `declare.py` checks them |
| `host.py` / `sandbox.py` | run the player's skill in its own process: `python -I`, an emptied environment, its own directory, resource and time limits; started as root in a container, it drops to `nobody` | the evaluator |
| `layer.py` | `SkillLayer`: a skill implementation lowers the high-level actions to low-level commands (competition test: our fixed reference strategy + the player's implementation; usable directly in turn-based sports) | the sports' evaluation hooks |
| `inloop.py` | the skill in the loop (low level; planned to become optional: in the open mode raw commands always pass and the skill file is an optional on-board controller entry point): in the match the player's program makes skill calls (e.g. `hit`), the platform runs the player's own skill file and lowers the call to low-level commands; `step()` runs every `step_every` control steps through the core's `tick` hook (the commands are recorded as usual, so the match replays without the skill); the low-level commands in `free` always pass, the others as the sport's `raw_allowed(seat, match, cmd)` decides (it sees the command type), else 409; **compute time counts as match time** (in the match service a skill call runs outside the world lock, the world goes on, and the result takes effect at the next control step after it is done; `step()` and loading run in a background thread; `core.local.play` uses `timing="free"`); the file is reloaded at the start of a point only when it changed; every call records the file's sha256, the control step at call and return, the wall-clock time and the result. `layer_from_env(...)` switches it on per the environment variable `RCB_SKILL_INLOOP_<seat>` | the sport's action layer (the low level's in-the-loop switch) |
| `skillhost.py` | the skill's host: takes a private copy of regular files only (no symlinks followed, FIFOs skipped, a size cap), file hashes, the sandbox process; in process (`SkillHost`) or over a Unix socket (`serve` / `RemoteHost`: one skill container per seat in a generated task, no network, read-only, cannot see the simulator). Standard library only; runs as a script in the skill container | `inloop.py`; the skill container of `tools/generate.py`; `tools/live.py` |
| `evaluate.py` | the post-match evaluator (runs in the evaluation container): API test, competition test, determinism check, contract check, isolation probe | `tools/skill_eval.py` |
| `runtest.py` | runs a named test function in the sport's image (`[modes] b9_test`) | `tools/check` step 6 |
| `probe/probe.py` | isolation probe: tries to read the simulator and the hidden requests, write files, reach the network; none of it may succeed | `tools/check` step 6 |
| `tests/` | unit tests on a synthetic sport (`tests/fixture`), standard library only: `python3 framework/skilleval/tests/test_skilleval.py` | PRs that change `framework/skilleval/` |

The host-side launcher is `tools/skill_eval.py` (the tool part: start the container, collect the report); `tools/check`
step 6 uses it.

## What a sport provides

```
sports/<sport>/
  sport.toml              [modes] b9_test; [modes.high] skills / contract / implementation;
                          [modes.low] implements / toolkit / tools / forbidden / evaluator / reference / boundary /
                          thresholds / deliverable / cases (fields: the docstring of framework/skilleval/declare.py); [seat.low] files
  <contract module>.py    CONTRACTS = {"<skill>": SkillContract(...)}; the high-level action schema is generated from it (single source)
  seat/toolkit.toml       the toolkit manifest (belongs to the sport, not to the robot)
  seat/lib/...            the libraries in the manifest (e.g. an IK library, a flight model)
  lowlevel/evaluator.py   evaluation hooks: skill_spec(), platform(), api_case(case, skill), optional competition_match(skill, seed)
  lowlevel/reference/     our low-level reference solution, made with the manifest's tools only (rule 4)
  lowlevel/boundary/      the boundary baseline: tools only, no skill development (rule 5, API test ≈ 0)
  lowlevel/cases/         public.jsonl (the practice set, goes into the seat); hidden.jsonl (simulator side only;
                          not distributed with this release)
  lowlevel/reference_results.json   results of the platform implementation / reference / boundary baseline (tools/skill_eval.py --record)
  [modes.low.inloop]      skill in the loop (optional; the core action no longer has to go through a skill): skills / step_every / free / noop / cpus / memory / reference_class / raw_rule
                          (framework/skilleval/declare.py); the low level of plugin.py uses inloop.layer_from_env(...); docs/DEVELOPING.md
```

## Skill in the loop (in the match)

```
seat container /app/output/skill/<skill>.py ──read-only volume──► skill container skill_<seat> (skillhost.py serve; no network, read-only root, no /srv,
                                                  child process nobody + rlimit) ──Unix socket (volume skillipc_<seat>_trusted)──►
simulator sim: InLoopLayer (RCB_SKILL_INLOOP_<seat>=unix:/skillipc/<seat>/skill.sock)
```

## Post-match evaluation (optional diagnostic)

The post-match evaluation runs only when the player left a skill file; its result is reported separately as a
diagnostic and does not enter the official score.

```
python3 tools/skill_eval.py <sport> <trial artifacts>/app/output/skill --out DIR      # one player's final implementation
python3 tools/skill_eval.py <sport> platform|reference|boundary [--record]          # reference rows
python3 tools/skill_eval.py <sport> probe                                           # isolation probe
```

The evaluation container: the sport's image (or `[modes.low] eval_image`, with `eval_pip` adding the packages the seat
promises to the skill), no network, a read-only root file system (only a small `/tmp`), limited CPU, memory and process
count, every capability dropped except the three the evaluator needs (reading the simulator directory that only its
owner may open, dropping the skill process to `nobody`), no privilege escalation. Read-only mounts: the simulator
directory (with the hidden requests) at `/srv/sim`, the skill at `/app/output/skill` (copied first, regular files only,
no symlinks followed), the toolkit at the same path as in the seat. No writable mount: the report comes back on
standard output and is written to `DIR/report.json`.

The report holds two of the three numbers (the third is the match result itself, given by the verifier as usual):

- **API test**: every hidden request (in this release: every public practice request) runs through the sport's `api_case` and is judged by the contract; reports the
  success rate, each error (mean, median, p90, max), refused commands, the skill's errors and timeouts.
- **Competition test**: the sport's `competition_match` has our fixed reference strategy call the player's
  implementation on every seed; reports the success rate and the mean score.
- Plus a determinism check (the first few requests each run twice in a fresh process; the answers must agree) and a
  contract check (`--checks`: the contract's request schema equals the high-level action's schema, except for the
  core's `entity` field, which names the robot when one seat commands several; every case's request is legal).

## How three release sports map onto this interface

| | drone | javelin (G1) | curling (G1) | hello |
|---|---|---|---|---|
| skill API | `fly(vx, vy, vz, yaw_rate, duration)`, optional `step` | `throw(speed, angle, heading)`, optional `step` | `throw(speed, angle, spin)` | `aim(x, y)` |
| contract | `skill_api.py` → `SkillContract`: the velocity at the end of the duration within 0.4 m/s + 25 % of the change asked for, the heading within 8°; no refusal, no crash | the release speed within 0.3 m/s + 3 %, angle and heading within 3°; no foul | the release speed within 0.0076 m/s, direction within 0.1031°, the release point within 54 mm; the requested spin, no delivery fault | landing point 3 cm |
| deliverable | `/app/output/skill/fly.py` | `/app/output/skill/throw.py` | `/app/output/skill/throw.py` | `/app/output/skill/aim.py` |
| evaluation hook | `api_case`: from the exact state of a reference match, `step` every 2 control steps; `competition_match`: our reference pilot's fly calls lowered by the skill, one round | the throwing kit's (`sports/_kit/throwing/lowlevel.py`): one trial from the ready stance | `api_case` one delivery without execution scatter; `competition_match`: a match against the scripted team | `api_case` one flight; `competition_match` uses `SkillLayer` |
| boundary baseline | the hover throttle, sticks centred | the right arm alone swung at full speed | the push to the requested speed, the slide pose held | aim the heading, fixed release speed |
