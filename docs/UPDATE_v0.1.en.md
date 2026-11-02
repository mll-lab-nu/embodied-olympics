# Embodied Olympics framework v0.1: update for sport owners

[中文](UPDATE_v0.1.md)

**Before you submit**: the common standards and the shared resource settings (with the 11-01 / 11-02 rules) are in [STANDARDS.en.md](STANDARDS.en.md); go through them before you submit. This document covers only how to migrate to v0.1.

## Focus of this version

- What we want most now is **the humanoid Engineer track in GPU mode with nothing given**: `[seat.low] policies = []`, one half RTX PRO 6000 per seat, and the agent trains its own controllers in the preparation time. **The Athlete track is not required in this version**: a release PR may leave it out; say so in the card's "Blockers". Every rule below that concerns only the Athlete track is marked "If the sport supports the Athlete track:".
- Sports that need no GPU (non-humanoid Engineer seats, Athlete seats) get no GPU; "GPU mode, nothing given" applies to the humanoid Engineer track only. The non-humanoid Engineer track is nothing given as well, just without a GPU.
- If a sport truly cannot meet this principle, a preset policy from the catalog (for example FALCON for G1) may be listed in `policies` as a fallback, with the reason in the release card. The goal stays one uniform principle, nothing given, and we think it is achievable.

For: the teammates who own sports, and your coding agents. This page matches main `e81daa06c` (core 0.5.10; the integration #506 merged #482, #493, #503, #502, and #517 merged the 16-vCPU seats, `min_seat_vcpu`, MIG half-card allocation #505 and the test time limits #513).

**Deadline**: Monday 10:00 CT (Beijing: Tuesday 00:00), one release PR per sport (self-reviewed; the PR names one teammate as reviewer). Cross-review during Monday daytime; at the Monday-evening meeting we discuss the reviewed sports together. In the meantime Chi meets each of you once or twice, one to one, about your sports and the problems you hit.

Section 1 lists the hard rules, each with what to do in the sport's code and how to check it; sections 2 and 3 cover L1–L3 and how each sport reached ×1; section 6 is the checklist, in order.

## 1. Hard rules (MUST)

### 1.1 Hardware and CPU budget

One match = one 48-vCPU machine (g4-standard-48, three L3 domains of 16 vCPU each). A vCPU is a hardware thread: 1 physical core = 2 vCPU. Every player seat (Athlete and Engineer) is 16 vCPU, exactly one whole L3 domain; the world 12 + the system 2 share the third domain; 16 + 16 + 12 + 2 = 46 ≤ 48. A seat never spans L3 domains. All of this is in main: 16-vCPU seats, MIG half-card allocation, seats and platform seats pinned by L3 domain (#505).

| Part | vCPU | GPU |
|---|---|---|
| Engineer seat | 16 (one L3 domain) | Humanoid formats: half an RTX PRO 6000 (MIG `2g.48gb+gfx`, 48 GB, about 1.1 × an RTX 4090); non-humanoid: none |
| If the sport supports the Athlete track: Athlete seat | 16 (one L3 domain) | none |
| Platform seat (scripted opponent) | 16, the size of a player seat | none |
| World container | 12, fixed inner split: physics + referee 2 / rendering 8 / plan workers 2 (the Engineer track has no plan workers: the 2 go to rendering) | none (camera images are drawn on the CPU) |
| System | 2 | — |

Sports that need no GPU (non-humanoid Engineer seats, Athlete seats) get no GPU; "GPU mode, nothing given" applies to the humanoid Engineer track only. The non-humanoid Engineer track is nothing given as well, just without a GPU.

The numbers live in one place each: the seats in `framework/task/defaults.toml` `[seat.cpus]` / `[seat.gpu]` (the minimum seat for outside users in `[seat.min_cpus]`), the world and the machine in `core/machine.py`.

**What to do in the code**
- Remove every `sim_cpus`, `plan_cpus` and `[pool] cpus` from `sport.toml`. The generator refuses them.
- `[platform_seat] cpus` is declared from a measurement (11-01): measure the scripted opponent's program time per step and its late replies, declare the fewest vCPUs that suffice (1 up to a player seat's size) and name the measurement in `measured`; not measured yet: leave it out (the track's seat size, 16). Example: HSL `cpus = 4`.
- Declare three minimums in `[machine]`: `min_seat_vcpu` (the fewest seat vCPU; the default comes from `[seat.min_cpus]`: Athlete 4, Engineer 8; write it only if your sport differs, optionally as a table by `"<track>"` / `"<format>.<track>"` / `default`), `min_world_vcpu` (the fewest world vCPU at which the sport runs stably) and `min_render` (the render config there, `{workers, procs, threads}`). `min_world_vcpu` is one number or a table by `"<format>"` / `"<format>.<track>"` / `default`; write `"VCPUMIN"` if not measured. These are for outside users only; official runs always use seats of 16 and a world of 12. Example: `sports/soccer_hsl/sport.toml`.

**How to check**
- `python3 tools/generate.py machine <sport>` prints each task's machine table; every task must `fit` (except the formats with more than 2 player seats, see section 5).
- `python3 tools/generate.py check` passes (no refused field).

### 1.2 Real time ×1 and the camera

- Every match runs at real time ×1, no slow-down: official formats have `slowdown = 1`.
- The camera gives one frame every control step (`camera_model = "stream"`) with latency L = 2 control steps (`latency_steps = 2`): soccer 20 ms step → 40 ms; badminton 10 ms → 20 ms.
- The render backend is fixed per official tier; today that is CPU.
- Exception (if the sport supports the Athlete track): the badminton G1 Athlete track stays at ×20 for now (the planner's long tail; it moves to ×1 once fixed), as the decision log records (decision "Athlete plan workers (generic rule) + 5 stroke-planning items": the Franka Athlete tasks go to ×1, G1 once in-rally receiving is fixed).

**How to check**: run a reference-program match with a 12-vCPU world; its `final.json` has late frames ≤ 0.05 %, world lag behind schedule p99 < 10 ms, zero late acts (`integrity.late_acts`), and a replay bit-identical to the match.

**How ×1 was made fast enough**: drawing is split over parallel CPU workers (K frames in flight / P processes per frame / LP threads per process, i.e. `RO_CAMERA_WORKERS` / `RO_CAMERA_PROCS` / `LP_NUM_THREADS`); the players' images use simplified meshes (e.g. robots at about 20 % of the faces, the Panda at 30 %) with anti-aliasing off; scripted opponents and planners moved off the world thread onto CPUs of their own; the seat's `game` command went from about 100 ms to about 13 ms per call; the world container is 12 vCPU everywhere. The measured minimum stable world of every format lies between 4 and 10 vCPU, so 12 passes all. If your sport is too slow, apply section 3 first, then report a blocker.

### 1.3 Realism

- Every humanoid (G1, H1, T1, T2) now integrates its PD damping implicitly (`body.toml [controller] pd_damping = "implicit"`, on main). Gains, controllers and reference programs tuned on the old physics must be re-checked and re-tuned where needed.
- The real limits A+B+C still apply (vendor model, rotor inertia, torque-speed curves).

**How to check**: re-run your reference programs on the new physics and confirm they behave sensibly (no falling, the core actions work); `tools/check <sport>` passes; if goldens change, re-record them and say so in the PR.

### 1.4 Scripted opponents run as player seats

A platform scripted opponent (L1–L3 and the like) is always a player seat: its own process, the same CPU budget as a player, observations late by the same L steps, commands through the same act path, taking effect at the control step after they arrive (core 0.5.6, `core/platform_seat.py`).

**What to do in the code**: implement `Match.platform_seats()`, `Match.platform_observe(side, k)` and `Sport.platform_program(side, cfg).decide(job)`, and declare `sport.toml [platform_seat]`. Then recalibrate L1–L3 under this mechanism. Reference: `core/tests/test_platform_seat.py` and its `fixture_seat`; a sport-side example is SSL #496 (pending).

**How to check**: `final.json` `integrity.platform_seat` is filled (observations, replies, dropped replies, receipt steps); the L1–L3 recalibration goes into the release card.

### 1.5 Athlete plan workers

If the sport supports the Athlete track: the Athlete track's platform planning (for example stroke planning) runs in plan workers dedicated to each seat: fixed exclusive vCPUs per seat, the same for every seat, results due within the set number of steps, recorded, and replayed from the record.

**What to do in the code** (if the sport supports the Athlete track): set `plan_workers` in `sport.toml` (0 = no planner; the Engineer track has none). Do not set `plan_cpus`.

**How to check** (if the sport supports the Athlete track): `final.json` `integrity.plan_workers`; late plans (plan_miss) are 0, or listed as a blocker.

### 1.6 Which policies the Engineer seat gets

- `[seat.low] policies = []` is the default: nothing given (this version's goal, see the top). Only if that truly cannot work, list an id from `bodies/policies.toml` explicitly as a fallback, with the reason in the release card. The generator puts only the listed policies' files into the seat, and the instruction names only the policies given.
- The G1 walkers are no longer in `body.py` (each is its own module). A sport whose world uses G1 walking / kicking skills lists those files in `[isolation] skill_code`.

**How to check**: `python3 -m bodies.policies check`; `python3 tools/generate.py check` reports no `policies` / `skills` errors.

### 1.7 Practice

- Three practice opponents: `none` (the other side is off the field) / `practice_player` (a black box in its own container, reached only through the practice service, weights isolated) / `self` (your own program).
- Always say "practice player / 练习选手"; "NPC" appears nowhere in code, docs or prompts.
- The Engineer seat holds only the files declared in `seat/toolkit.toml` (with sha256), never the platform skills' weights or code.

**How to check**: `grep -rni npc sports/<sport>` finds nothing; `python3 -m skilleval.toolkit check sports/<sport>/seat/toolkit.toml`; the generator's `weights` / `skills` checks pass.

### 1.8 Prompts

The seat instruction is generated from the TaskSpec (8 chapters: goal / rules and scoring / match flow / robots and interface / resources and practice / running programs / limits / reference), every number from the configuration. No hand-written prompt text; the Engineer instruction says only what is in the seat and how to control it.

**How to check**: `python3 tools/prompt_matrix.py <sport>` reports 0 issues.

### 1.9 Revision

Any change that alters play (physics, rules, observation, actions, timing, resources) bumps the sport revision (`sport.toml [sport] revision` = `plugin.REVISION`).

**How to check**: the PR description states the old and new revision and what changed.

### 1.10 CI

CI now runs each sport's own test files (`tools/ci/runner/sport_tests.sh`). soccer_hsl is in; other sports join once their tests are green on main.

**What to do in the code**: make all of `sports/<sport>/tests/` pass, then add the files to `FILES` in `sport_tests.sh`. Known failures go into `SKIP` with the reason.

Tests have time limits (core 0.5.8, #513): a test over its limit fails, its row carries every thread's traceback, and the next test runs. Set the limit with `sport.toml [check] test_timeout_s` or `RO_TEST_TIMEOUT_S`; otherwise the rest of the run's budget applies. Realtime sports play one seed per combination in no_draw / mirror (`[check] test_seeds` overrides).

**How to check**: `tools/ci/runner/sport_tests.sh --only <sport>` passes; `tools/check <sport>` has no test over its limit.

### 1.11 Release framework v0.1

- Four steps: design / implementation / validation / release.
- Four principles: P1 real-world grounding, P2 embodiment validity, P3 capability relevance, P4 non-degenerate competition.
- Evidence gate: E2 capability sensitivity (a controlled comparison for every primary capability), plus a human review of real-agent match videos.
- One **sport release card** per sport, five parts: what it is / which capabilities matter / evidence / blockers / human decision.

Framework page: http://host-1.example.org:8042/agent-sports-site/release/framework/
Release overview: http://host-1.example.org:8042/agent-sports-site/release/ . The cards there are drafts under review; the HSL example follows after Chi's review. Write your own card in the five parts now, without waiting for an example.

## 2. L1–L3: the scripted opponent levels

Every sport needs a fixed ladder of scripted opponents: L1 weakest, L3 strongest. The levels are weakened only in decision-making (reaction delay, decision interval, aiming tolerance, shooting distance and the like), never in physics or body limits. They are the cheapest check during development, usable before any model run.

**Use 1: calibration.** The platform reference program must beat each level at a known rate. Example: HSL after the natural-gait recalibration (decisions only): the truth reference vs L1 / L2 / L3, 40 matches each, wins 98 / 80 / 53 % (target 95 / 85 / 55 %); between the levels L2 beats L1 14/20, L3 beats L2 18/20, L3 beats L1 8/10. After implicit PD the re-check gave 95 / 82 / 52 %, within ±10 points, so no recalibration.

**Use 2: bug finding.** A broken ladder exposes timing, physics, perception or rule bugs: L3 losing to L1, references failing at ×1, timeouts, late acts, wins through a loophole. Real cases:

| Sport | What the ladder exposed |
|---|---|
| HSL | at ×1 the camera reference lost every match vs L2: the cause was the reference program itself (one thread, 120–130 ms per frame); timing and images were fine |
| Drone | at ×1 the reference flew worse than at ×10 (4/6, 5/6, 3/6, 1/6 rounds); after the two-thread reference L1 and L2 went to 12/12 on both tracks; L3 is still 4/12, 6/12 |
| Badminton G1 | at ×1 the platform's reference G1 cannot return (every point is a serve): the skill layer's planner is too slow |
| SSL | moving the scripted team to a platform seat exposed a core bug: one reply per world step held the lock and the backlog grew (fixed) |

**Use 3: recalibrate after this update.** Scripted opponents now run as player seats (section 1.4: same CPU, same latency L, same act path), which can change their strength. Example: SSL after the move: L1 10/10, L2 8–9/10, L3 2/10, strength unchanged, no recalibration.

**What each sport does:**
- Have L1–L3 (weakened only in decisions).
- Record the reference's win rate vs each level in the release card's "Evidence".
- Re-run after any change that alters play.

## 3. How ×1 was reached (per sport)

| Sport | Techniques (where in the code) | Status | Measured |
|---|---|---|---|
| Soccer HSL | every-step camera `core/stream.py FrameStream`; parallel drawing K/P/LP (`core/observe.py TilePool`, `core/workers.py`); camera-only simplified meshes, no anti-aliasing (`sport.toml [observation.camera_lod]`, `core/observe.camera_opts`); client pacing by the seat's request budget (`core/client.py _Pace`; before, a fixed 60 ms between calls); fast `game` (#471) | merged (#463, core 0.5.0–0.5.4) | at L = 2 the coach format has 0–0.05 % late frames; a duel fits 16 + 2 × 6 cores, world lag p99 2.5–3.1 ms, replays bit-identical |
| Badminton Franka / G1 | every-step camera for sports that draw their own images (core 0.5.5, `Match.camera_job`); simplified meshes + several processes per frame (`render_procs`); the scripted opponent's planner off the world thread (`sim/opp_planner.py`, D2); the world process's other threads pinned to CPUs of their own (`core/workers.pin_host_threads`); one renderer per official tier (`[observation] render_backend`, D4); vectorised trajectory check (`plugin._take_effect`); faster Athlete stroke planners (`sim/bm.py PLANNER = "x1"`; G1 `fastplan.py`) | #482 merged today; #483 / #484 / #485 / #491 / #492 pending; the G1 Athlete track stays at ×20 until in-rally receiving is fixed | one frame 88/90 → 21/23 ms (simplified meshes) → 12/13 ms (2 processes); ×1 duels world lag p99 5.1–5.5 ms, late frames ≤ 0.05 %, late acts 0; Franka Athlete planner p99 3227 → 86 ms |
| Drone | FPV drawn on the CPU from a lighter scene (`race.py CAMERA_LITE` / `camera_lite`: shadows off, tessellation numquads 2, coarse plane grids); L = 2; two-thread Engineer reference (a control thread commands every step, a camera thread decides every 0.1 s; `builtin_players.py OpenReference.play`) | #488, #499 pending | one frame p50 96–135 → 7–9 ms; 4-drone race frame p99 11 ms, no late frames at L = 2; late acts 0 in 60 events |
| Soccer SSL | the 22 robots' servo step vectorised in one call (`bodies/servo.py PlanarBase.step_many`, bit-identical); 1 kHz misc only for robots that need it (`Group.substep`); faster trajectory planning (`Plan2D`); SSL-Vision in its own process (`sim/vision.py VisionProc`); observations built once per step, outside the world lock; the scripted team as a platform seat (#496) | #490, #496 pending | world step p99: duel 12.2 → 5.3–5.9 ms, match 22.2 → 9.7 ms; with the platform seat match 9.7 → 5.8 ms; 0 late of 108 619 commands, replays bit-identical |

**Applying this to your sport**: find which kind of bottleneck you have and copy the matching row: slow images → HSL / drone; slow world step → SSL; slow planner → badminton.

**Generic recipe: measure first, then fix in this order.**
1. Measure three things: world step p99 (well below one control step); frame p99 against L × control step; in `final.json` late frames (≤ 0.05 %), late acts (0), world lag p99 (< 10 ms).
2. Slow images: simplified meshes, anti-aliasing and shadows off, coarse plane grids, PNG level 1; then tune K / P / LP.
3. Slow world step: profile first; vectorise or go scalar bit-identically; goldens unchanged.
4. Move heavy work off the world thread: perception / vision processes, scripted opponents (platform seats), plan workers; build observations once per step outside the lock; pin other threads to CPUs of their own.
5. Reference programs: separate control and camera threads; the control thread takes its state from the act reply's `now` and predicts over the latency.
6. If all that is not enough, write it into the release card's "Blockers".

## 4. Updated

| PR | What changed |
|---|---|
| #482 | core 0.5.5: sports that draw their own images also stream a camera frame every step; camera-only simplified meshes; one frame drawn in several processes |
| #493 | core 0.5.6: scripted opponents run as player seats; per-seat dedicated plan workers on the Athlete track |
| #503 | core 0.5.7: `core/machine.py` one cap (world 12); `defaults.toml [seat.gpu]` half an RTX PRO 6000, `[seat.cpus]` (Athlete 4 / Engineer 8 in the PR; the seat size is now 16, see section 1.1); `[machine] min_world_vcpu` / `min_render`; `sim_cpus` removed |
| #502 | CI runs each sport's test files; the soccer_hsl real-limits test reads `qfrc_actuator` |
| #517 | 16-vCPU seats on both tracks (one L3 domain) + `min_seat_vcpu` (`defaults.toml [seat.min_cpus]`); the badminton G1 stack and drone ×1 |
| #505 | MIG half-card allocation; seats and platform seats pinned by L3 domain |
| #513 | core 0.5.8: per-test time limits in testkit, a test over its limit fails with a traceback; tools/check leaves no container behind |
| #489 | implicit PD damping for every humanoid |
| #486 | Engineer `[seat.low] policies` list + the catalog `bodies/policies.toml` |
| #467 | G1 walkers moved out of `body.py` into their own modules, imported by name |
| #480, #497 | CI runs only what a change can affect; unit tests split into three parallel jobs |
| #461, #473 | unified seat instruction: 8 chapters, generated from the TaskSpec, prompt lint |
| #471 | the seat's `game` command: about 100 ms → about 13 ms |
| #447, #455–#460, #462 | practice player (renamed + framework mechanism + weights isolation); practice opponent `none` takes the other side off the field |
| #450–#453 | round-robin draws (no shoot-out); half-time review 600 s |

## 5. Not updated yet / open

- Formats with more than 2 player seats (drone race, racing race, the beach volleyball / soccer / HSL team formats) do not fit one 48-vCPU machine with 16-vCPU seats. This version leaves their machine open, and whether they are in is not decided; it is set once the CPU hardware is chosen. The TaskSpec marks them `fits = false`.
- Humanoid team formats with one Engineer seat per robot (soccer_hsl team-lowlevel, basketball3x3 team) have never been debugged; this version sets no machine or GPU for them. Team play uses the coach format (one seat per team) for now.
- The HSL example release card is not part of v0.1; it follows after Chi's review. Sport owners follow the five-part template now.
- The release-process docs (RELEASING / CHANGELOG / CONTRIBUTING, #501) are not merged yet.

## 6. What you do (release PR checklist, in order)

1. Merge main into your sport branch (a normal merge, no rebase).
2. Regenerate: `python3 tools/generate.py`, then `python3 tools/generate.py check`.
3. Fill `min_world_vcpu` and `min_render` in `sport.toml [machine]` (write `"VCPUMIN"` for an unmeasured world); `min_seat_vcpu` defaults to Athlete 4, Engineer 8: write it only if your sport differs.
4. Remove `sim_cpus`, `plan_cpus`, `[pool] cpus`.
5. Do the Engineer track first, with nothing given: `[seat.low] policies = []`. Humanoid formats run in GPU mode with a half card per seat (`[pool] gpus = 1`); non-humanoid formats are nothing given as well, without a GPU. Reference programs, validation and the release card follow this track first.
6. Only if that truly cannot work, list a preset policy from the catalog in `policies` (for example FALCON for G1) as a fallback, with the reason in the release card; sports using G1 skills check `[isolation] skill_code`.
7. The Athlete track is optional: if it is not supported this time, say so in the card's "Blockers".
8. Re-run the reference programs at ×1, L = 2, implicit PD; sports with scripted opponents move them to platform seats and recalibrate L1–L3, recording the reference's win rate vs each level in the card's "Evidence" (section 2); anything that alters play bumps the revision.
9. `python3 tools/prompt_matrix.py <sport>`: 0 issues.
10. Run your sport's tests: `tools/ci/runner/sport_tests.sh --only <sport>` (add the files to `FILES` first).
11. Write the sport release card as `docs/release/<sport>_zh.md` (English `docs/release/<sport>_zh.en.md` optional), in the five parts (what it is / which capabilities matter / evidence / blockers / human decision), without waiting for an example card; the cards on the release overview are drafts under review and may help: http://host-1.example.org:8042/agent-sports-site/release/ . Do not put it under `sports/<sport>/`: every file there is copied into the simulator dir and enters the task's world_plugin digest, so each card edit would change task identities.
12. PR description: one self-review checklist per step (design / implementation / validation / release), ticking section 1 rule by rule, and one named teammate as reviewer.
13. Any rule you cannot meet goes into the card's "Blockers" (reason, owner, next step). **Submit on time anyway.**

## 7. Who to ask

Chi. If a hard rule cannot be met for your sport, say so early.
