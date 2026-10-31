# Embodied Olympics framework v0.1: update for sport owners

[中文](UPDATE_v0.1.md)

For: the teammates who own sports, and your coding agents. This page matches main `2fffc1768` plus today's integration chain #482 → #493 → #503 → #502 (core 0.5.7).

**Deadline**: Monday morning, one release PR per sport (self-reviewed; the PR names one teammate as reviewer). The group meeting on Monday at 21:00 CT discusses only the "Blockers" of each sport's release card.

Section 1 lists the hard rules, each with what to do in the sport's code and how to check it; section 4 is the checklist, in order.

## 1. Hard rules (MUST)

### 1.1 Hardware and CPU budget

One match = one 48-vCPU machine (g4-standard-48). A vCPU is a hardware thread: 1 physical core = 2 vCPU.

| Part | vCPU | GPU |
|---|---|---|
| Engineer seat | 8 (provisional; 8 vs 16 under test) | Humanoid formats: half an RTX PRO 6000 (MIG `2g.48gb+gfx`, 48 GB, about 1.1 × an RTX 4090); non-humanoid: none |
| Athlete seat | 4 (provisional) | none |
| Platform seat (scripted opponent) | the size of a player seat of the same track | none |
| World container | 12, fixed inner split: physics + referee 2 / rendering 8 / plan workers 2 (the Engineer track has no plan workers: the 2 go to rendering) | none (camera images are drawn on the CPU) |
| System | 2 | — |

The numbers live in one place each: the seats in `framework/task/defaults.toml` `[seat.cpus]` / `[seat.gpu]`, the world and the machine in `core/machine.py`.

**What to do in the code**
- Remove every `sim_cpus`, `plan_cpus` and `[pool] cpus` from `sport.toml`. The generator refuses them.
- `[platform_seat] cpus` may only equal the player seat's size (leave it out for the default).
- Declare `min_world_vcpu` and `min_render` in `[machine]`: the fewest world vCPU at which the sport runs stably, and the render config there `{workers, procs, threads}`. Either one number or a table by `"<format>"` / `"<format>.<track>"` / `default`; write `"VCPUMIN"` if not measured. Both are for outside users only; official runs always use the world of 12. Example: `sports/soccer_hsl/sport.toml`.

**How to check**
- `python3 tools/generate.py machine <sport>` prints each task's machine table; every task must `fit`.
- `python3 tools/generate.py check` passes (no refused field).

### 1.2 Real time ×1 and the camera

- Every match runs at real time ×1, no slow-down: official formats have `slowdown = 1`.
- The camera gives one frame every control step (`camera_model = "stream"`) with latency L = 2 control steps (`latency_steps = 2`): soccer 20 ms step → 40 ms; badminton 10 ms → 20 ms.
- The render backend is fixed per official tier; today that is CPU.

**How to check**: run a reference-program match with a 12-vCPU world; its `final.json` has late frames ≤ 0.05 %, world lag behind schedule p99 < 10 ms, zero late acts (`integrity.late_acts`), and a replay bit-identical to the match.

**How ×1 was made fast enough**: drawing is split over parallel CPU workers (K frames in flight / P processes per frame / LP threads per process, i.e. `RO_CAMERA_WORKERS` / `RO_CAMERA_PROCS` / `LP_NUM_THREADS`); the players' images use simplified meshes (e.g. robots at about 20 % of the faces, the Panda at 30 %) with anti-aliasing off; scripted opponents and planners moved off the world thread onto CPUs of their own; the seat's `game` command went from about 100 ms to about 13 ms per call; the world container is 12 vCPU everywhere. The measured minimum stable world of every format lies between 4 and 10 vCPU, so 12 passes all. If your sport's images are too slow, apply these first, then report a blocker.

### 1.3 Realism

- Every humanoid (G1, H1, T1, T2) now integrates its PD damping implicitly (`body.toml [controller] pd_damping = "implicit"`, on main). Gains, controllers and reference programs tuned on the old physics must be re-checked and re-tuned where needed.
- The real limits A+B+C still apply (vendor model, rotor inertia, torque-speed curves).

**How to check**: re-run your reference programs on the new physics and confirm they behave sensibly (no falling, the core actions work); `tools/check <sport>` passes; if goldens change, re-record them and say so in the PR.

### 1.4 Scripted opponents run as player seats

A platform scripted opponent (L1–L3 and the like) is always a player seat: its own process, the same CPU budget as a player, observations late by the same L steps, commands through the same act path, taking effect at the control step after they arrive (core 0.5.6, `core/platform_seat.py`).

**What to do in the code**: implement `Match.platform_seats()`, `Match.platform_observe(side, k)` and `Sport.platform_program(side, cfg).decide(job)`, and declare `sport.toml [platform_seat]`. Then recalibrate L1–L3 under this mechanism. Reference: `core/tests/test_platform_seat.py` and its `fixture_seat`; a sport-side example is SSL #496 (pending).

**How to check**: `final.json` `integrity.platform_seat` is filled (observations, replies, dropped replies, receipt steps); the L1–L3 recalibration goes into the release card.

### 1.5 Athlete plan workers

The Athlete track's platform planning (for example stroke planning) runs in plan workers dedicated to each seat: fixed exclusive vCPUs per seat, the same for every seat, results due within the set number of steps, recorded, and replayed from the record.

**What to do in the code**: set `plan_workers` in `sport.toml` (0 = no planner; the Engineer track has none). Do not set `plan_cpus`.

**How to check**: `final.json` `integrity.plan_workers`; late plans (plan_miss) are 0, or listed as a blocker.

### 1.6 Which policies the Engineer seat gets

- `[seat.low] policies = []` is the default: nothing given. To give something, list its id from `bodies/policies.toml` explicitly. The generator puts only the listed policies' files into the seat, and the instruction names only the policies given.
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

**How to check**: `tools/ci/runner/sport_tests.sh --only <sport>` passes.

### 1.11 Release framework v0.1

- Four steps: design / implementation / validation / release.
- Four principles: P1 real-world grounding, P2 embodiment validity, P3 capability relevance, P4 non-degenerate competition.
- Evidence gate: E2 capability sensitivity (a controlled comparison for every primary capability), plus a human review of real-agent match videos.
- One **sport release card** per sport, five parts: what it is / which capabilities matter / evidence / blockers / human decision.

Framework page: http://host-1.example.org:8042/agent-sports-site/release/framework/
Release overview: http://host-1.example.org:8042/agent-sports-site/release/ . The cards there are drafts under review; the HSL example follows after Chi's review. Write your own card in the five parts now, without waiting for an example.

## 2. Updated

| PR | What changed |
|---|---|
| #482 | core 0.5.5: sports that draw their own images also stream a camera frame every step; camera-only simplified meshes; one frame drawn in several processes |
| #493 | core 0.5.6: scripted opponents run as player seats; per-seat dedicated plan workers on the Athlete track |
| #503 | core 0.5.7: `core/machine.py` one cap (world 12); `defaults.toml [seat.gpu]` half an RTX PRO 6000, `[seat.cpus]` Athlete 4 / Engineer 8; `[machine] min_world_vcpu` / `min_render`; `sim_cpus` removed |
| #502 | CI runs each sport's test files; the soccer_hsl real-limits test reads `qfrc_actuator` |
| #489 | implicit PD damping for every humanoid |
| #486 | Engineer `[seat.low] policies` list + the catalog `bodies/policies.toml` |
| #467 | G1 walkers moved out of `body.py` into their own modules, imported by name |
| #480, #497 | CI runs only what a change can affect; unit tests split into three parallel jobs |
| #461, #473 | unified seat instruction: 8 chapters, generated from the TaskSpec, prompt lint |
| #471 | the seat's `game` command: about 100 ms → about 13 ms |
| #447, #455–#460, #462 | practice player (renamed + framework mechanism + weights isolation); practice opponent `none` takes the other side off the field |
| #450–#453 | round-robin draws (no shoot-out); half-time review 600 s |

## 3. Not updated yet / open

- Seat vCPUs: Engineer 8 or 16 (Athlete 4 or 8) is under test; build for 8 / 4 for now. The worst case 16 + 16 + 12 + 2 = 46 still fits one machine.
- The MIG allocator (handing half cards to seats): a follow-up PR.
- Humanoid team formats with one Engineer seat per robot (soccer_hsl team-lowlevel, basketball3x3 team) have never been debugged; this version sets no machine or GPU for them, and 6 × 8 + 12 + 2 = 62 does not fit 48. Team play uses the coach format (one seat per team) for now.
- The HSL example release card is not part of v0.1; it follows after Chi's review. Sport owners follow the five-part template now.
- The release-process docs (RELEASING / CHANGELOG / CONTRIBUTING, #501) are not merged yet.

## 4. What you do (release PR checklist, in order)

1. Merge main into your sport branch (a normal merge, no rebase).
2. Regenerate: `python3 tools/generate.py`, then `python3 tools/generate.py check`.
3. Fill `min_world_vcpu` and `min_render` in `sport.toml [machine]`; write `"VCPUMIN"` if not measured.
4. Remove `sim_cpus`, `plan_cpus`, `[pool] cpus`.
5. Set `[seat.low] policies` (default `[]`); sports using G1 skills check `[isolation] skill_code`.
6. Re-run the reference programs at ×1, L = 2, implicit PD; sports with scripted opponents move them to platform seats and recalibrate L1–L3; anything that alters play bumps the revision.
7. `python3 tools/prompt_matrix.py <sport>`: 0 issues.
8. Run your sport's tests: `tools/ci/runner/sport_tests.sh --only <sport>` (add the files to `FILES` first).
9. Write the sport release card as `docs/release/<sport>_zh.md` (English `docs/release/<sport>_zh.en.md` optional), in the five parts (what it is / which capabilities matter / evidence / blockers / human decision), without waiting for an example card; the cards on the release overview are drafts under review and may help: http://host-1.example.org:8042/agent-sports-site/release/ . Do not put it under `sports/<sport>/`: every file there is copied into the simulator dir and enters the task's world_plugin digest, so each card edit would change task identities.
10. PR description: one self-review checklist per step (design / implementation / validation / release), ticking section 1 rule by rule, and one named teammate as reviewer.
11. Any rule you cannot meet goes into the card's "Blockers" (reason, owner, next step). **Submit on time anyway.**

## 5. Who to ask

Chi. If a hard rule cannot be met for your sport, say so early.
