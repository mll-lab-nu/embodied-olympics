# Before you submit: the Embodied Olympics common standards

[中文](STANDARDS_zh.md)

**Readers**: sport owners and your coding agents. Before you open a release PR, go through this document item by item
and give the evidence for each item in the PR description.

**This document is the authoritative version of the common standards** (14 standards in five categories A-E, plus the
resource settings every sport shares). The standards pages on the site
(http://host-1.example.org:8042/agent-sports-site/review/) explain the background; where the two differ,
this document holds. It does not repeat these two documents, it links to them:

- Framework v0.1 migration steps and the release PR checklist: [UPDATE_v0.1.en.md](UPDATE_v0.1.en.md) (section 1 hard
  rules, section 6 checklist).
- How to add a sport, the two modes, a robot, an opponent: [CONTRIBUTING.md](../CONTRIBUTING.md).

Each standard states three things: the **rule**, **how to check** (command, evidence, who looks) and the **basis**
(report links). Items marked **[11-02]** were decided on 11-01 / 11-02. The items of the [copy-this checklist](#howto)
have three more parts: **do** (what to implement), **check** (the commands that verify it) and **example** (our code
and PRs that already do it); copy the example's code into your sport.

## 0. One-page checklist

| Category | In one line | Main checks |
|---|---|---|
| [R Resources](#res) | one set of numbers for seats, world, platform seat, practice player, GPU, memory and pids limits; a sport declares only a few measured values | `python3 tools/generate.py machine <sport>`, `python3 tools/generate.py check` |
| [A Competition & evaluation](#a) | rules close to the rulebook; strong reference and opponents; controlled evidence per capability; fixed review windows; hidden seeds for claims | release card sections 2-4, `tools/check <sport>` |
| [B Simulation realism](#b) | real data A+B+C; real-time sports always at real time x1 (hard), camera L = 2; time statements match reality | `tools/prompt_smoke.py`, a full x1 match's `final.json` |
| [C Interface & resources](#c) | one rule for track conditions; prompts generated from config; the practice player is our strongest program | `tools/prompt_matrix.py`, `tools/practice_check.py` |
| [D Fairness & integrity](#d) | the seat gets no truth, opponent internals or seeds; a leak test on every endpoint | leak tests, `tools/ci/check-hidden-seeds.sh` |
| [E Verification & operations](#e) | hunt exploits yourself before model runs; goldens, CI, replay memory; per-seat usage recorded | `tools/check <sport>`, `tools/ci/runner/sport_tests.sh --only <sport>` |
| [P Submission process](#p) | one PR per feature, draft `[skip ci]`, one CI per batch; no site names in code; keep raw data | `RO_PR_BASE=origin/main tools/ci/check-pr-scope.sh` |

Host Python must be >= 3.11 (the tools use `tomllib`).

<a id="howto"></a>
### Copy-this checklist

Each item's do and example parts are in the standard (follow the ID). Run the commands at the code repo's root, with
`<sport>` the sport id and `<task>` the task directory's name.

| ID | Item | Check |
|---|---|---|
| [A4-unit](#a4-unit) | Match unit | `unit_noun` prints the unit (not `None`); `grep -l "After every scoring unit" tasks/<sport>-*/instruction.md` prints nothing |
| [A4-persist](#a4-persist) | Persistent Engineer task | `python3 tools/generate.py check <sport>`; the lock `provenance.gaps` of every `tasks/<sport>-*-persistent-*` is `[]`; `python3 -m pytest sports/<sport>/tests/test_series_stats.py` |
| [C3-strong](#c3-strong) | Strongest practice player | `[devworld.practice_player] strength` gives multi-seed measurements; `python3 tools/practice_check.py tasks/<task> practice_player` exits 0 |
| [C3-rt](#c3-rt) | Realtime practice (after #644 merges) | `python3 tools/practice_check.py tasks/<task> --realtime practice_player 1 --seconds 120`, then `self` and `none` |
| [C4-kit](#c4-kit) | Seat kits: environments and libraries only | `PYTHONPATH=framework python3 -m skilleval.toolkit check sports/<sport>/seat/toolkit.toml`; `grep -rniE "WalkTask\|bodies\.gpu\.rl\|\bppo\b\|reward\|curricul\|self.?play" sports/<sport>/seat/` |
| [C4-twin](#c4-twin) | GPU training twin = the match | `python3 -m pytest sports/<sport>/tests -k "are_the_match or between_worlds"` |
| [D1-feed](#d1-feed) | Persistent feed between matches (after #650 merges) | `python3 -m pytest framework/run/tests/test_series_feed.py sports/<sport>/tests` |

<a id="res"></a>
## R. Shared resource settings (every sport)

### R.1 The match machine

**[11-02] A match must run on one 48-vCPU machine (a hard requirement)** (3 L3 cache domains of 16 vCPU; formats with more than 2 player seats use a 96-vCPU machine, see the exception below). The table gives the default split; if x1 cannot be reached with it, the parts' CPU counts can be adjusted (e.g. a few more for the world, fewer for the platform seat), but the total must still fit this 48-vCPU machine. Bring the measurements and discuss it with us first; the platform makes the change. 1 vCPU = one hardware thread (with SMT one physical
core = 2 vCPU).

| Part | vCPU | Memory | pids limit | GPU | Set in | Can a sport change it? |
|---|---|---|---|---|---|---|
| Player seat (both tracks) | 16 = one whole L3 domain, a seat never spans domains; all of a seat's containers (player, practice service, skill) share this one cpuset | see R.2 | see R.2 | see R.3 | `framework/task/defaults.toml [seat.cpus]` | no; the generator refuses `[pool] cpus` |
| World container | 12, fixed inner split: physics+referee 2 / rendering 8 / plan workers 2 (Athlete track: 1 exclusive per seat; without a planner the 2 go to rendering) | 8g | 256 | none (camera images rendered on CPU) | `core/machine.py` (`WORLD_VCPU`, `WORLD_SPLIT`); memory and pids in the sim service of `tools/generate.py` | no; `sim_cpus`, `plan_cpus` refused |
| Platform seat (a scripted opponent's program) | default = the track's seat size, 16; a measured sport declares its value | inside the world container | inside the world container | none | `core/platform_seat.py TRACK_CPUS`; `sport.toml [platform_seat] cpus` + `measured`, `level_cpus` | yes, only from measurements (R.5) |
| Practice player container (one per seat) | default 1; with `cpuset = "seat"` pinned onto the seat's own vCPUs | default 1g | default 64 | none | `sport.toml [devworld.practice_player] resources` | yes, in `resources` |
| System | 2 | - | - | - | `core/machine.py SYSTEM_VCPU` | no |

- A duel (two player seats): 16 + 16 + 12 + 2 = 46 <= 48. One player seat against a platform opponent: 16 + platform
  seat + 12 + 2.
- **Exception (Chi 11-02: formats with more than 2 player seats use one 96-vCPU machine)**: the c4d-highcpu-96 class
  (6 L3 domains of 16 vCPU). Every seat keeps its 16 vCPU (one whole L3 domain) and the world its 12; e.g. the drone
  heat 3 x 16 + 12 + 2 + 3 = 65 and the final 4 x 16 + 12 + 2 + 4 = 82, both <= 96. The TaskSpec's `machine` says
  `machine_vcpu = 96`, `machine_class = "c4d-highcpu-96"` and `fits` against 96 (set in `framework/task/defaults.toml
  [machine.multi]`). Such a task's compose has no default cpusets; `tools/pool_alloc.py` places the seats on the host's
  L3 domains. Duels and single-seat formats keep the 48-vCPU machine. Engineer team formats with one seat per robot
  still have no machine (Chi 10-31); a format that does not fit 96 either (e.g. 6 seats, 110) is marked `fits = false`.
- Minimums for outside users only (never the official setting): the minimum stable seat `[seat.min_cpus]` Athlete 4 /
  Engineer 8 (a sport that differs writes `sport.toml [machine] min_seat_vcpu`); the minimum stable world
  `[machine] min_world_vcpu` and its render config `min_render` (VCPUMIN measurement; `"VCPUMIN"` when not measured).

### R.2 Containers in a seat: memory and pids

| Seat | Memory | pids | Set in |
|---|---|---|---|
| Engineer seat | one 32g pool, split per container: practice service 4g, skill 2g, the rest to the player | player 8192 / practice service 256 / skill 64 | `defaults.toml [seat.memory]`, `[seat.pids]`; a sport's `[pool]` may raise, never lower them |
| Athlete seat | with a sport `[pool]`: default 16g (e.g. HSL 8g); without: the player container's own 4g | with `[pool]`: player 512 (e.g. HSL 1024); without: 128 | `sport.toml [pool]`, `[[tasks]] pool` |
| Disk | 40GiB (not enforced today) | - | `defaults.toml [seat] disk` |
| Persistent snapshot | soft cap 20 GB, `game status` warns at 80 % | - | `defaults.toml [series]` |
| Network | package installs during preparation (egress); during play only the world and the model gateway | - | TaskSpec `seat_resources.network` |

Every container has `memswap_limit` = `mem_limit` (no swap).

### R.3 GPU

- **[11-02] GPUs are not limited to humanoids: any sport may have a GPU tier, decided by evidence**: build it on CPU first;
  then try a GPU; a GPU tier is set (and written on the release card) only if GPU training brings a match benefit in the
  same preparation time (controlled evidence). The humanoid / legged Engineer track gets a GPU by default today.
- **GPU class**: per seat half an NVIDIA RTX PRO 6000 Blackwell, one MIG
  `2g.48gb+gfx` instance, 48 GB, about 1.1 x an RTX 4090. The task says `[pool] gpus = 1` (or
  `[[tasks]] pool = { gpus = 1 }`); the TaskSpec writes `gpu_class = "rtxpro6000/mig-2g.48gb+gfx"` and `gpu_slice`.
  A whole card or another slice is not this class. The class is in `defaults.toml [seat.gpu]`.
- **[11-02] A GPU tier needs evidence**: with the same preparation time, GPU training must bring a match gain. SSL
  measured no gain from budget-matched GPU training against L2 / L3 and the champion Sumatra, so no GPU tier is
  recommended there ([sslgpu](http://host-1.example.org:8042/read/?doc=sslgpu)).
- The world container uses no GPU: camera images are rendered on CPU, one fixed way per official configuration.

### R.4 Where the CPUs are pinned

- Layout in `framework/task/defaults.toml [machine.layout]`: the system on core 0 (`"0,24"`), the world on cores 1-6
  of domain 0 (`"1-6,25-30"`), every player seat and the platform seat one whole domain each (`"8-15,32-39"`,
  `"16-23,40-47"`, in the order seat A, B, ..., platform seat).
- On another host `tools/pool_alloc.py` reads the L3 domains from sysfs and places the same layout. Run-time variables:
  `RCB_POOL_CPUS_<SEAT>` (seats), `RCB_SIM_CPUS` (world), `RO_PLATFORM_CPUS` (platform seat, `last:N` of the world
  container).
- When the platform seat's pinned CPUs are fewer than its declared `cpus`, a real-time match refuses to start (core
  0.5.13); `RO_PLATFORM_UNDERSIZE=allow` only for measurements.

### R.5 How to measure and declare

| What | How to measure | Where |
|---|---|---|
| Platform seat vCPU **[11-01 / 11-02]** | pin the opponent program to 1 / 2 / 4 / 8 / 16 vCPU, a few matches each (several seeds); look at per-step time, late replies and scores; take the smallest size where nothing changes, add a margin at a knee | `[platform_seat] cpus = N` + `measured = "report id: one-line evidence"` (1 to the seat size, checked by the generator); a level that needs another size: `level_cpus = { "4" = 8 }` |
| Minimum stable world | VCPUMIN: at x1, L = 2, lower the world vCPU to the fewest that still pass the x1 gate, with its render config | `[machine] min_world_vcpu`, `min_render = {workers, procs, threads}` |
| Request size limit **[11-02]** | default 64 KiB; for more, measure two things: the x1 latency with the largest request, and the post-match replay memory of the longest match | `[limits] request_max_kib = N` + `measured = "report id: one-line evidence"` (a whole number from 64 to 1024, checked by the generator and `tools/check`; the match and practice services both take requests up to it, `game spec` states it in `request_limits.body_max_kib`; core 0.5.20) |
| Practice player container | measure its program (single-threaded = 1) | `[devworld.practice_player] resources = { cpus, memory, pids, cpuset? }` |
| Limits of a heavy sport in local checks | peak of the largest check stage | `[check] pids_limit`, `memory` (read by `tools/docker_limits.py`) |

Platform seats today: soccer_hsl 4, soccer_ssl 2 (L4 Sumatra 8), badminton_g1 2, drone 2; the measured suggestions for
teammates' sports are in the [platseat report](http://host-1.example.org:8042/read/?f=screening/platseat_1101_zh.md)
(tabletennis_g1 6, single-thread planners 2, light opponents 1). A sport whose opponent still runs in the world thread
moves it into its own process first; until then `cpus` only adds CPUs to the world.

Check: `python3 tools/generate.py machine <sport>` prints each task's machine table (seats, world, platform seat,
practice players, total, `fits`); regenerate after a change (`python3 tools/generate.py <sport>`) and pass
`python3 tools/generate.py check`.

A practice player with `cpuset = "seat"` (pinned onto its seat's vCPUs) adds no vCPU in the machine table
(`practice_players.vcpu_each = 0`; its `cpus` is only a cap inside the seat's 16); an unpinned one still counts its
`cpus`. SSL duel: 16 + 16 + 12 + 2 = 46, `fits = yes`.

### R.6 Containers on your host, in tests and on clusters

- **Every `docker run` carries `--pids-limit` and `--memory`** (one fork loop once froze a whole shared machine). The
  tools use `tools/docker_limits.py`: default `--pids-limit 1024 --memory 16g`; a sport's `sport.toml [check]
  pids_limit` / `memory` overrides; the operator overrides with `RO_DOCKER_PIDS_LIMIT` / `RO_DOCKER_MEMORY`. Fork,
  stress and isolation tests run only in limited containers.
- Bulk experiments, golden re-recording and rendering run on clusters or dedicated hosts, never on the CI hosts.

### R.7 Usage to report per seat [11-02]

For every model match and every seat record: preparation used (wall clock and share of the limit), GPU-busy minutes
and peak GPU memory, what was trained, program restarts, review actions, input / output / cached tokens, subscription
quota. It goes into the release card's "model experiments" section (appended per round, with charts). See [E2](#e2).

<a id="a"></a>
## A. Competition & evaluation

<a id="a1"></a>
### A1 Match and competition rules

**Rule**
1. A match's rules (Part A) belong to the sport; a competition's scoring, ranking, tie-breaks and continuity (Part B)
   belong to the competition.
2. Rules follow the real rulebook (`sport.toml [rulebook]`); every deviation has an id, a reason and whether it affects
   the result (`[[deviations]]`).
3. A round-robin draw in regular time is a draw; play-offs and Arena must produce a winner. The tie-break order is
   frozen before the season.
4. **[11-02] A rule fix is the smallest change closest to the rulebook.** E.g. an HSL robot removed while fallen lies
   on its back at the touchline and returns once it stands; a pushed-over call needs >= 60 N s of contact within
   0.5 s ([hslfix](http://host-1.example.org:8042/read/?doc=hslfix)); the G1 receiver may choose its stance
   inside its service court, as BWF allows ([g1reach](http://host-1.example.org:8042/read/?doc=g1reach)).
5. **[11-02] Measure the physical upper bound before changing a rule**, to know whether the problem is capability or
   setup. E.g. nearly every legal G1 serve is physically returnable, so serve dominance is mainly the reference's
   capability gap and the serve rule stays ([g1reach](http://host-1.example.org:8042/read/?doc=g1reach)).
6. **[11-02] Where real match data exist, compare outcome statistics with them.** E.g. SSL goals within 10 s after a
   free kick against 78 real Division A 2023-26 logs
   ([sslsetpiece](http://host-1.example.org:8042/read/?doc=sslsetpiece)).
7. **[11-02] A contact that cannot happen physically is a fault or a call**, written into the rules (e.g. a shuttle
   passing through a G1 body becomes a body-touch call,
   [vidreview](http://host-1.example.org:8042/read/?doc=vidreview)).

**Check**: each deviation has a test or a replay clip; draws, penalties and the half-time window checked in CPU smoke
matches; standings recomputed from stored replays, bit-identical; the card's "rules and deviations" agrees with
`game rules`.

<a id="a2"></a>
### A2 Opponents

**Rule**
1. Platform opponents run as player seats: own process and CPUs, observation L steps late, commands in effect at
   r + L (`core/platform_seat.py`, steps in [UPDATE_v0.1 §1.4](UPDATE_v0.1.en.md)). Information asymmetry is allowed
   when declared in `[[asymmetry]]`.
2. Every sport has L1-L3 scripted opponents, weakened only in decisions; **[11-02] strength strictly increases,
   L1 < L2 < L3**, and when a recognised champion program exists it is the top level (SSL: TIGERs Sumatra as L4).
3. **[11-02] The reference must beat naive baselines** (e.g. SSL's shoot-on-sight) and is measured against the
   strongest opponent: against the champion Sumatra the naive baseline no longer beats the SSL reference
   ([sslref](http://host-1.example.org:8042/read/?doc=sslref)).
4. **[11-02] Strengthen a weak opponent before measuring with it.** Weak opponents hide capability effects (A3).
5. Difficulty target: the strongest model wins at most 50 % against the reference opponent.
6. The platform seat's CPUs are declared from measurements ([R.5](#res)).

**Check**: a table of the reference's win rate against every level and the naive baselines (several seeds per cell,
with intervals) on the release card; `final.json integrity.platform_seat` present; re-calibrate after any
match-changing change.

<a id="a3"></a>
### A3 Task necessity and capability evidence

**Rule**
1. Every capability in the card's capability contract has a role (primary / secondary / candidate / not tested);
   "verified" needs evidence.
2. Release gate E2: every primary capability has at least one controlled comparison (ablation); evidence carries
   `supports: yes | no | pending` and only `yes` with `current` (or `compatible` with `compatible_check`) counts.
3. **[11-02] Measure against strong opponents.** Weak opponents hide effects: the SSL ablations now run against the
   champion Sumatra; G1 C5 was re-run against the strengthened reference
   ([sslref](http://host-1.example.org:8042/read/?doc=sslref),
   [g1fix](http://host-1.example.org:8042/read/?doc=g1fix)).
4. **[11-02] Enough paired seeds to see the effect**: size the seed count to the effect, more seeds for small effects (e.g. SSL C4 used 80; not a fixed number), with intervals; an
   effect that does not robustly clear significance stays `pending`.
5. **[11-02] Clean comparisons**: switch off one mechanism at a time, nothing else changes (e.g.
   [droneabl](http://host-1.example.org:8042/read/?doc=droneabl)).

**Check**: evidence rows per primary capability in card section 2; the site repo's card check (at freeze every primary
capability needs at least one supporting statement).

<a id="a4"></a>
### A4 Agent autonomy and improvement

**Rule**
1. Four phases stated: prepare -> run -> review -> improve; programs may be replaced during the match; editing files
   does not change the running program.
2. **[11-02] Review windows follow the task configuration and are not changed because of exploits** (in-match
   self-improvement is a design goal).
3. **[11-02] A player cannot create extra review windows**, e.g. by forcing dropped balls or stoppages to buy review
   time. HSL gives no review after a dropped ball
   ([hslfix](http://host-1.example.org:8042/read/?doc=hslfix)). The exploit hunt ([E1](#e1)) tries this
   explicitly.
4. Every program update and controller snapshot is recorded (`controllers/<seat>/snap_NNN.json`, weights included);
   **[11-02]** snapshots let you evaluate the program's strength after each review, separating starting strength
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
- **Example**: #630: badminton_g1 `match` ends with "after each point the world freezes for the players' reviews";
  soccer_hsl and soccer_ssl `stoppages` say "the world freezes after each goal"; drone `real_time` says "after each
  round or heat the world freezes". The code that reads the unit: `framework/task/rules.py` `unit_noun`.

<a id="a4-persist"></a>
**Copy this, A4-persist: the Persistent Engineer task**
- **Do**:
  1. Add a `[[tasks]]` for the Engineer task in `sport.toml`: `id` ending in `-persistent-standard`,
     `continuity = "persistent"`, format, track, action level and preparation time as in the fresh task.
  2. A solo series ranks by the mean of its rounds by default (`mean_round@1`: the mean of the N rounds, a round
     without a valid result counting 0, ties by the best round, then lots; Chi 11-04). The older rules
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
  - Solo series: the drone time trial #626 (`drone-racing-wallclock-program-lowlevel-persistent-standard`,
    `sports/drone/series_stats.py`); stuntcar #627 (`sports/stuntcar/series_stats.py`), with `series_rule` added
    by #646 (framework) and #648 (stuntcar), now `mean_round@1`.
  - Duels: badminton_g1 #597 (`badminton_g1-duel-program-lowlevel-persistent-standard`,
    `sports/badminton_g1/series_stats.py`); flag football #625 (`sports/flagfootball/series_stats.py`, on branch
    `sport/football`, reaches main with #594, **pending**).

<a id="a5"></a>
### A5 Evaluation protocol and validity

**Rule**
1. Competition results come from the competition rules; claims about capability, improvement or generalisation need
   experiments under comparable conditions (seeds, side swaps, controls, intervals).
2. **[11-02] Official matches and model experiments always use hidden seeds.** E.g. the drone's dev seed 1 course can
   be computed from the public `race.py`.
3. **[11-02] Every model match is rendered and watched**: deterministic replay (hash match) -> CPU render -> a 2-4 min
   highlight reel + key clips; before cross review, a first pass on q1 (legal, sensible core interaction), q2 (did
   the target capabilities get a chance to matter), q3 (any degenerate mechanism that breaks the measurement)
   ([vidreview](http://host-1.example.org:8042/read/?doc=vidreview)).
4. **[11-02] The release card has a "model experiments" section**: per round GPU use and windows, preparation used,
   what was trained, program restarts, review actions, tokens, with charts, appended per round
   ([trainlog](http://host-1.example.org:8042/read/?doc=trainlog)).

**Check**: TaskSpec `seeds` and `[official.hidden_seeds]` (`tools/ci/check-hidden-seeds.sh`); videos, highlights and
q1-q3 in card section 4; the model experiments section has this round's data.

<a id="b"></a>
## B. Simulation realism

<a id="b1"></a>
### B1 Physical realism A+B+C

**Rule**: A bodies from vendor data; B actuation: the platform's PD, players may send any non-negative kp / kd and
feed-forward torque, only torque is limited, humanoid PD damping integrated implicitly; C objects and contact
calibrated on real data, actions with real scatter carry seeded execution error. What is not modelled (heating, bus
power, back-EMF, custom curves) is listed. [11-02] Rule and physics changes follow measurements: the physical upper
bound first ([A1](#a1) item 5), outcome statistics against real data where they exist ([A1](#a1) item 6).

**Check**: `body.toml`, `sport.toml [sport] physics`, `[[deviations]]`; comparisons with real robots (get-up time,
kick speed, gait); equipment sports: >= 90 % of balls returnable.

<a id="b2"></a>
### B2 Time and latency

**Rule**
1. **[11-02] Every real-time sport plays in real time (x1, a hard requirement)**: one second of game time is one second of wall time and the world never waits for the player's program; a format that cannot run at x1 is not released for now. If it truly cannot, bring the measurements and discuss it with us. One camera frame per control
   step, latency L = 2 steps; commands in effect at r + L; the world does not wait.
2. **[11-02] What the seat is told about time must be true.** `game time` gives the current phase and the time left in
   one line (core 0.5.14); the real-time `game status` carries `deadlines` (`prepare_left_s`, `review_left_s`,
   `match_left_s`, `wall_cap_left_s`, core 0.5.13). On 11-01 a model could not find the time left and started the
   match after 331 s of its 1800 s preparation
   ([dronescore](http://host-1.example.org:8042/read/?doc=dronescore)).
3. The expected match length is declared in `typical_sim_s` so the prompt can state it.

**Check**: `python3 tools/prompt_smoke.py tasks/<task> OUT --competition championship|arena|board` checks the
prompt's statements one by one (time included); a full x1 match's `final.json`: late frames <= 0.05 %, world lag p99
< 10 ms, `integrity.late_acts` = 0, replay bit-identical.

<a id="c"></a>
## C. Agent interface & resources

<a id="c1"></a>
### C1 Track conditions

| Track | Gets | GPU | Preparation |
|---|---|---|---|
| Athlete | vendor walking interface and platform skills | none | about 30 min |
| Engineer (non-legged) | nothing (`[seat.low] policies = []`) | none by default; a GPU tier with evidence ([R.3](#res)) | 30-60 min |
| Engineer (humanoid / legged) | nothing; gets up by itself after a fall | half an RTX PRO 6000 ([R.3](#res)) | 2 h |

- Only when "nothing" is impossible does a sport list one fallback policy from `bodies/policies.toml`, with the reason
  on the release card ([UPDATE_v0.1 §1.6](UPDATE_v0.1.en.md)).
- **[11-02] Preparation time is set by a ladder experiment** (e.g. humanoid 1 / 2 / 4 h, others 30 / 60 min), reporting
  how much of the preparation each cell actually used
  ([trainlog](http://host-1.example.org:8042/read/?doc=trainlog)). Ladder task variants live on experiment
  branches only, never in a release.

**Check**: TaskSpec `track`, `seat_resources`, `timing.prepare_s`; the Engineer seat holds only what its toolkit
declares (the generator's `weights` / `skills` / `policies` checks).

<a id="c2"></a>
### C2 Seat prompt

**Rule**: prompt = task template + competition brief + match facts, 8 chapters, every number read from configuration,
no sentence written for one sport ([UPDATE_v0.1 §1.8](UPDATE_v0.1.en.md)). Say "practice player", never NPC. [11-02]
A sport whose practice world takes `set` gets a short-scene line (generated from `[devworld] set_scene`, see
[C3](#c3)); time statements are true ([B2](#b2)).

**Check**: `python3 tools/prompt_matrix.py --out DIR` reports 0 problems. **[11-02] CI does not run `prompt_matrix`**:
run it yourself on your branch and on the integration branch and put the result in the PR description.

<a id="c3"></a>
### C3 Practice environment and practice player

**Rule**
1. Three practice opponents: `none` / `practice_player` / `self`; the practice world has the match's physics; state
   whether it resets, whether it gives truth and when it is available.
2. **[11-02] The practice player is our strongest program** (the agent learns from it; both seats of a duel get the
   same practice player, so a strong one is fair). Measure how far the current practice player is from our strongest
   program first, then replace it ([practicemax](http://host-1.example.org:8042/read/?doc=practicemax);
   SSL uses the champion Sumatra, [practicessl](http://host-1.example.org:8042/read/?doc=practicessl)).
3. The practice player is a black box: its own container, reached only through the practice service, never an
   official opponent, no official files (`official = false`). **[11-02] It may read its own side's truth** when
   declared in `[devworld.practice_player] truth_state = true` and in its note; the seat's own observation never
   carries truth and its files never enter the seat.
4. **[11-02] Practice must let the seat drill the match's hard parts**: e.g. the badminton practice world alternates
   the first server by seed so the seat can practise receiving (G1 used to let the seat always serve and the match
   became a serve contest, [g1why](http://host-1.example.org:8042/read/?doc=g1why),
   [g1fix](http://host-1.example.org:8042/read/?doc=g1fix)).
5. **[11-02] Scene setting**: the practice world can set up short scenes with `set` (`[devworld] set` documents the
   arguments, `set_scene` says what it places; the plugin implements `practice_set` / `practice_scene`), so a seat need
   not play whole matches.
6. **[11-02] Weaker modes stay as options** (e.g. HSL `strong` / `loco` / `camera`, drone `strong` / `fair` /
   `moderate`, strongest by default).
7. The wall time of one practice game must fit the preparation time (one SSL game against Sumatra takes about 20 min,
   so 1 h of preparation allows about 3); state it on the card.

8. **[after #644 merges] A real-time sport's practice world can practise against the practice player and against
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
  - soccer_hsl (#562): vs L3 10/10 and 8/10, vs L4 5/10 and 4/10, vs the Engineer camera reference 10/10 (36:0); the
    old practice player 0/10 vs L3 ([practicemax](http://host-1.example.org:8042/read/?doc=practicemax)).
  - drone (#562): alone it finishes 30/30, 30/30, 25/30 rounds at L1-L3 (the old one 3/30, 2/30, 0/30); in duels it
    beats the camera + IMU reference 7/10.
  - soccer_ssl: the champion Sumatra, vs L3 8-4-4 (24:11), vs the reference 20-0-0 (97:0)
    ([practicessl](http://host-1.example.org:8042/read/?doc=practicessl)).
  - How to write it: `[devworld.practice_player] strength` in `sports/soccer_ssl/sport.toml`, `sports/drone/sport.toml`.

<a id="c3-rt"></a>
**Copy this, C3-rt: realtime practice against the practice player and self (after #644 merges)**
- **Do**:
  1. After #644 merges, rebase on main and regenerate the tasks.
  2. A practice player that reads no images gets `realtime_images = false` in `[devworld.practice_player]` (or its
     variant): the realtime practice world draws no frames for it and it gets the state only. If one of its modes
     reads images, add `realtime_images_scene = { practice_player = ["<mode>"] }`.
  3. Practising against itself with cameras, both sides observe and the practice container's memory grows. Give
     practice its measured share of the seat pool: `pool = { memory = "...", gpus = ..., split = { practice = "..." } }`;
     the player's share stays as before.
- **Check**:
  ```
  python3 tools/practice_check.py tasks/<task> --realtime practice_player 1 --seconds 120
  python3 tools/practice_check.py tasks/<task> --realtime self 1 --seconds 120
  python3 tools/practice_check.py tasks/<task> --realtime none 1 --seconds 120
  ```
  All three exit 0; pace >= 0.98; the practice player has 0 faults and does act; peak memory fits the practice share.
- **Example**: #644: `core/practice.py` `RTPracticePlayer`, `core/realtime.py` `Lane` (an action layer per seat level);
  `realtime_images = false` in badminton_g1 and soccer_hsl, soccer_hsl
  `realtime_images_scene = { practice_player = ["camera"] }`; the soccer_hsl Engineer seat
  `pool = { memory = "36g", gpus = 1, split = { practice = "12g" } }`.

<a id="c4"></a>
### C4 Compute and training resources

All values and fields: [R. Shared resource settings](#res). A seat with a GPU has a pinned training environment
(/opt/train), the robot's GPU twin and a parity test ([gpu_training_kit.md](gpu_training_kit.md)).

**[11-03] Seat kits give environments and general libraries only** (Chi): environments (the twin, its observation /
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
- **Example**: #609: `bodies/gpu/rl.py` without WalkTask and the PPO script; in
  `sports/badminton_g1/seat/toolkit.toml` and `sports/soccer_hsl/seat/toolkit.toml`, `TwinEnv(twin)` is an rsl_rl
  VecEnv whose observations, rewards, terminations and resets are the caller's. #620: ssltwin without the PPO example,
  the trained-policy runner and the drill preset.

**[11-03] Twin support principle** (Chi): the training twin contains everything that physically exists in the official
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

**[11-03] Twin defaults are the match** (Chi): a sport twin's defaults build the official match configuration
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
- **Check**: `python3 -m pytest sports/<sport>/tests -k "are_the_match or between_worlds"` passes; the release card lists
  every twin utility and its layer, layer 4 empty.
- **Example**:
  - soccer_hsl: `sports/soccer_hsl/seat/lib/soccer_twin_gpu.py` `SoccerTwin`, 3 v 3 by default (#642); test
    `sports/soccer_hsl/tests/test_gpu_kit.py::test_soccer_twin_defaults_are_the_match`.
  - badminton_g1: `sports/badminton_g1/seat/shuttle_gpu.py` `ShuttleTwin` with the shuttle, net, court and
    cross-world state transfer (`hit`, `mirror`, `advance`, `launch(..., at_step=k)`) (#604); tests
    `sports/badminton_g1/tests/test_gpu_kit.py::test_twin_files_are_the_match`, `::test_shuttle_shot_between_worlds`.
  - soccer_ssl: `sports/soccer_ssl/seat/ssltwin/twin.py` `SSLTwin` (#620), 11 v 11 by default (#642); test
    `sports/soccer_ssl/tests/test_gpu_twin.py::test_defaults_are_the_match`.
  - flag football: `sports/flagfootball/seat/lib/ff_twin_gpu.py` `FlagFootballTwin`, test
    `sports/flagfootball/tests/test_gpu_twin.py::test_ff_twin_defaults_are_the_match` (on branch `sport/football`,
    #594, **pending**).
  - The `[seat.low.train_kit] world` key: #642 (`framework/task/instruction.py`; see `sports/soccer_hsl/sport.toml`,
    `sports/badminton_g1/sport.toml`). The four layers: #619.

<a id="d"></a>
## D. Fairness & integrity

<a id="d1"></a>
### D1 Information and permission isolation

**Rule**
1. The Engineer seat holds only toolkit-declared files and listed policies; outside the seat only `game` and the model
   gateway; both sides of a duel have equal information, latency and resources.
2. **[11-02] Leak-test every endpoint a seat can reach**: `game spec`, `game status`, `game observe` and every
   practice service endpoint, compared step by step during a match, so that nothing beyond the observation contract
   comes out. E.g. `game spec` used to return the true pose of cameras that move with a body, leaking the drone's true
   position ([specleak](http://host-1.example.org:8042/read/?doc=specleak)); since core 0.5.14 a camera
   mounted on a robot declares `mount`.
3. Hidden seeds cannot be inferred from early observations or public code ([A5](#a5) item 2).
4. The practice player's truth and files never enter the seat ([C3](#c3)).

5. **[after #650 merges] The feed between matches of a Persistent series**: from earlier matches a seat gets only its
   own data, the referee's events and the broadcast video; never the opponent's commands, a seed or a record a world
   could be rebuilt from. The sport's own statistics reach the seat only through its `feed_fields` hook, which picks
   the seat-safe fields. The opponent's alias stays fixed within a competition (the framework does this; nothing to do
   in a sport).

**Check**: leak tests (a program reading each endpoint against the reference: a program with extra information plays
stronger, after the fix it falls back to the reference level); `tools/ci/check-seat-isolation.sh`,
`check-hidden-seeds.sh`; the generator's `weights` / `skills` / `policies` checks; item 5: see the entry below.

<a id="d1-feed"></a>
**Copy this, D1-feed: the Persistent feed between matches (after #650 merges)**
- **Do**: add `feed_fields(ctx) -> dict` to `sports/<sport>/series_stats.py`: a whitelist that picks from
  `ctx["final"]["sport_fields"]` the public fields both sides see (score, fouls, scoring record, results) and this
  seat's own fields; the opponent's internals (command timing, racket speed, contact point, the practice player's
  decisions) and the world's digests stay out. Without the hook no `sport_fields` reach the seat.
- **Check**: `python3 -m pytest framework/run/tests/test_series_feed.py sports/<sport>/tests` passes; `feed_fields` lists
  each field it gives of another seat (a whitelist); a solo sport may give every field but the world's digests.
- **Example**: #650: `sports/soccer_ssl/series_stats.py` (whitelist `PUBLIC`: what the game controller shows both
  teams); `sports/stuntcar/series_stats.py` (solo: every field but the world's digest);
  `sports/badminton_g1/series_stats.py` (no opponent racket speed, contact point or offset, toss refusals or practice
  player decisions); `sports/soccer_hsl/series_stats.py` (no opponent kick timing).

<a id="e"></a>
## E. Verification & operations

<a id="e1"></a>
### E1 Tests and reproducibility

**Rule**
1. Every sport passes the required stages of `tools/check <sport>`; golden replays are bit-identical; the sport's own
   tests run in CI (`FILES` of `tools/ci/runner/sport_tests.sh`, see [UPDATE_v0.1 §1.10](UPDATE_v0.1.en.md)).
2. **[11-02] Hunt exploits yourself before model runs.** For every sport and after every rule or scoring change, use
   many cheap scripted programs on CPU to find ways to score without the target capability, to stop the opponent
   scoring, or to make the platform misjudge or be gamed. Method: list 15+ candidates (rule and referee edge cases,
   scoring, the observation and action interface, physics, opponents and practice player, the framework: preparation
   time, review windows, wall-clock caps, voids on purpose), write the cheapest script per candidate, run paired seeds
   to see the effect, classify (exploit / nuisance / platform bug / not reproducible), rank by damage, propose the fix
   closest to the rulebook, re-test after the fix. Report format: the basis links below.
3. **[11-02] Record and judge goldens only on AVX-512 hosts**: numpy's AVX-512 kernels change the numbers
   (`core/floatmode.py`); judging goldens on another CPU class shows mismatches unrelated to the code.
4. **[11-02] Post-match replay memory is bounded**: in the world's 8g, the replay of the longest match (played to the
   wall-clock cap) must peak far below the limit; since core 0.5.16 the replay streams the file line by line
   ([replayoom](http://host-1.example.org:8042/read/?doc=replayoom)). A sport with dense commands measures
   the replay peak of one longest match.
5. A match-changing change bumps the revision; platform failures void and replay, separate from agent failures.

**Check**: `tools/check <sport>`; `tools/ci/runner/sport_tests.sh --only <sport>`; the exploit report (ranked table:
exploit, gain, how easily a model finds it, fix, verification). Basis:
[exploitsoccerhsl](http://host-1.example.org:8042/read/?doc=exploitsoccerhsl) ·
[exploitsoccerssl](http://host-1.example.org:8042/read/?doc=exploitsoccerssl) ·
[exploitbadmintong1](http://host-1.example.org:8042/read/?doc=exploitbadmintong1) ·
[exploitstuntcar](http://host-1.example.org:8042/read/?doc=exploitstuntcar) ·
[exploitdrone](http://host-1.example.org:8042/read/?doc=exploitdrone)

<a id="e2"></a>
### E2 Cost records

**Rule**: every match records preparation and match wall clock, input / output / cached tokens, subscription quota,
GPU-busy minutes and peak GPU memory; **[11-02] per seat, in the release card's "model experiments" section**
([R.7](#res)).

**Check**: the run records (episode, `rate_limit_event`) -> the card's cost table and model experiments section have
this round's data.

<a id="p"></a>
## P. Submission process

1. **One PR per feature**, touching one part (core / sports / players / tools ...):
   `RO_PR_BASE=origin/main tools/ci/check-pr-scope.sh`.
2. **Draft PR with `[skip ci]`** in the title or commits; run the tests locally; PRs do not each run a full CI. For
   merging, several PRs go onto **one integration branch with one CI run** and merge when green. Nothing merges
   without Chi's explicit OK.
3. After a core PR, regenerate every task (`python3 tools/generate.py`).
4. Run `python3 tools/prompt_matrix.py` yourself (CI does not, [C2](#c2)).
5. **Generic code, no site names**: code, command-line flags, docs and PR text name generic mechanisms (container
   runtime `apptainer`, scheduler `slurm`, `--site <file>`), never our own clusters, partitions, accounts or paths;
   site details live in a config file outside the repository.
6. **Keep raw data**: downloaded real match logs and other raw source data go to a named dataset directory, a backup or
   a private dataset; never delete them because a parsed table exists. Data files stay out of the repository (no file over
   5 MB, no videos, no agent transcripts).
7. PR description: evidence per item of this document (R, A-E); name one teammate who did not develop the sport as
   cross reviewer; what cannot be met goes into the card's "blockers" and the PR is still submitted on time.
