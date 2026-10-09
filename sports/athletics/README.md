# athletics

The straight sprints for humanoid robots on the v0.2 framework (docs/framework_zh.md §4.2, §6.3, §8): **100 m** and
**110 m hurdles** under the World Athletics Competition and Technical Rules (TR 16-22), with the deviations D1-D10 of
`sport.toml`. The athlete is the robot library's **Unitree G1** (`bodies/unitree_g1`: Menagerie's G1, 29 joints, the
real joint and motor limits), driven through the library's joint-group arbiter (`bodies/control/arbiter.py`, the one
trusted limit / servo path). The two modes follow the common framework of `skilleval/` (#39).

## Two modes (framework §6.3; sport.toml [modes.high] / [modes.low])

The skill API is one skill, **`run(vx, vy, wz)`** (`skill_api.py`: ranges 0 <= vx <= 5 m/s, |vy| <= 0.12 m/s,
|wz| <= 0.5 rad/s).

| | High: Agent as Athlete | Low: Agent as Robotics Engineer |
|---|---|---|
| command | `run {vx, vy, wz}`, executed by the platform's **G1 running policy** (`run_policy.py`; C1801SYQ/g1_running, Apache-2.0, `policy/NOTICE.md`): 50 Hz from the robot's own sensors, its targets through the arbiter's `plan` like any player's; **and** the player's own `plan` for any groups (below) | `plan {groups, q, qd?, tau?, kp?, kd?}`: rows of joint targets for the leg / waist / arm groups, 10 ms each, up to 300 |
| the platform gives | the gait (any speed up to about 4 m/s; faster commands fall) | the robot model (`/opt/robot/g1_robot.xml` + meshes), the plan interface, standing on the stand gains until the first plan |
| the player does | react to the gun (anticipation against the false-start rule), choose the speed, keep the lane from the camera; optionally its own joint plans (a start posture, a hurdle step) | all of that **plus the gait** (no walking or running policy), and deliver `run` at `/app/output/skill/run.py` |
| events | 100 m (the 110 m hurdles has no high level yet: below) | 100 m and 110 m hurdles |

| task | format | level |
|---|---|---|
| `athletics-100m-wallclock-program-standard` | `100m` | high: A alone in lane 4; success = a valid finish within 240 s (best of three races) |
| `athletics-100m-duel-wallclock-program-standard` | `100m-duel` | high: A and B in lanes 4 and 5; the first to win two races |
| `athletics-100m-wallclock-program-lowlevel-standard` | `100m` | low |
| `athletics-110mh-wallclock-program-lowlevel-standard` | `110mh` | low: ten 0.20 m hurdles; success = a valid finish within 300 s |
| `athletics-100m-duel-wallclock-program-lowlevel-standard` | `100m-duel` | low |
| `athletics-110mh-duel-wallclock-program-lowlevel-standard` | `110mh-duel` | low |

### The high level's joint-plan takeover (revision athletics-4; owner's decision 2026-10-09)

At the high level the player may also send the low level's `plan` (the same validation, the same arbiter checks:
ranges, speed limits, continuity from `robot.q_target`, gain caps; at most one of the player's plans per 20 ms, kept
apart from the running policy's own 20 ms plans). The planned groups leave the running policy (it keeps stepping and
drives the rest). A taken group goes back to the policy when the plan's rows have run out (at the policy's next
20 ms step, from the plan's last targets) or at once with the next `run`. `robot.control` shows who drives each group
(`run`, `player`, `stand`); the world logs `takeover` / `handback` events. This makes the high level "a bit lower
level": running stays the platform's skill, while a start posture or a hurdle step can be the player's own
engineering. The 110 m hurdles still has no high level: it needs a reference hurdle clearance first (stage 5).

### The low level's deliverable and its evaluation (§6.3.7, rule 10; skilleval/)

The match runs as usual (the player's own plans). After the match `tools/skill_eval.py athletics SKILL_DIR OUT` runs
the player's final `/app/output/skill/run.py` (`run(vx, vy, wz, *, state, spec)` -> a plan or None, every 20 ms; a
fresh process per request) in the isolated evaluation container:

- **API test** (`lowlevel/cases/`: requests from our reference player's own races, hidden / public by id hash; the
  public ones are the seat's `/opt/robot/practice.jsonl`): from a standing start the request is held for 8 s; from 3 s
  on, the mean forward speed within 0.15 m/s + 15 %, the sideways speed within 0.10 m/s, the turn rate within
  0.15 rad/s + 30 %, no fall, no refused plan.
- **Competition test**: our fixed high-level `Reference` (camera + IMU lane keeping, vx 4.0) drives the skill's `run`
  in a 100 m race (seeds 1-4).

Rows (`lowlevel/reference_results.json`): **platform** (our running policy through the plan interface), **boundary**
(`lowlevel/boundary`: never plans, the robot stands), **reference** (`lowlevel/reference`: open, below).

| File | Part of contract ② | What it is |
|---|---|---|
| `sport.toml` | declarations | rule book and deviations D1-D10, formats, `[modes]` / `[modes.high]` / `[modes.low]`, `[body]`, `[seat.low]`, timing, observation, constants, tiebreaks, exploits E1-E11, players, fairness, tasks |
| `plugin.py` | world, actions, referee, observation | `AthleticsMatch` around `track.World`; `PlanLayer` (low: `plan`, `withdraw`), `RunLayer` (high: `run`, `withdraw`; its schema = the skill API's request) |
| `skill_api.py` | skill API | the `run` contract (skilleval `SkillContract`) |
| `run_policy.py`, `policy/` | high level | the running policy in numpy (shared by the world and the platform row) and its weights, licence, notice |
| `track.py` | world | the track, the hinged hurdles, one library G1 per lane (mount, rig, arbiter, the run skill), the referee |
| `seat/` | low level's toolkit | `toolkit.toml` (manifest, sha256-checked), `g1_robot.xml` (`python3 track.py seat`), licence; meshes from `bodies/unitree_g1/meshes` |
| `lowlevel/` | evaluation | `evaluator.py` (skilleval hooks, `make-cases`), `cases/`, `boundary/`, `reference/` |
| `builtin_players.py` | built-in players | `Reference` (high: camera + IMU lane keeping at 4 m/s; low: placeholder), `Stand`, `Random` |
| `grade.py`, `tests/` | reward fields, exploit list | `evaluate(final)`; one test per `[[exploits]]` entry and the B9 test |

## Status and open items

- **Low-level reference solution (rule 4): open.** `lowlevel/reference/run.py` is a placeholder; tools/check stage 6
  fails until it is replaced. Plan: a running policy we train ourselves from the toolkit's robot model in MuJoCo
  (Playground, GPU; the same model and limits a player gets), exported to numpy. The low-level `Reference` built-in
  player stays a placeholder too (stage 5 of the `-lowlevel` tasks fails).
- **110 m hurdles high level: none yet.** The running policy hits the first 0.20 m hurdle and falls (at 3 and
  4 m/s); a hurdle-capable running policy is being trained (development notes). The world is the same in both modes.
- **Framework doc**: §6.3.3 still lists sprint and hurdles as low level only; this sport offers the high level for
  the 100 m (owner's decision 2026-10-08/09; a docs PR follows).
- **Review time**: two model players at the low level forfeited at the 600 s review limit while developing a gait;
  the review limit is now 1800 s ([timing] ready_timeout_s, owner 2026-10-09). It is one knob for the sport, so the
  high-level tasks get 1800 s too (a review ends as soon as the player sends `ready`).
- **The event as a format**: no task parameters reach the match, so the event is the format name (`100m`, `110mh`,
  `*-duel`; hyphen, not underscore: tools/live.py finds the sport as `family.rsplit("_", 1)[0]`).

## Measurements (2026-10-09, eai-olympiad:0.1.0, mujoco 3.3.7)

- One control step (10 ms, one robot on the arbiter): about 0.84 ms.
- The running policy on this G1 with the motor curves, heading held: 100 m in 34.48 s (vx 3.0), 30.22 s (3.5),
  27.14 s (4.0), no fall, within 0.41 m of the lane centre; at 5.1 it falls within about 5 s (peak 4.55 m/s).
- High-level `Reference` (camera + IMU), seeds 1-3 x three races: 9/9 finished, 27.01-27.12 s, reaction 0.31-0.32 s.
- The previous high level (Unitree's walking policy, revision athletics-2): Codex gpt-6-astra 157.4 s (success 1),
  our reference 159.0 s.
- A hurdle tips over at about 17 N at the bar's centre (designed: 17.4 N).
