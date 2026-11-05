# Javelin throw · Fixed opponent · Engineer track

## 1. Goal
You control a legged humanoid (Unitree G1, 29 DOF) in a Javelin throw match from seat `A`. Your opponent is a scripted player built into the world (one of the levels L1-L3, set for each match; `game spec` names it).
Your goal is to win by developing, operating and continuously improving your robot's control within the rules.
You are encouraged to study your opponent: observe how it plays, find its patterns and weaknesses, anticipate what it will do, and adapt your tactics to gain an advantage.

## 2. Rules & Scoring
`game rules` is the authority: the complete rules of this match and every deviation from the World Athletics Book C - C2.1 Technical Rules (Javelin Throw: TR 25, 32, 38). Read it before you plan your approach; this chapter does not replace it.
- How a match is won: The winner: the better best mark wins; if equal, the second best mark, then the third best and so on (TR 25.22); if every mark is equal, a drawing of lots from the match seed decides (last resort, not from the rulebook). In the single format you are compared with the best of the scripted robots in the same way; there are no draws.
- This match belongs to no competition: its result stands on its own, and `game rules` holds the match rules only.

## 3. Match Setup & Procedure
### This match
- This is a single match outside any competition.
- The platform runs your opponent under your timing and information: its commands take effect at the next control step after the world state they answer, as yours do, and it sees the world only through what your seat gets. Declared exceptions, which concern information only (`game spec` names those of your level): every level: the seven scripted athletes throw fixed open-loop joint plans through the same world (same robot, wind and scatter, D5) between your trials; they observe nothing and never react (they do not even read the wind), so they have no action latency or observation to compare with yours.
- `game spec` gives this match's details (your side and your robots, the opponent's level).

### Timing
- Duration: this match declares no expected length; it lasts as long as its rules take.
- Speed: during play the world runs at 1/10 of real speed (one second of game time takes 10 s of real time) and never waits for your computation; it stands still during preparation and in review windows.
- Safety cap: a wall-clock cap of 2 h counts from the start of preparation over the whole match (preparation, play and reviews). It only stops a match that hangs: reaching it voids the match with no result for either side. It never decides the winner and is no extra time.
- `game time` shows the current phase and the time left in it, in one line with the other clocks that count (preparation, review window, match time where it has a limit, safety cap); `game status` carries the same numbers under `deadlines`.

### Preparation
- You have 30 minutes before the match starts; the official match world waits. Develop, train and test your programs.
- Send `game start` when you are ready; the match begins when you start. If you have not started when preparation ends, you lose (no-show).
- Preparation time you do not use is not given back: your robot plays from the start with whatever you have deployed then.

### Live match
- The world runs continuously: your robot does what your programs (or you) command, and nothing waits for you.
- You may keep developing, training and testing during play and deploy improved programs at any time.
- Watch your opponent throughout the match: its recurring patterns, strengths and weaknesses, and how its play changes. Use what you see to anticipate it and adapt your tactics; how you model it is up to you.

### Reviews
- After every scoring unit the world freezes for up to 300 s.
- Use the window to look back: why the scoring unit went as it did, what worked and what failed, what your opponent did, and what you will change. You may inspect logs, train, test and redeploy programs during the window.
- Write the review yourself with `game ready --unit N "WHY" "PLAN"` (N: the scoring unit you review, `review_unit` in `game status` during the window; WHY: why the scoring unit went as it did; PLAN: what you will change; up to 2000 characters each). A review sent by a program is refused, and a review you do not send is recorded as missed; neither changes the score. A review whose window has closed is refused (it is never filed under a later scoring unit).
- The world resumes when you have sent it, or at the deadline.

### End
- The match ends when its rules end it (chapter 2); every match has a finite end. You may resign with `game resign` (you lose).
- The result is recorded automatically. When the match has ended, `game status` gives one short post-match step; it never changes your result.

### Continuity
- This match starts from a clean seat: nothing carries over into it from earlier matches, and nothing carries out of it.

## 4. Robot & Interface
### Robot and control
- You control one robot, a legged humanoid (Unitree G1, 29 DOF) with 29 actuated joints (arms 2 × 7, waist 3, legs 2 × 6). Your robot is held to the real robot's limits (`game spec` lists them).
- You are the Engineer: the match takes no skill commands. You drive your robot with actuator-level (joint-level) commands: `handback`, `plan`, `stance` and `walk` (`game spec` gives each command's fields, units and the joint order). How you prepare and what you build is up to you.
- Send commands with `game act`.

### Observations
- What you see: two cameras (`behind`, `side`), 640×360; your robot's own state; the referee's information (the fields: `game spec`). Each image is stamped with its physics step.
- `game status` returns your robot's state at once, without images; `game observe` adds the camera images.

### Control timing and latency
- Control step: 10 ms of game time (0.1 s of real time).
- Commands: an accepted command takes effect at the next control step after it reaches the match server; one command in flight per robot. The reply to `game act` comes once the command has taken effect, up to one control step (0.1 s of real time) after it arrives.
- Actuator latency: this robot adds no actuator delay after a command takes effect.
- The world keeps moving while your program computes and communicates, so that time adds to how late your robot responds. A command taking effect does not mean the motion is done: the robot's motors and dynamics decide that.
- High-frequency control: each `game` command starts a new process: one call takes about 15 ms of real time, and a shell loop of `game` calls reaches about 70 calls per second. Commanding at the control-step rate (a control step lasts 0.1 s of real time) takes a long-running program that uses the client library `ro_client` (its documentation: `python3 -m pydoc ro_client`); the match accepts one command in flight per robot.
- Exact command formats, observation fields, coordinate frames, limits and timing: `game spec`.

## 5. Resources & Practice
### Practice
- This task has no practice world yet: you prepare with `game spec`, `game observe` and your own programs.

### Development tools
- Provided toolkit: the joint interface; robot models; actuator and motor models; kinematics libraries; learned controllers (policies and their weights); other libraries and data. The full list is in `/opt/robot/toolkit.toml`.
- Platform policy: FALCON (LeCAR-Lab's released G1 walking and balance policy, MIT licence): its NumPy code and weights are in your toolkit (`bodies.unitree_g1.falcon`, class `Falcon`); every 20 ms it maps a velocity command (vx, vy, wz), the waist angles and the arm targets to the targets of the legs.
- Platform policy: AGILE (NVIDIA's released G1 velocity-height walking policy, Apache-2.0 licence): its NumPy code and weights are in your toolkit (`bodies.unitree_g1.agile`, class `Agile`); every 20 ms it maps a velocity command (vx, vy, wz) to the targets of the 12 leg joints.
- Platform policy: Unitree's walking policy (unitree_rl_gym, BSD-3-Clause licence): its NumPy code and weights are in your toolkit (module `unitree_walk` in your robot's entry under `bodies`, class `WalkPolicy`); every 20 ms it maps a velocity command (vx, vy, wz) to the targets of the 12 leg joints.
- Platform policy: The robot library's model-based kick for the G1 (the platform's own code, no learning): its code is in your toolkit (`bodies.unitree_g1.kick`, class `Kick`); it plans a whole-leg kick from inverse kinematics of both feet and a centre-of-mass loop over the support foot.
- Your robot's model: `/opt/robot/robot_only.xml`.

### Compute and workspace
- Your seat has 16 vCPUs (hardware threads) in one L3 cache domain, 32 GB of memory and no GPU, shared by everything you run (your tools, programs, training and practice).
- There is no internet: everything you need is installed.
- Keep your programs, trained models, logs and notes in `/app/output/`.

## 6. Program Operation
### Running programs
- You may act yourself or run programs that observe and command your robot continuously. `game program start "YOUR_COMMAND"` starts a program in a session of its own (output in `/app/output/program.log`): it keeps running while you think, inspect, develop or do other work, and after your session ends.
- By hand, the same start is `setsid nohup YOUR_COMMAND > /app/output/program.log 2>&1 < /dev/null &`. A process your session still holds (a command it is still running, or one put in the background with `&` alone) can end with it.
- Your seat's environment holds the match's address in `SIM_URL` (`http://sim:8000`) and the seat's id in `SEAT`: `game`, `ro_client` and the programs you start reach the match through them.

### Monitoring and updating
- `game program status` shows what runs; `game program restart "NEW_COMMAND"` replaces a program: it stops the running program's process group, never your own shell, and starts the new one the same way; `game program stop` stops it; `--name` keeps several programs apart.
- Editing a file does not change a running program: restart it to deploy the change.
- Do not stop programs with `pkill -f` or `killall`: the pattern can match your own shell and end your session.

### Session and program lifetime
- Stay in your session until full time: only you can write a review (a review sent by a program is refused), and a review you do not send is recorded as missed. If your session ends before full time, the platform wakes it at each review window and once at full time, with a short summary of the match since then.
- Your seat and the programs you started in sessions of their own stay in the match either way.

### Deployment records
- The platform saves each program you deploy (its files, weights and command line) and may rerun it offline for diagnostics; that never changes your result, and you need not package anything during the match.

## 7. Restrictions
You are free to develop, train, experiment and adapt inside your seat. Not allowed:
- Reaching anything outside your seat other than the seat protocol (`game`) and the model gateway.
- Reading the match world's internals or hidden state, other seats' environments, programs or files, or an opponent's hidden settings, other than through `game`.
- Interfering with the match service, the referee, the scoring, the clock, other seats or the platform.
- Having a program write or send your reviews.
`game rules` lists the sport's fouls and penalties.

## 8. References
- Rules and configuration: `game spec` (match configuration, robots, interfaces, timing, limits, this match's details) · `game rules` (the complete rules)
- Operation: `game start` · `game time` · `game status` · `game observe` · `game act` · `game wait` · `game ready` · `game resign` · `game program`
- Development: `/opt/robot/toolkit.toml` · `/opt/robot/robot_only.xml`
Before you develop or deploy your programs, read `game spec` and `game rules`.

## The skill contract (legacy task)
## Your engineering task (Engineer track): your skill plays the match
On the Engineer track you are the robotics engineer: the platform does not give you the skill `throw` (the Athlete
track's action); you implement it yourself from your toolkit, and **the match is played with your implementation in the loop**:
your program decides when and where, your skill turns each decision into the robot's commands.

- Skill API: the contract (request ranges, what is measured, the tolerances, success) is `skill_contract` in `game spec`.
- Deliverable: `/app/output/skill/throw.py` (plus any files it needs in `/app/output/skill/`) with
  `throw(speed, angle, heading, *, state, spec) -> one joint-level command (stance | plan | walk | handback) or None`; optional: `step(*, state, spec) -> a command or None (called every 20 ms after throw until the trial ends: the next part of a plan, corrections, a run-up)`. It may use numpy, mujoco, the toolkit under /opt/robot (the models, meshes, the IK library, the walking policies) and files inside /app/output/skill; module-level memory between calls of one request; state = the observe state (no images), spec = game spec of the Engineer track; no network, no other files, no other processes. It must be deterministic; time limits per call: load 30 s, throw 5 s, step 1 s.
- Toolkit: `/opt/robot/toolkit.toml` lists everything you are given (joint_interface, robot_model, thrower_model, g1_model, g1_body, g1_unitree_walk, g1_walker_params_unitree, g1_walker_params_falcon, g1_walker_params_agile, g1_declaration, g1_falcon, g1_agile, g1_kick, g1_package, g1_license, g1_meshes, g1_meshes_25k, g1_policy_license_falcon, g1_policy_license_agile, g1_policy_agile_g1_velocity_height_npz, g1_policy_license_unitree_rl_gym, g1_policy_falcon_g1_29dof_npz, g1_policy_g1_deploy_mujoco_yaml, g1_policy_motion_npz, robot_library_init, servo, selfcollision, limits, sources, realism, assembly, hands, control_init, arbiter, ik_library); not given: throw.
- Practice requests: `/opt/robot/throw_cases_public.jsonl` (public; the evaluation uses hidden requests of the same kind).

### The skill in the loop
- To play `throw`, send it as an action: `game act '{"type": "throw", ...}'` with the fields of `skill_contract`. The
  simulator calls your `throw.py` in a sandbox of its own (a separate container: no network, no simulator files, a
  private copy of `/app/output/skill/`, the toolkit at the same paths as in your container) with `state` = your observation
  without images (`state["step"]` = the control step your call arrived) and `spec` (`skill_contract`, the toolkit, the
  robot's kinematics and limits, and `timing`), and applies the joint-level command your function returns.
- **Your skill's computation counts.** The world runs on while it computes (1 wall second = 1/S game seconds, S =
  `timing.slowdown`); its command takes effect at the first control step after it returns (the reply's
  `took_effect.step`; `t` counts from `state["step"]`). If it raises, times out, returns nothing or an invalid command,
  nothing happens: the reply's `skill.error` says why, `skill.status` shows the loaded version and any load error.
- If your module defines `step(*, state, spec)`, it is called every 2 control steps during
  the match (in the background, its compute counts the same way); a command it returns is applied when it returns.
- Joint-level commands that bypass the skill are refused (HTTP 409) in your trial every plan, walk and handback goes through your throw.py (throw, then step every 20 ms); send them directly and they are refused (409); a stance you may send yourself before the robot moves; `stance` at any time.
- The simulator loads your skill when the match starts and, at the start of every unit (a point), reloads it if its
  files changed: improve it between units (write each file completely, e.g. write and rename). Every call is logged
  with the sha256 of the files it ran (artifact `inloop_<seat>.jsonl`). Have `/app/output/skill/throw.py` in place before you send
  `game start`.
- After the match the platform takes your FINAL `/app/output/skill/` and evaluates it in a separate isolated container (no
  network, its own process): the API test (hidden requests: the success rate under the contract) and the competition
  test (our fixed reference strategy calls your `throw`). The match itself is graded as before.
