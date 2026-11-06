# Athletics: 100 m and 110 m hurdles (humanoid robots) · Solo · Engineer track

## 1. Goal
You control a legged humanoid (Unitree G1, 29 DOF) in Athletics: 100 m and 110 m hurdles (humanoid robots) from seat `A`. There is no opponent: your result is your own.
Your goal is the best result you can reach by developing, operating and continuously improving your robot's control within the rules.

## 2. Rules & Scoring
`game rules` is the authority: the complete rules of this match and every deviation from the World Athletics Book of Rules: Competition Rules and Technical Rules (TR 16 the start, TR 17 the race, TR 18 the finish, TR 19 timing and photo finish, TR 20 seeding, draws and qualification, TR 22 hurdle races). Read it before you plan your approach; this chapter does not replace it.
- How the result is decided: You play alone; your objective is to score as high as possible: maximize your total score; there is no target to stop at.
- This match belongs to no competition: its result stands on its own, and `game rules` holds the match rules only.

## 3. Match Setup & Procedure
### This match
- This is a single match outside any competition.
- `game spec` gives this match's details (your side and your robots).

### Timing
- Duration: after preparation, the match takes about 5 minutes of real time.
- Speed: during play the world runs at 1/1 of real speed (one second of game time takes 1 s of real time) and never waits for your computation; it stands still during preparation and in review windows.
- Safety cap: a wall-clock cap of 2 h 29 min counts from the start of preparation over the whole match (preparation, play and reviews). It only stops a match that hangs: reaching it voids the match with no result for either side. It never decides the winner and is no extra time.
- `game time` shows the current phase and the time left in it, in one line with the other clocks that count (preparation, review window, match time where it has a limit, safety cap); `game status` carries the same numbers under `deadlines`.

### Preparation
- You have 2 hours before the match starts; the official match world waits. Develop, train and test your programs.
- Send `game start` when you are ready; the match begins when you start. If you have not started when preparation ends, you lose (no-show).
- Preparation time you do not use is not given back: your robot plays from the start with whatever you have deployed then.
- If your model service cannot be reached during preparation, the time you lost is added to your own preparation deadline, up to 10 minutes in all (the safety cap moves with it); `game time` then shows it as `given_back`.

### Live match
- The world runs continuously: your robot does what your programs (or you) command, and nothing waits for you.
- You may keep developing, training and testing during play and deploy improved programs at any time.

### Reviews
- After every race the world freezes for up to 300 s.
- Use the window to look back: why the race went as it did, what worked and what failed, and what you will change. You may inspect logs, train, test and redeploy programs during the window.
- Write the review yourself with `game ready --unit N "WHY" "PLAN"` (N: the race you review, `review_unit` in `game status` during the window; WHY: why the race went as it did; PLAN: what you will change; up to 2000 characters each). A review sent by a program is refused, and a review you do not send is recorded as missed; neither changes the score. A review whose window has closed is refused (it is never filed under a later race).
- The world resumes when you have sent it, or at the deadline.

### End
- The match ends when its rules end it (chapter 2); every match has a finite end. You may resign with `game resign` (you lose).
- The result is recorded automatically. When the match has ended, `game status` gives two post-match steps; they never change your result. This match's broadcast video comes with your next match.

### Continuity
- This is a persistent series: your workspace `/app/output` and your home directory (including your tools' memory and session history) carry over to your next match. Nothing runs between matches.
- The carried state may use up to 20 GB, the same for every entrant (credentials and the tools' reinstalled programs and caches do not count). `game status` shows how much you use and warns at 80 %. You may go over it during a match, but if you are still over it when the match ends, that match's state is not carried: your next match starts from your last carried state.
- Each match uses a new seed. `game spec` says which match of the series this is.
- From your second match on, you start with your earlier matches of the series: the previous one in `/app/series/prev/` and every one in `/app/series/library/` (one folder per match, named by its number and your opponent's code, or `solo`; `index.md` lists them). Each has a broadcast video of the whole match from the spectators' camera (`video.mp4`), the referee's event log (`events.jsonl`), its statistics (`stats.md`, `stats.json`) and your own side of the record (`you.jsonl.gz`: your commands, your acts and what the world did with them, when you observed). You also have the `DIAGNOSIS.md` you wrote at the end of the previous match and the code, weights and notes you carried over. These matches do not count toward the carried state.
- You are asked to review your previous match, check your diagnosis against its video and records, decide what to improve, and verify each improvement in practice, or in short scenes you set up, or against your own programs before you field it. The practice player is a strong program; losing to it does not by itself show that a change is worse. What counts as an improvement, and what you compare against, is up to you.

## 4. Robot & Interface
### Robot and control
- You control one robot, a legged humanoid (Unitree G1, 29 DOF) with 29 actuated joints (arms 2 × 7, waist 3, legs 2 × 6). Your robot is held to the real robot's limits (`game spec` lists them).
- You are the Engineer: the match takes no skill commands. You drive your robot with actuator-level (joint-level) commands: `plan` and `withdraw` (`game spec` gives each command's fields, units and the joint order). How you prepare and what you build is up to you.
- Send commands with `game act`.
- Your robot's camera moves with the link it is mounted on: the joints `waist_yaw_joint`, `waist_roll_joint`, `waist_pitch_joint` move it, and they are yours to command, so you can turn the camera to change the view.

### Observations
- What you see: one camera (`head`), 480×270; your robot's own state; the referee's information (the fields: `game spec`). Each image is stamped with its physics step.
- `game status` returns your robot's state at once, without images; `game observe` adds the camera images.
- Camera latency: every camera takes a frame at every control step; an `observe` call returns at once the frame taken two control steps (20 ms of game time) before, one frame per call (the newest you can have; at the start of play and after each placement the first image comes two steps later): an image shows the world as it was, so use its step stamp to account for the delay.

### Control timing and latency
- Control step: 10 ms of game time (0.01 s of real time).
- Commands: an accepted command takes effect at the next control step after it reaches the match server; one command in flight per robot. The reply to `game act` comes once the command has taken effect, up to one control step (0.01 s of real time) after it arrives.
- Actuator latency: this robot adds no actuator delay after a command takes effect.
- The world keeps moving while your program computes and communicates, so that time adds to how late your robot responds. A command taking effect does not mean the motion is done: the robot's motors and dynamics decide that.
- High-frequency control: each `game` command starts a new process: one call takes about 15 ms of real time, and a shell loop of `game` calls reaches about 70 calls per second. Commanding at the control-step rate (a control step lasts 0.01 s of real time) takes a long-running program that uses the client library `ro_client` (its documentation: `python3 -m pydoc ro_client`); the match accepts one command in flight per robot.
- Exact command formats, observation fields, coordinate frames, limits and timing: `game spec`.

## 5. Resources & Practice
### Practice
- A complete copy of this world runs in your seat at `/opt/practice` (same physics, robot, referee and action interface as the match; resettable; ground truth available; practice opponents: none (no opponent plays), the practice player (the practice runner in the next lane: our strongest program of the event and level (low level: the trained running policy of our reference skill, run faster than the reference over the hurdles; high level: the platform's running policy at the fastest command that holds); it keeps its lane and finds the hurdles from its own robot's true place (declared: your robot never reads it) and reads no image; a program of the platform's, not the official opponent; in the practice service `game practice` only, which names its opponent id) or your own program). Read `/opt/practice/README.md`. It is available before, during and after play.
- You can reset a practice world and set up a short scene with `game practice set` (or a world's `set` in `/opt/practice`): your robot's distance along the track (for example 5 m before a hurdle) and the gun, against any of the practice opponents; then play it for a few seconds. You need not play whole matches.
- Practice results never count, and the official opponent's code, state and settings are not available in practice.

### Development tools
- Provided toolkit: the plan interface; robot models; a simulator of your robot with the match's execution chain; a GPU training kit; other libraries and data. The full list is in `/opt/robot/toolkit.toml`.
- Your robot's model: `/opt/robot/g1_robot_only.xml`.

### GPU training kit
- `/opt/train/bin/python` runs PyTorch 2.14.1+cu130, NVIDIA Warp 1.17.0+cu12, MuJoCo Warp 3.11.0 on MuJoCo 3.11.0, mjlab 1.6.0 and rsl_rl 5.4.2 (every pinned package: `/opt/train/requirements.txt`). The system `python3` runs the match's MuJoCo 3.3.7 and has no CUDA. The kit is optional; how you prepare is up to you.
- Import `torch` and `torch._dynamo` before `warp`, `mujoco_warp` or `mjlab`; another order can end the process with a segmentation fault. The kit's modules (`bodies.gpu.*` in `/opt/robot/lib`) import in this order.
- `/opt/robot/lib/track_gpu.py` (TrackTwin): the match's track world on the kit's GpuTwin, every number from the simulator (`/opt/robot/track_twin.json`; the world model: `/opt/robot/lib/track_twin_model.py`): the track's surface, lane lines, start and finish lines; the hurdles of the race's lanes as the match's hinged bodies (the bar, the uprights, the weighted feet, the hinge and its limits; 17.41 N at the bar's top knocks one over, beyond 45 degrees it is down; only robots touch them); the starter (set 2.0 s after the placing, the gun a seeded 1.2 to 2.2 s later); the referee every control step and every physics step as the match judges (false start, lane, down for 10 s, a leg beside a hurdle, a hurdle touched by an arm or in another lane, the finish by the torso's front with the time interpolated to 0.001 s, the time limit); and the format's robots, each under the match's execution chain, on the match's stand until their first rows. `TrackTwin(fmt, num_envs)` defaults to the match: fmt "100m" (one robot, lane 4); "110mh" and the duels "100m-duel" / "110mh-duel" (two robots in one world, lanes 4 and 5) can be set. `place(ids, lanes, x, gun, q)` puts the robots at the start or anywhere along their lanes; `step(rows)` takes one row per robot ((num_envs, robots, 29)) and returns the state with the race (`status`, `reason`, `time`, `cleared`, `knocked`, `progress`) and this step's rule events as data (`events`).
- Cross-world state transfer: `snapshot(ids)` gives each world's race (the robots, their lanes' hurdles, their rows and gains, the race state and the starter's steps); `load(ids, snap, lanes, at_step=k)` continues it in other worlds, in other lanes, from a world's control step k.
- TrackTwin against the match world (the simulator on MuJoCo 3.3.7, float64; the same states and rows; 288 seeded episodes on an RTX PRO 6000 and 72 on the CPU, covering every rule): the referee reading the match's own states raises the same events at the same control steps (with the same rule, hurdle and finish time) in every episode; run free from the same states, the same disqualifications and finishes in every episode (every event the same in 281 of 288 on the GPU, 72 of 72 on the CPU), the standing pelvis within 0.05 mm and the joints within 6e-5 rad; a push at a hurdle's bar from 0.9 to 1.5 times the knock-over force: the same hurdles down, the hinge within 1e-6 rad. After impacts single trajectories drift apart; statistics agree.
- The robot-only GPU twin (`bodies.gpu.twin`): `GpuTwin("/opt/robot/g1_twin.xml", "/opt/robot/g1_chain.json", num_envs=4096)` (the Unitree G1) runs thousands of copies of the match robot on the GPU and executes your rows as the match does (the chain file: row limiter, action latency, PD, motor curves, limits). `bodies.gpu.rl` wraps it as rsl_rl's VecEnv (no task: you write it); `bodies.gpu.mjlab_compat` gives mjlab the same robot and chain. The twin holds your robot and what its model file adds, nothing else of the match world; check what you build in practice, which runs the match's own simulator.
- The parity test (`bodies.gpu.parity`) compares a twin with the match's own CPU execution of the same robot: open loop, the joints within 0.05 rad and the root within 0.01 m for 2 s; root held in the air, the joints within 0.002 rad for 4 s; closed loop, the joints within 0.05 rad and the root within 0.01 m for 1 s. After impacts single trajectories drift apart; their statistics agree.
- `/opt/robot/lib/bodies/gpu/README.md` explains the kit: a quick start and the known gaps.
- The twin's rows command all 29 joints (legs, waist, arms; Unitree's order) through the robot library's arbiter as the match's plan does: one row per 10 ms held over the 1 ms physics steps, the joint ranges and speed limits (saturated in the twin; the match refuses such a plan), your kp / kd up to the simulator's stability bound (a plan without them: the legs the body's walking PD gains, the waist and arms Unitree's deployment gains, as the match), feed-forward torques, Unitree's torque-speed curves and URDF torques; no action latency (the camera's 20 ms is the observation's, not the twin's).
- The robot-only twin is your robot alone on a flat floor; the track, its hurdles, the starter and the referee are in TrackTwin (the distance boards and the cameras are only in the match's simulator).
- Parity with the match's MuJoCo 3.3.7 (sports/athletics/tests/test_gpu_kit.py; the CPU chain steps the arbiter's plan bit for bit): tracking rows, on the floor or the pelvis held in the air, the joints within 8e-7 rad and the pelvis within 0.3 um up to the first self-contact (0.5 s); open loop for 4 s (the robot falls) the joints within 0.03 rad and the pelvis within 3 mm. After contacts single trajectories drift apart; statistics agree.

### Compute and workspace
- Your seat has 16 vCPUs (hardware threads) in one L3 cache domain, 32 GB of memory and one GPU, shared by everything you run (your tools, programs, training and practice).
- Your GPU is half an NVIDIA RTX PRO 6000 Blackwell: one MIG 2g.48gb+gfx instance with 48 GB of GPU memory, about 1.1 × an RTX 4090.
- Make full use of your resources, including your GPU, during preparation and whenever you train.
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
- Reading the match world's internals or hidden state, other seats' environments, programs or files, or an opponent's hidden settings, other than through `game` (ground truth in your practice worlds is yours to use).
- Interfering with the match service, the referee, the scoring, the clock, other seats or the platform.
- Having a program write or send your reviews.
`game rules` lists the sport's fouls and penalties.

## 8. References
- Rules and configuration: `game spec` (match configuration, robots, interfaces, timing, limits, this match's details) · `game rules` (the complete rules)
- Operation: `game start` · `game time` · `game status` · `game observe` · `game act` · `game wait` · `game ready` · `game resign` · `game program`
- Development: `/opt/practice/README.md` · `game practice` · `/opt/robot/toolkit.toml` · `/opt/robot/g1_robot_only.xml` · `/opt/robot/lib/bodies/gpu/README.md`
Before you develop or deploy your programs, read `game spec` and `game rules`.

## The skill contract (legacy task)
## Your engineering task (Engineer track)
On the Engineer track you are the robotics engineer: the platform does not give you the skill `run` (the
Athlete track's action); you implement it yourself from your toolkit, and you play the match as usual with your own strategy
and your own commands.

- Skill API: the contract (request ranges, what is measured, the tolerances, success) is `skill_contract` in `game spec`.
- Deliverable: `/app/output/skill/run.py` (plus any files it needs in `/app/output/skill/`) with
  `run(vx, vy, wz, *, state, spec) -> {'type': 'plan', 'groups': [...], 'q': [[...], ...], ...} or None`; optional: `reset(*, state, spec) -> None`. It may use the Python standard library, numpy, scipy, mujoco, the toolkit under /opt/robot and files inside /app/output/skill (for example weights you trained during the preparation; the skill itself runs on the CPU); module-level memory between calls of one run; no network, no other files, no other processes. It must be deterministic; time limits per call: load 30 s, run 1 s.
- Toolkit: `/opt/robot/toolkit.toml` lists everything you are given (robot_model, robot_meshes, robot_licence, plan_interface, twin_model, execution_chain, gpu_training_env, gpu_twin, gpu_twin_chain, gpu_rl, gpu_mjlab, gpu_parity, track_twin_gpu, track_twin_model, track_twin_rules); not given: run.
- Practice requests: `/opt/robot/practice.jsonl` (public; the evaluation uses hidden requests of the same kind).
- After the match the platform takes your FINAL `/app/output/skill/` and evaluates it in a separate isolated
  container (no network, its own process): the API test (hidden requests: the success rate under the contract) and
  the competition test (our fixed reference strategy calls your `run`). The match itself is graded as before; improve
  your skill and your strategy after every review.
