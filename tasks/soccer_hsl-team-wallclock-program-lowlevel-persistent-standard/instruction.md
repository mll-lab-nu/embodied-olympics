# Robot soccer 3 v 3 (RoboCup HSL) · Team (3 v 3) · Engineer track

## 1. Goal
You control a Booster T1 (23 DoF) in a Robot soccer 3 v 3 (RoboCup HSL) match from your seat (`$SEAT`), with two teammates on your side, each controlling its own robot. Your opponent is a team of three AI agents, one per robot, with the same robot as yours.
Your goal is to win by developing, operating and continuously improving your robot's control within the rules.
You are encouraged to study your opponents: observe how they play, find their patterns and weaknesses, anticipate what they will do, and adapt your tactics to gain an advantage.

## 2. Rules & Scoring
`game rules` is the authority: the complete rules of this match and every deviation from the RoboCup Humanoid Soccer League (HSL) Rule Book 2026, Laws 1-17 (its Laws of the Game follow the IFAB Laws of the Game). Read it before you plan your approach; this chapter does not replace it.
- How a match is won: The winner: more goals after two halves wins (or a 10-goal lead at any time, the mercy rule); if level, a penalty shoot-out of 3 kicks each (the team that kicked off first shoots first); if still level, up to 3 sudden-death rounds, each won by the better kick category (goal, saved, post, wide, other, no kick); then (last resort, not from the rulebook) a coin toss drawn from the seed; there are no draws.
- This match belongs to no competition: its result stands on its own, and `game rules` holds the match rules only.

## 3. Match Setup & Procedure
### This match
- This is a single match outside any competition.
- Your opponents' pseudonyms for this match are in `game spec`.
- Talk to your teammates with `game say` (read with `game team`); only your side can read it.
- While the world stands still (preparation and review windows) each seat may send one message every 1 s of real time, at most 600 per seat in each such period, outside the match's message budget; during play the budget and limits in `game spec` (`team_channel`) apply.
- Team workspace `/team`: while the world stands still (preparation and every review window) it is shared with your teammates (a file any seat writes, changes or deletes there appears the same way in the others' `/team` within about a second; when two seats change the same file, the newer change wins). While the world runs each seat keeps its own read-only copy of `/team` as it was when play started or resumed; nothing is shared between seats then and the team channel is the only link to your teammates. A change still being copied when play resumes is not shared until the next review window. Programs may be redeployed from `/team` at any time. Everything outside it (your other files, programs, GPU) is your seat's own.
- `game spec` gives this match's details (your side and your robots).

### Timing
- Duration: after preparation, the match takes about 30 minutes of real time.
- Speed: during play the world runs at 1/1 of real speed (one second of game time takes 1 s of real time) and never waits for your computation; it stands still during preparation and in review windows.
- Safety cap: a wall-clock cap of 4 h 53 min counts from the start of preparation over the whole match (preparation, play and reviews). It only stops a match that hangs: reaching it voids the match with no result for either side. It never decides the winner and is no extra time.
- `game time` shows the current phase and the time left in it, in one line with the other clocks that count (preparation, review window, match time where it has a limit, safety cap); `game status` carries the same numbers under `deadlines`.

### Preparation
- You have 2 hours before the match starts; the official match world waits. Develop, train and test your programs.
- Send `game start` when you are ready; the match begins when every seat has started. If you have not started when preparation ends, your side loses (no-show).
- Preparation time you do not use is not given back: your robot plays from the start with whatever you have deployed then.
- If your model service cannot be reached during preparation, the time you lost is added to your own preparation deadline, up to 10 minutes in all (the safety cap moves with it); `game time` then shows it as `given_back`.

### Live match
- The world runs continuously: your robot does what your programs (or you) command, and nothing waits for you.
- You may keep developing, training and testing during play and deploy improved programs at any time.
- Watch your opponents throughout the match: their recurring patterns, strengths and weaknesses, and how their play changes. Use what you see to anticipate them and adapt your tactics; how you model them is up to you.

### Reviews
- After every goal the world freezes for up to 120 s; at half time, up to 600 s.
- Use the window to look back: why the goal went as it did, what worked and what failed, what your opponents did, and what you will change. You may inspect logs, train, test and redeploy programs during the window.
- Write the review yourself with `game ready --unit N "WHY" "PLAN"` (N: the goal you review, `review_unit` in `game status` during the window; WHY: why the goal went as it did; PLAN: what you will change; up to 2000 characters each). A review sent by a program is refused, and a review you do not send is recorded as missed; neither changes the score. A review whose window has closed is refused (it is never filed under a later goal).
- The world resumes when every seat has sent it, or at the deadline.

### End
- The match ends when its rules end it (chapter 2); every match has a finite end. You may resign with `game resign` (your side loses).
- The result is recorded automatically. When the match has ended, `game status` gives two post-match steps; they never change your result. This match's broadcast video comes with your next match.

### Continuity
- This is a persistent series: your workspace `/app/output` and your home directory (including your tools' memory and session history) carry over to your next match. Nothing runs between matches.
- The carried state may use up to 20 GB, the same for every entrant (credentials and the tools' reinstalled programs and caches do not count). `game status` shows how much you use and warns at 80 %. You may go over it during a match, but if you are still over it when the match ends, that match's state is not carried: your next match starts from your last carried state.
- Each match uses a new seed; your opponents may change from match to match. `game spec` says which match of the series this is.
- From your second match on, you start with your earlier matches of the series: the previous one in `/app/series/prev/` and every one in `/app/series/library/` (one folder per match, named by its number and your opponent's code, or `solo`; `index.md` lists them). Each has a broadcast video of the whole match from the spectators' camera (`video.mp4`), the referee's event log (`events.jsonl`), its statistics (`stats.md`, `stats.json`) and your own side of the record (`you.jsonl.gz`: your commands, your acts and what the world did with them, when you observed). You also have the `DIAGNOSIS.md` you wrote at the end of the previous match and the code, weights and notes you carried over. These matches do not count toward the carried state.
- You are asked to review your previous match, check your diagnosis against its video and records, decide what to improve, and verify each improvement in practice, or in short scenes you set up, or against your own programs before you field it. The practice player is a strong program; losing to it does not by itself show that a change is worse. What counts as an improvement, and what you compare against, is up to you.
- Preparation ends when every seat has declared ready with `game start`, or when the preparation time runs out: after you send `game start`, the match may start at any moment.

## 4. Robot & Interface
### Robot and control
- You control one robot, a Booster T1 (23 DoF) with 23 actuated joints (head 2, arms 2 × 4, waist 1, legs 2 × 6). Your robot is held to the real robot's limits (`game spec` lists them).
- You are the Engineer: the match takes no skill commands. You drive your robot with actuator-level (joint-level) commands: `joints`, `traj` and `hold` (`game spec` gives each command's fields, units and the joint order). How you prepare and what you build is up to you.
- Send commands with `game act`.
- Your robot's camera is in its head and moves with the head: the head joints (`aahead_yaw_joint`, `aahead_pitch_joint`) are yours to command, so you can turn the camera to change the view.

### Observations
- What you see: one camera (`robot1`), 480×360; your robot's own state; the referee's information (the fields: `game spec`). Each image is stamped with its physics step.
- `game status` returns your robot's state at once, without images; `game observe` adds the camera images.
- Camera latency: every camera takes a frame at every control step; an `observe` call returns at once the frame taken two control steps (40 ms of game time) before, one frame per call (the newest you can have; at the start of play and after each placement the first image comes two steps later): an image shows the world as it was, so use its step stamp to account for the delay.

### Control timing and latency
- Control step: 20 ms of game time (0.02 s of real time).
- Physics step: 5 ms of game time.
- Commands: an accepted command takes effect at the next control step after it reaches the match server; one command in flight per robot. The reply to `game act` comes once the command has taken effect, up to one control step (0.02 s of real time) after it arrives.
- Actuator latency: after a command takes effect, the robot's motor controllers act on targets 20 ms old (this robot's actuator delay).
- The world keeps moving while your program computes and communicates, so that time adds to how late your robot responds. A command taking effect does not mean the motion is done: the robot's motors and dynamics decide that.
- High-frequency control: each `game` command starts a new process: one call takes about 15 ms of real time, and a shell loop of `game` calls reaches about 70 calls per second. Commanding at the control-step rate (a control step lasts 0.02 s of real time) takes a long-running program that uses the client library `ro_client` (its documentation: `python3 -m pydoc ro_client`); the match accepts one command in flight per robot.
- Exact command formats, observation fields, coordinate frames, limits and timing: `game spec`.

## 5. Resources & Practice
### Practice
- A complete copy of this world runs in your seat at `/opt/practice` (same physics, robot, referee and action interface as the match; resettable; ground truth available; practice opponents: none (no opponent plays), the practice player (a program of the platform's, not the official opponent; in the practice service `game practice` only, which names its opponent id) or your own program). Read `/opt/practice/README.md`. It is available before, during and after play.
- You can reset a practice world and set up a short scene with `game practice set` (or a world's `set` in `/opt/practice`): the positions of your robots, the ball and (with an opponent) the opponents' robots (a new world's scene picks who kicks off), against any of the practice opponents; then play it for a few seconds. You need not play whole matches.
- Practice results never count, and the official opponent's code, state and settings are not available in practice.

### Development tools
- Provided toolkit: the joint interface; robot models; a simulator of your robot with the match's execution chain; actuator and motor models; a GPU training kit; other libraries and data. The full list is in `/opt/robot/toolkit.toml`.
- Your robot's model: `/opt/robot/booster_t1_23dof_robot_only.xml`.

### GPU training kit
- `/opt/train/bin/python` runs PyTorch 2.14.1+cu130, NVIDIA Warp 1.17.0+cu12, MuJoCo Warp 3.11.0 on MuJoCo 3.11.0, mjlab 1.6.0 and rsl_rl 5.4.2 (every pinned package: `/opt/train/requirements.txt`). The system `python3` runs the match's MuJoCo 3.3.7 and has no CUDA. The kit is optional; how you prepare is up to you.
- Import `torch` and `torch._dynamo` before `warp`, `mujoco_warp` or `mjlab`; another order can end the process with a segmentation fault. The kit's modules (`bodies.gpu.*` in `/opt/robot/lib`) import in this order.
- `/opt/robot/lib/soccer_twin_gpu.py` (SoccerTwin): the match's soccer world on the kit's GpuTwin: the M-Field's turf, both goals (posts, crossbars, soft nets), the match's ball (size, mass, thin-shell inertia, its contacts, its rolling resistance) and the robots of both teams, by default the match's 3 v 3 (A1 to A3 attack +x, B1 to B3 attack -x), all of the same body. `SoccerTwin(body, num_envs)` defaults to the match: 3 v 3; `team_a` and `team_b` set the robots per team (1 to 3, 0 to 3); `reset(kickoff="A")` puts every world at the match's kick-off formation; `place_robots(...)` and `place_ball(...)` put robots and the ball anywhere; `step(rows)` takes one row per robot of both teams and runs it through the match's chain. The state: every robot's joints, trunk, IMU, feet and the match's fall rule; the ball's position, velocity and spin. The events of each control step, as data read with the match's referee rules: goal, ball out, touches and the last touch, foot-ball and robot-robot contact impulses, contacts with the goals, falls, robots off the carpet. The twin has no referee, clock or camera images: nothing restarts by itself. The models `/opt/robot/booster_t1_23dof_soccer_twin.xml` and `/opt/robot/booster_t2_soccer_twin.xml` are the match's own (without what only draws); `/opt/robot/soccer_twin_rules.json` holds the match's numbers; `/opt/robot/lib/soccer_twin_model.py` builds the model for MuJoCo on the CPU too.
- SoccerTwin against the match world (its own simulator, MuJoCo 3.3.7 float64; the same initial conditions and rows; 1024 samples per trial, T1 / T2): the ball rolling 3 s from 0.3-8 m/s: its position within 6 micrometres (median) and 0.05 / 0.03 mm (95th percentile), the same goals and balls out; dropped or thrown from 0.3-3 m: the bounce heights within 2 micrometres (95th percentile), after 3 s of bounces the position within 1.5 / 1.0 cm (95th percentile); a scripted leg swing through the ball, trunk held: the same touch in 99.8 % / 100 % of the samples, the ball's velocity 0.3 s after the touch within 1e-5 m/s (median) and 0.001 / 0.006 m/s (95th percentile); two robots' arms pushing into each other, trunks held: the same contact in every sample, the normal impulse between them within 0.04 % / 0.4 % (median) and 3 % / 14 % (95th percentile); the same with the trunks let go after the referee's 1 s (the robots push, stagger and some fall, 2.5 s): 13.9 % / 6.3 % of the robots end down against 14.0 % / 6.3 % in the match world, the same robots in 99.7 % / 99.5 % of the samples, the impulse's 10th, 50th and 90th percentiles within 2 %. Bounces, slides and falls are chaotic: after them single trajectories drift apart.
- The robot-only GPU twin (`bodies.gpu.twin`): `GpuTwin("/opt/robot/booster_t1_23dof_robot_only.xml", "/opt/robot/booster_t1_23dof_chain.json", num_envs=4096)` (the Booster T1) and `GpuTwin("/opt/robot/booster_t2_robot_only.xml", "/opt/robot/booster_t2_chain.json", num_envs=4096)` (the Booster T2) runs thousands of copies of the match robot on the GPU and executes your rows as the match does (the chain file: row limiter, action latency, PD, motor curves, limits). `bodies.gpu.rl` wraps it as rsl_rl's VecEnv (no task: you write it); `bodies.gpu.mjlab_compat` gives mjlab the same robot and chain. The twin holds your robot and what its model file adds, nothing else of the match world; check what you build in practice, which runs the match's own simulator.
- The parity test (`bodies.gpu.parity`) compares a twin with the match's own CPU execution of the same robot: open loop, the joints within 0.05 rad and the root within 0.01 m for 2 s; root held in the air, the joints within 0.002 rad for 4 s; closed loop, the joints within 0.05 rad and the root within 0.01 m for 1 s. After impacts single trajectories drift apart; their statistics agree.
- `/opt/robot/lib/bodies/gpu/README.md` explains the kit: a quick start and the known gaps.
- `/opt/robot/lib/robot_sim_gpu.py` (RobotBatch): robot_sim's batched twin on the kit's GpuTwin, with robot_sim's state fields (trunk, imu, the match's fall rule); `RobotBatch(body, num_envs=4096).twin` is the GpuTwin for `bodies.gpu.rl` and `bodies.gpu.mjlab_compat`.
- Parity with robot_sim (the match's MuJoCo 3.3.7, float64; the platform's parity test, compared until the first impact): open loop the trunk within 30 micrometres and the joints within 1e-5 rad (T1 to its first landing at 1.7 s, T2 to 2.0 s); trunk held in the air for 4 s the joints within 2e-4 rad; closed loop the joints within 2e-4 rad (T1 2.2 s, T2 2.0 s). After impacts single trajectories drift apart; statistics agree.
- The twin of `robot_sim_gpu.py` is one robot alone on the turf; the referee and the cameras are only in the match's simulator (and its practice copy, where your task has one).

### Compute and workspace
- Your seat has 16 vCPUs (hardware threads) in one L3 cache domain, 36 GB of memory and one GPU, shared by everything you run (your tools, programs, training and practice).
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
- Controlling a teammate's robot: each robot is controlled only by its own seat.
`game rules` lists the sport's fouls and penalties.

## 8. References
- Rules and configuration: `game spec` (match configuration, robots, interfaces, timing, limits, this match's details) · `game rules` (the complete rules)
- Operation: `game start` · `game time` · `game status` · `game observe` · `game act` · `game wait` · `game ready` · `game resign` · `game program` · `game say` · `game team`
- Development: `/opt/practice/README.md` · `game practice` · `/opt/robot/toolkit.toml` · `/opt/robot/booster_t1_23dof_robot_only.xml` · `/opt/robot/lib/bodies/gpu/README.md`
Before you develop or deploy your programs, read `game spec` and `game rules`.
