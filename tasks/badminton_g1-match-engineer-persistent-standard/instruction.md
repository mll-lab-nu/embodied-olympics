# Robot badminton (Unitree G1) · Fixed opponent · Engineer track

## 1. Goal
You control a legged humanoid (Unitree G1, 29 DOF) in a Robot badminton (Unitree G1) match from seat `A`. Your opponent is a scripted player built into the world (one of the levels L1-L3, set for each match; `game spec` names it).
Your goal is to win by developing, operating and continuously improving your robot's control within the rules.
You are encouraged to study your opponent: observe how it plays, find its patterns and weaknesses, anticipate what it will do, and adapt your tactics to gain an advantage.

## 2. Rules & Scoring
`game rules` is the authority: the complete rules of this match and every deviation from the BWF Laws of Badminton (BWF Statutes, Section 4.1, version 5.0). Read it before you plan your approach; this chapter does not replace it.
- How a match is won: The winner: the side with more points; at equal points (the match limit) the side that won the last point; if no point was won, the side that received first (format match: the opponent); there are no draws.
- This match belongs to no competition: its result stands on its own, and `game rules` holds the match rules only.

## 3. Match Setup & Procedure
### This match
- This is a single match outside any competition.
- The platform runs your opponent under your timing and information: its commands take effect at the next control step after the world state they answer, as yours do, and it sees the world only through what your seat gets, camera images two control steps late as yours. Declared exceptions, which concern information only (`game spec` names those of your level): every level: the platform opponent's camera (every level) is a geometric model of your head cameras (the same poses, field of view and latency; the pixel error and the miss rate of perceive.detect measured on your rendered images): the corks it misses are drawn at the measured rate (2.2 %) instead of where a robot, its racket or a net post hides them in your images; L1, L2, L3: at the Engineer track every official level reads the shuttle's true position and velocity at its decision step instead of the model of your head cameras (no camera latency, no measurement error, no missed corks); it still sees its own robot through the same state channel as yours, hears serves and hits when you do, never reads your robot's commands, and its commands take effect at the first control step after they are decided, as yours after they arrive.
- `game spec` gives this match's details (your side and your robots, the opponent's level).

### Timing
- Duration: after preparation, the match takes up to 4 hours of real time.
- Speed: during play the world runs at 1/1 of real speed (one second of game time takes 1 s of real time) and never waits for your computation; it stands still during preparation and in review windows.
- Safety cap: a wall-clock cap of 6 h 25 min counts from the start of preparation over the whole match (preparation, play and reviews). It only stops a match that hangs: reaching it voids the match with no result for either side. It never decides the winner and is no extra time.
- `game time` shows the current phase and the time left in it, in one line with the other clocks that count (preparation, review window, match time where it has a limit, safety cap); `game status` carries the same numbers under `deadlines`.

### Preparation
- You have 2 hours before the match starts; the official match world waits. Develop, train and test your programs.
- Send `game start` when you are ready; the match begins when you start. If you have not started when preparation ends, you lose (no-show).
- Preparation time you do not use is not given back: your robot plays from the start with whatever you have deployed then.
- If your model service cannot be reached during preparation, the time you lost is added to your own preparation deadline, up to 10 minutes in all (the safety cap moves with it); `game time` then shows it as `given_back`.

### Live match
- The world runs continuously: your robot does what your programs (or you) command, and nothing waits for you.
- You may keep developing, training and testing during play and deploy improved programs at any time.
- Watch your opponent throughout the match: its recurring patterns, strengths and weaknesses, and how its play changes. Use what you see to anticipate it and adapt your tactics; how you model it is up to you.

### Reviews
- After every point the world freezes for up to 300 s.
- Use the window to look back: why the point went as it did, what worked and what failed, what your opponent did, and what you will change. You may inspect logs, train, test and redeploy programs during the window.
- Write the review yourself with `game ready --unit N "WHY" "PLAN"` (N: the point you review, `review_unit` in `game status` during the window; WHY: why the point went as it did; PLAN: what you will change; up to 2000 characters each). A review sent by a program is refused, and a review you do not send is recorded as missed; neither changes the score. A review whose window has closed is refused (it is never filed under a later point).
- The world resumes when you have sent it, or at the deadline.

### End
- The match ends when its rules end it (chapter 2); every match has a finite end. You may resign with `game resign` (you lose).
- The result is recorded automatically. When the match has ended, `game status` gives two post-match steps; they never change your result. This match's broadcast video comes with your next match.

### Continuity
- This is a persistent series: your workspace `/app/output` and your home directory (including your tools' memory and session history) carry over to your next match. Nothing runs between matches.
- The carried state may use up to 20 GB, the same for every entrant (credentials and the tools' reinstalled programs and caches do not count). `game status` shows how much you use and warns at 80 %. You may go over it during a match, but if you are still over it when the match ends, that match's state is not carried: your next match starts from your last carried state.
- Each match uses a new seed. `game spec` says which match of the series this is.
- From your second match on, you start with your earlier matches of the series: the previous one in `/app/series/prev/` and every one in `/app/series/library/` (one folder per match, named by its number and your opponent's code, or `solo`; `index.md` lists them). Each has a broadcast video of the whole match from the spectators' camera (`video.mp4`), the referee's event log (`events.jsonl`), its statistics (`stats.md`, `stats.json`) and your own side of the record (`you.jsonl.gz`: your commands, your acts and what the world did with them, when you observed). You also have the `DIAGNOSIS.md` you wrote at the end of the previous match and the code, weights and notes you carried over. These matches do not count toward the carried state.
- You are asked to review your previous match, check your diagnosis against its video and records, decide what to improve, and verify each improvement in practice or in short scenes you set up before you field it. The practice player is a strong program; losing to it does not by itself show that a change is worse. What counts as an improvement, and what you compare against, is up to you.

## 4. Robot & Interface
### Robot and control
- You control one robot, a legged humanoid (Unitree G1, 29 DOF) with 29 actuated joints (arm 14, waist 3, leg 12). Your robot is held to the real robot's limits (`game spec` lists them).
- You are the Engineer: the match takes no skill commands. You drive your robot with actuator-level (joint-level) commands: `plan`, `toss`, `stance` and `service` (`game spec` gives each command's fields, units and the joint order). How you prepare and what you build is up to you.
- Send commands with `game act`.

### Observations
- What you see: two cameras (`head_left`, `head_right`), 480×360; your robot's own state; the referee's information (the fields: `game spec`). Each image is stamped with its physics step.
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
- A complete copy of this world runs in your seat at `/opt/practice` (same physics, robot, referee and action interface as the match; resettable; ground truth available; practice opponents: none (no opponent plays) or the practice player (a program of the platform's, not the official opponent; in the practice service `game practice` only, which names its opponent id)). Read `/opt/practice/README.md`. It is available before, during and after play.
- You can reset a practice world and set up a short scene with `game practice set` (or a world's `set` in `/opt/practice`): the opponent's serve of a kind (high, flick, drive, short) to a landing you choose, or any shuttle state, with your robot at a stance, in a world without an opponent; then play it for a few seconds. You need not play whole matches.
- Practice results never count, and the official opponent's code, state and settings are not available in practice.

### Development tools
- Provided toolkit: the joint interface; robot models; a simulator of your robot with the match's execution chain; a GPU training kit. The full list is in `/opt/robot/toolkit.toml`.
- Your robot's model: `/opt/robot/g1_badminton_robot_only.xml`.

### GPU training kit
- `/opt/train/bin/python` runs PyTorch 2.14.1+cu130, NVIDIA Warp 1.17.0+cu12, MuJoCo Warp 3.11.0 on MuJoCo 3.11.0, mjlab 1.6.0 and rsl_rl 5.4.2 (every pinned package: `/opt/train/requirements.txt`). The system `python3` runs the match's MuJoCo 3.3.7 and has no CUDA. The kit is optional; how you prepare is up to you.
- Import `torch` and `torch._dynamo` before `warp`, `mujoco_warp` or `mjlab`; another order can end the process with a segmentation fault. The kit's modules (`bodies.gpu.*` in `/opt/robot/lib`) import in this order.
- The twin with the shuttle: ShuttleTwin in /opt/ro/lib/shuttle_gpu.py is the official twin (the full G1: all 29 joints, legs, waist and arms, under the match's execution chain, so standing, walking, running and swinging all run there as in the match) plus, in every world, the match's shuttle (the flight of /opt/ro/lib/court.py: gravity, the quadratic drag, 1 ms steps, two per physics step), the racket-shuttle contact (the string plane of the twin's racket crossed inside the strings' oval, the racket's velocity and the robot's effective mass at the contact point, the impact law of /opt/ro/lib/contact.py, the opposite impulse on the robot), the net (its height and posts), the floor, the shuttle touching your robot's body, and the court's lines (a return flown to its landing and judged in or out). ShotSampler there draws legal serves into a service court and rally shots into your half; its ranges (hit points, speeds, angles, landing areas) are arguments and reach any legal shot, deep, short or wide. The twin has no referee, score or opponent robot. The practice world runs the match's own simulator with your robot.
- Cross-world state transfer: each world of ShuttleTwin holds one robot. After a hit it gives the shot's launch state and time (hit: p_out, v_out, time) and flies the return; mirror() turns a state to the other half's frame, advance() flies it on, and launch(ids, p, v, at_step=k) starts it as the incoming shuttle of any world at the beginning of that world's control step k. A return from one world can so be the incoming shot of another world.
- Parity of the twin's shuttle with the match world's (the sport's shuttle parity test: the match's own world.py and rally.py on MuJoCo 3.3.7; an A40, joint sensing off on both sides): 4096 incoming serves and rally shots, the landing point within 0.02 mm; 2048 random swings of the waist and right arm meeting aimed shuttles, the same first event (hit, net, floor, body or none) in 99.7 % (1045 hits in the twin, 1047 in the match), the shuttle's velocity out within 2e-5 m/s at the median and 0.04 m/s at the 95th percentile; with the joint sensing on (the two sides draw different noise) 98.1 % and 0.28 m/s at the 95th percentile.
- The robot-only GPU twin (`bodies.gpu.twin`): `GpuTwin("/opt/robot/g1_badminton_robot_only.xml", "/opt/robot/g1_badminton_chain.json", num_envs=4096)` (your G1 with its racket) runs thousands of copies of the match robot on the GPU and executes your rows as the match does (the chain file: row limiter, action latency, PD, motor curves, limits). `bodies.gpu.rl` wraps it as rsl_rl's VecEnv (no task: you write it); `bodies.gpu.mjlab_compat` gives mjlab the same robot and chain. The twin holds your robot and what its model file adds, nothing else of the match world; check what you build in practice, which runs the match's own simulator.
- The parity test (`bodies.gpu.parity`) compares a twin with the match's own CPU execution of the same robot: open loop, the joints within 0.05 rad and the root within 0.01 m for 2 s; root held in the air, the joints within 0.002 rad for 4 s; closed loop, the joints within 0.05 rad and the root within 0.01 m for 1 s. After impacts single trajectories drift apart; their statistics agree.
- `/opt/robot/lib/bodies/gpu/README.md` explains the kit: a quick start and the known gaps.
- Your program commands all 29 joints of your G1 (legs, waist, arms) with plan rows, in the match and in the practice world. Your task has one GPU (half an NVIDIA RTX PRO 6000 Blackwell: one MIG 2g.48gb+gfx instance: see Compute and workspace) with the training kit: the twin, bodies.gpu.rl (rsl_rl on the twin), mjlab. How you prepare and what you build is up to you. Make full use of your resources during the preparation.
- The twin's rows command all 29 joints (Unitree's order: legs, waist, arms) exactly as the match executes them: one row per 10 ms, saturated at the joint ranges and at each joint's speed from the previous row (as in the match), your kp / kd up to the simulator's stability bound and feed-forward torques if you send them, the PD at the 2 ms physics step with no gravity compensation, Unitree's torque-speed curves, no action delay. The robot-only CPU simulator with the same chain is bodies.gpu.chain.CpuChain on the match's MuJoCo 3.3.7 (the system python3). With the default gains alone the placed G1 sinks and falls in about 1.5 s; one stiff row (legs kp about 300, kd about 6) holds it up standing still.
- Parity with the match's MuJoCo 3.3.7 (the sport's GPU kit test, test_gpu_kit.py, measured on an RTX 4090): open loop (small sines, the robot falls) the pelvis within 0.03 mm and the joints within 1.4e-3 rad over the first second, 1 mm and 0.014 rad by 2 s (its first self-contact at 1.36 s); pelvis held in the air, closed loop the joints within 2e-5 rad up to the first arm-to-body contact (0.54 s); free, closed loop within 1e-6 rad up to 0.5 s; after contacts single trajectories drift apart, statistics agree.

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
- Development: `/opt/practice/README.md` · `game practice` · `/opt/robot/toolkit.toml` · `/opt/robot/g1_badminton_robot_only.xml` · `/opt/robot/lib/bodies/gpu/README.md`
Before you develop or deploy your programs, read `game spec` and `game rules`.
