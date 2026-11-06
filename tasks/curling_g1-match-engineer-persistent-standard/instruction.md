# Curling (G1) · Fixed opponent · Engineer track

## 1. Goal
You control a legged humanoid (Unitree G1, 29 DOF) in a Curling (G1) match from seat `A`. Your opponent is a scripted player built into the world (one of the levels L1-L4, set for each match; `game spec` names it).
Your goal is to win by developing, operating and continuously improving your robot's control within the rules.
You are encouraged to study your opponent: observe how it plays, find its patterns and weaknesses, anticipate what it will do, and adapt your tactics to gain an advantage.

## 2. Rules & Scoring
`game rules` is the authority: the complete rules of this match and every deviation from the World Curling, The Rules of Curling and Rules of Competition. Read it before you plan your approach; this chapter does not replace it.
- How a match is won: The winner: the higher total after 4 ends wins; if level, extra ends are played until a team scores, at most 3; if still level, the player with more chess-clock time left wins (match format: the scripted team's clock never runs, so a tie goes to it); if the clocks are equal too, (last resort, not from the rulebook) the player who had the hammer in end 1; there are no draws.
- This match belongs to no competition: its result stands on its own, and `game rules` holds the match rules only.

## 3. Match Setup & Procedure
### This match
- This is a single match outside any competition.
- The platform runs your opponent under your information: it acts on its turn and sees the world only through what your seat gets. Declared exceptions, which concern information only (`game spec` names those of your level): every level: the scripted team (every level) acts only on its own turn of the turn protocol and its throw takes effect at once, as your deliver does on yours (no action delay or latency for either side); it decides one throw from the stones at rest and that throw runs through the same G1 delivery as yours, so there is no timing to compare; L1, L2, L3, L4: the scripted team (levels 1-4) reads the true stone positions and the true ice scale kd (D8): you get the two cameras (house, head) and the house image after each of your throws, and learn the ice from your own throws; a difficulty lever of the levels, as a home team knows its own ice; L4: the BOSS (level 4) also reads its own execution scatter's draw before each of its throws and cancels it, and the deliver commands you sent in this match (the spins you use) (D11); you never see its scatter, its commands or its program.
- `game spec` gives this match's details (your side and your robots, the opponent's level).

### Timing
- Turns: you move on your turn; your chess clock (60 minutes) runs only on your turn. Nothing moves while you think.
- Safety cap: a wall-clock cap of 3 h 33 min counts from the start of preparation over the whole match (preparation, play and reviews). It only stops a match that hangs: reaching it voids the match with no result for either side. It never decides the winner and is no extra time.
- `game time` shows the current phase and the time left in it, in one line with the other clocks that count (preparation, your review window, both chess clocks, safety cap); `game status` carries the same numbers under `deadlines` (your chess clock as `clock_left_s`).

### Preparation
- You have 2 hours before the match starts; the official match world waits. Develop, train and test your programs.
- Send `game start` when you are ready; the match begins when you start. If you have not started when preparation ends, you lose (no-show).
- Preparation time you do not use is not given back: your robot plays from the start with whatever you have deployed then.
- If your model service cannot be reached during preparation, the time you lost is added to your own preparation deadline, up to 10 minutes in all (the safety cap moves with it); `game time` then shows it as `given_back`.

### Live match
- Play goes turn by turn; on your turn you (or your program) choose the action.
- You may keep developing, training and testing during play and deploy improved programs at any time.
- Watch your opponent throughout the match: its recurring patterns, strengths and weaknesses, and how its play changes. Use what you see to anticipate it and adapt your tactics; how you model it is up to you.

### Reviews
- After each of your actions, think about why it went as it did and write the review yourself with `game ready "WHY" "PLAN"` (PLAN: what you will change; up to 2000 characters each). Play goes on when it is recorded, and your clock runs until then.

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
- You control one robot, a legged humanoid (Unitree G1, 29 DOF) with 29 actuated joints (arms 2 × 7, waist 3, legs 2 × 6). Your robot is held to the real robot's limits (`game spec` lists them).
- You are the Engineer: the match takes no skill commands. You drive your robot with actuator-level (joint-level) commands: `deliver` (`game spec` gives each command's fields, units and the joint order). How you prepare and what you build is up to you.
- Send commands with `game act`.

### Observations
- What you see: two cameras (`house`, `head`); the head camera is the real G1's Intel RealSense D435i colour camera (69.4 x 42.5 deg), fixed on the trunk where the real robot has it, tilted 47.6 deg down on the trunk: the G1 has no neck; your robot stands ready in the hack whenever you observe, its trunk leaned back 0.52 rad at the waist so that the camera faces down the sheet (17.8 deg down): it shows the sheet from about 1.5 m ahead to the far end, the far house 38 m away as a thin band near the image's top (about 46 x 2 pixels); the house camera shows the far house from above; your robot's own state; the referee's information (the fields: `game spec`). Each image is stamped with its physics step.
- `game status` returns your robot's state at once, without images; `game observe` adds the camera images.

### Control timing and latency
- Control: one action at a time, on your turn.
- Exact command formats, observation fields, coordinate frames, limits and timing: `game spec`.
- One request's JSON body may be up to 256 KiB (`game spec`: request_limits.body_max_kib); a larger one is refused.

## 5. Resources & Practice
### Practice
- A complete copy of this world runs in your seat at `/opt/practice` (same physics, robot, referee and action interface as the match; resettable; ground truth available; practice opponents: none (no opponent plays) or the practice player (a program of the platform's, not the official opponent; in the practice service `game practice` only, which names its opponent id)). Read `/opt/practice/README.md`. It is available before, during and after play.
- You can reset a practice world and set up a short scene with `game practice set` (or a world's `set` in `/opt/practice`), against any of the practice opponents; then play on from there. You need not play whole matches.
- Practice results never count, and the official opponent's code, state and settings are not available in practice.

### Development tools
- Provided toolkit: the deliver interface; robot models; a simulator of your robot with the match's execution chain; actuator and motor models; kinematics libraries; a GPU training kit; other libraries and data. The full list is in `/opt/robot/toolkit.toml`.
- Your robot's model: `/opt/robot/robot_only.xml`.

### GPU training kit
- `/opt/train/bin/python` runs PyTorch 2.14.1+cu130, NVIDIA Warp 1.17.0+cu12, MuJoCo Warp 3.11.0 on MuJoCo 3.11.0, mjlab 1.6.0 and rsl_rl 5.4.2 (every pinned package: `/opt/train/requirements.txt`). The system `python3` runs the match's MuJoCo 3.3.7 and has no CUDA. The kit is optional; how you prepare is up to you.
- Without a GPU the kit runs on the CPU: torch on the CPU and MuJoCo Warp on Warp's CPU device, much slower.
- Import `torch` and `torch._dynamo` before `warp`, `mujoco_warp` or `mjlab`; another order can end the process with a segmentation fault. The kit's modules (`bodies.gpu.*` in `/opt/robot/lib`) import in this order.
- The official GPU twin (`bodies.gpu.twin`): `GpuTwin("/opt/robot/g1_twin.xml", "/opt/robot/g1_chain.json", num_envs=4096)` (the Unitree G1) runs thousands of copies of the match robot on the GPU and executes your rows as the match does (the chain file: row limiter, action latency, PD, motor curves, limits). `bodies.gpu.rl` wraps it as rsl_rl's VecEnv (no task: you write it); `bodies.gpu.mjlab_compat` gives mjlab the same robot and chain. The twin holds your robot and what its model file adds, nothing else of the match world; check what you build in practice, which runs the match's own simulator.
- The parity test (`bodies.gpu.parity`) compares a twin with the match's own CPU execution of the same robot: open loop, the joints within 0.05 rad and the root within 0.01 m for 2 s; root held in the air, the joints within 0.002 rad for 4 s; closed loop, the joints within 0.05 rad and the root within 0.01 m for 1 s. After impacts single trajectories drift apart; their statistics agree.
- `/opt/robot/lib/bodies/gpu/README.md` explains the kit: a quick start and the known gaps.
- This seat has no GPU, so the kit runs on Warp's CPU device: pass device="cpu" to GpuTwin (its default is cuda:0); CurlingTwin and Sheet in /opt/robot/lib/curling_gpu.py take the CPU themselves. Measured in this seat's image: CurlingTwin, 8 worlds on 4 vCPUs, about 37 s of computing per delivery; Sheet, 256 worlds on 2 vCPUs, about 460 stones to rest per second; /opt/robot/lib/slide.py's Rehearsal (the match's MuJoCo), one delivery in about 0.8 s on one process.
- The twin's rows command the 17 upper-body joints (waist 3, left arm 7, right arm 7; Unitree's order) as your plan does, one row per 10 ms control step held over the 1 ms physics steps: one 20 ms row of your plan is two twin rows, the half-way target then the row, the rows' slope as the velocity target (as the match passes it); the joint ranges and speed limits (saturated in the twin; the match refuses such a plan), your kp / kd up to the simulator's stability bound (a plan without them: the platform's gains, as the match), feed-forward torques (no gravity compensation on your joints), Unitree's torque-speed curves and URDF torques, the PD's damping implicit, the PD on the joint sensors' readings; no action latency (a row acts at its control step).
- The legs are the platform's lock, held as the match holds them: the slide pose's leg targets at kp 1000 N m/rad, kd 20 N m s/rad, plus the settle's feed-forward torques (folded into the chain's hold target: hold_q = target + feed-forward / 1000, the same torque). The rest pose is the settled start of every delivery and base_z its pelvis height; reset the twin with its pelvis orientation too (the quaternion in the first 7 numbers of /opt/robot/delivery.xml's keyframe start), else the robot starts upright in the slide pose's lunge.
- The twin is your robot alone on the match's ice: no stone (the match's weighs 19.96 kg and is held by a floating grip that passes horizontal force and yaw torque only), no push (the match pushes every body of robot and stone alike by your accel rows), no ice friction (the match applies Coulomb friction, mu 0.01, at the slider soles and the palm pad as forces: on the twin's ice they slide without friction), no hog line, no referee. The twin with the stone below adds all of these.
- The twin with the stone: CurlingTwin in /opt/robot/lib/curling_gpu.py is the official twin of /opt/robot/curling_twin.xml (the delivery's own world: the ice, your G1 with its palm pad, the stone with its running band and floating grip, the hold weld; keyframe start: settled in the hack) under the same execution chain, with the match's delivery in every world: reset(accel, angle, release_s, start_x, k0) turns and moves robot and stone as the match does, the push, the hold until your release (release_s, or release(ids) at the next 1 ms step), the ice's Coulomb friction from the contact forces at every slider contact, the faults (a fall, the near hog line, a stone stopped still held, faster than 3.35 m/s, a touch of the moving stone in the 1 s after the release) and the release's state (x, y, speed, direction, yaw rate, the spin rule). Before your plan starts the body holds the pose with its servo gains and gravity compensation, as in the match. A delivery that ends without a fault goes on to that world's sheet: Sheet runs /opt/robot/lib/curling.py's ice and rules (the ice scale kd, the curl, stone-stone impulses, the side, back and far hog lines, the five-rock rule) to rest, in float64, and score() is the end's score. LayoutSampler places stones at rest in play for each world. Events only: what counts as good is yours.
- Not the match in the twin with the stone: float32 for the delivery; the ice does not collide with the stone's granite and handle (they touch the ice in the match only when a fall tips the stone); after the release a mocap copy of the handle follows the stone so that a touch by your hand still counts (it pushes your hand, not the stone); no turns, no other robot, no match clock: the other team's stones are placed (Sheet.place, LayoutSampler), and the ice scale kd is yours to set (the match draws it from curling.KD_RANGE and never shows it).
- Parity of the twin with the stone and the match's own code (the sport's parity test: the match's delivery and /opt/robot/lib/curling.py on MuJoCo 3.3.7; an RTX PRO 6000 Blackwell, the kit 0.2.0; joint sensing off on both sides): 1024 random deliver commands (pushes of 1.6-3.4 m/s, angles within 4 deg, releases from 6 m to past the near hog line, no plan, arm turns, sines on the waist and the left arm, scaled gains, 426 with a turn still running at the release), the same fault in all 1024 (297 falls, 63 hog-line faults, 52 touches, 612 clean releases, 309 of them spins), the same spin in all 612, the release speed within 6e-5 m/s at the 95th percentile (4e-4 m/s at most), the release point within 0.02 mm (0.05 mm at most), the yaw rate within 1.3e-4 rad/s; robot and stone within 0.014 mm up to the release at the 95th percentile. With the joint sensing on (the two sides draw different noise) 1024 more: the same fault in all, the same spin in 99.8 %, the speed within 1.5e-3 m/s and the yaw rate within 0.013 rad/s at the 95th percentile. The sheet: 8192 random layouts and throws (4041 stone-stone collisions, 8540 removals, 193 five-rock violations), every stone's rest within 1.3e-10 m and every event and score the same.
- Parity with the match's MuJoCo 3.3.7 (the sport's test_gpu_kit.py; the CPU chain steps the match's controller bit for bit, with the legs' feed-forward to 1e-13 rad, the rounding of the folded sum; an RTX 4090, NVIDIA driver 595, the kit 0.2.0): the parity test starts the robot upright in its delivery pose on the frictionless ice, where it tips over at once; up to the first impact (0.35-0.37 s) the joints within 1.5e-3 rad and the pelvis within 1.4 mm open and closed loop; with the pelvis held in the air the joints within 1.2e-6 rad up to the first self-contact (1.37 s). Over the whole 4 s, where the robot falls on both sides alike (the pelvis drops 0.25-0.34 m on both), the joints differ by up to 0.13 rad and the pelvis by up to 3.1 cm: after impacts single trajectories drift apart; statistics agree. The twin's joint sensing noise has the match's standard deviations within 0.5 %.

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
- Your seat stays in the match until it ends, whether or not your own session is still running; on your turn, only you (or a program you started) can act.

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
- Development: `/opt/practice/README.md` · `game practice` · `/opt/robot/toolkit.toml` · `/opt/robot/robot_only.xml` · `/opt/robot/lib/bodies/gpu/README.md`
Before you develop or deploy your programs, read `game spec` and `game rules`.
