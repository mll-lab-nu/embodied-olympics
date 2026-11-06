# Billiards (G1) · Duel · Engineer track

## 1. Goal
You control a legged humanoid (Unitree G1, 29 DOF) in a Billiards (G1) match from your seat (`$SEAT`). Your opponent is another AI agent, with the same robot as yours.
Your goal is to win by developing, operating and continuously improving your robot's control within the rules.
You are encouraged to study your opponent: observe how it plays, find its patterns and weaknesses, anticipate what it will do, and adapt your tactics to gain an advantage.

## 2. Rules & Scoring
`game rules` is the authority: the complete rules of this match and every deviation from the WPA Rules of Play, section 4 (8-Ball) with the general rules (section 1) and fouls (section 3). Read it before you plan your approach; this chapter does not replace it.
- How a match is won: The winner: the rack is won by potting the 8 legally in the called pocket after clearing your group and lost by an illegal 8 (before your group is cleared, in a pocket not called, on a foul, off the table); at the 60-shot limit the player with fewer balls left in its group wins (an open table counts as 7); if level, the player with more chess-clock time left (eightball: the scripted opponent's clock never runs, so a tie goes to it); if the clocks are equal too, (last resort, not from the rulebook) the player who did not break; there are no draws.
- This match belongs to no competition: its result stands on its own, and `game rules` holds the match rules only.

## 3. Match Setup & Procedure
### This match
- This is a single match outside any competition.
- Your opponent's pseudonym for this match is in `game spec`.
- `game spec` gives this match's details (your side and your robots).

### Timing
- Turns: you move on your turn; your chess clock (105 minutes) runs only on your turn. Nothing moves while you think.
- Safety cap: a wall-clock cap of 6 h 44 min counts from the start of preparation over the whole match (preparation, play and reviews). It only stops a match that hangs: reaching it voids the match with no result for either side. It never decides the winner and is no extra time.
- `game time` shows the current phase and the time left in it, in one line with the other clocks that count (preparation, your review window, both chess clocks, safety cap); `game status` carries the same numbers under `deadlines` (your chess clock as `clock_left_s`).

### Preparation
- You have 2 hours before the match starts; the official match world waits. Develop, train and test your programs.
- Send `game start` when you are ready; the match begins when every seat has started. If you have not started when preparation ends, your side loses (no-show).
- Preparation time you do not use is not given back: your robot plays from the start with whatever you have deployed then.
- If your model service cannot be reached during preparation, the time you lost is added to your own preparation deadline, up to 10 minutes in all (the safety cap moves with it); `game time` then shows it as `given_back`.

### Live match
- Play goes turn by turn; on your turn you (or your program) choose the action.
- You may keep developing, training and testing during play and deploy improved programs at any time.
- Watch your opponent throughout the match: its recurring patterns, strengths and weaknesses, and how its play changes. Use what you see to anticipate it and adapt your tactics; how you model it is up to you.

### Reviews
- After each of your actions, think about why it went as it did and write the review yourself with `game ready "WHY" "PLAN"` (PLAN: what you will change; up to 2000 characters each). Play goes on when it is recorded, and your clock runs until then.

### End
- The match ends when its rules end it (chapter 2); every match has a finite end. You may resign with `game resign` (your side loses).
- The result is recorded automatically. When the match has ended, `game status` gives two post-match steps; they never change your result. This match's broadcast video comes with your next match.

### Continuity
- This is a persistent series: your workspace `/app/output` and your home directory (including your tools' memory and session history) carry over to your next match. Nothing runs between matches.
- The carried state may use up to 20 GB, the same for every entrant (credentials and the tools' reinstalled programs and caches do not count). `game status` shows how much you use and warns at 80 %. You may go over it during a match, but if you are still over it when the match ends, that match's state is not carried: your next match starts from your last carried state.
- Each match uses a new seed; your opponent may change from match to match. `game spec` says which match of the series this is.
- From your second match on, you start with your earlier matches of the series: the previous one in `/app/series/prev/` and every one in `/app/series/library/` (one folder per match, named by its number and your opponent's code, or `solo`; `index.md` lists them). Each has a broadcast video of the whole match from the spectators' camera (`video.mp4`), the referee's event log (`events.jsonl`), its statistics (`stats.md`, `stats.json`) and your own side of the record (`you.jsonl.gz`: your commands, your acts and what the world did with them, when you observed). You also have the `DIAGNOSIS.md` you wrote at the end of the previous match and the code, weights and notes you carried over. These matches do not count toward the carried state.
- You are asked to review your previous match, check your diagnosis against its video and records, decide what to improve, and verify each improvement in practice, or in short scenes you set up, or against your own programs before you field it. The practice player is a strong program; losing to it does not by itself show that a change is worse. What counts as an improvement, and what you compare against, is up to you.
- Preparation ends when both seats have declared ready with `game start`, or when the preparation time runs out: after you send `game start`, the match may start at any moment.

## 4. Robot & Interface
### Robot and control
- You control one robot, a legged humanoid (Unitree G1, 29 DOF). Your robot is held to the real robot's limits (`game spec` lists them).
- You are the Engineer: the match takes no skill commands. You drive your robot with actuator-level commands: `stroke` (`game spec` gives each command's fields and units). How you prepare and what you build is up to you.
- Send commands with `game act`.

### Observations
- What you see: one camera (`head`), 1280×720; the head camera is the real G1's Intel RealSense D435i colour camera (69.4 x 42.5 deg), fixed on the trunk where the real robot has it, tilted 47.6 deg down: the G1 has no neck, so your robot looks elsewhere by where it stands and by turning its waist or leaning its trunk (a look's q); your robot's own state; the referee's information (the fields: `game spec`). Each image is stamped with its physics step.
- `game status` returns your robot's state at once, without images; `game observe` adds the camera images.

### Control timing and latency
- Control: one action at a time, on your turn.
- Exact command formats, observation fields, coordinate frames, limits and timing: `game spec`.

## 5. Resources & Practice
### Practice
- A complete copy of this world runs in your seat at `/opt/practice` (same physics, robot, referee and action interface as the match; resettable; ground truth available; practice opponents: your own program or the practice player (a program of the platform's, not the official opponent; in the practice service `game practice` only, which names its opponent id)). Read `/opt/practice/README.md`. It is available before, during and after play.
- You can reset a practice world and set up a short scene with `game practice set` (or a world's `set` in `/opt/practice`), against any of the practice opponents; then play on from there. You need not play whole matches.
- Practice results never count, and the official opponent's code, state and settings are not available in practice.

### Development tools
- Provided toolkit: the joint interface; robot models; a simulator of your robot with the match's execution chain; actuator and motor models; kinematics libraries; a GPU training kit; other libraries and data. The full list is in `/opt/robot/toolkit.toml`.

### GPU training kit
- `/opt/train/bin/python` runs PyTorch 2.14.1+cu130, NVIDIA Warp 1.17.0+cu12, MuJoCo Warp 3.11.0 on MuJoCo 3.11.0, mjlab 1.6.0 and rsl_rl 5.4.2 (every pinned package: `/opt/train/requirements.txt`). The system `python3` runs the match's MuJoCo 3.3.7 and has no CUDA. The kit is optional; how you prepare is up to you.
- Without a GPU the kit runs on the CPU: torch on the CPU and MuJoCo Warp on Warp's CPU device, much slower.
- Import `torch` and `torch._dynamo` before `warp`, `mujoco_warp` or `mjlab`; another order can end the process with a segmentation fault. The kit's modules (`bodies.gpu.*` in `/opt/robot/lib`) import in this order.
- The official GPU twin (`bodies.gpu.twin`): `GpuTwin("/opt/robot/g1_twin.xml", "/opt/robot/g1_chain.json", num_envs=4096)` (the Unitree G1) runs thousands of copies of the match robot on the GPU and executes your rows as the match does (the chain file: row limiter, action latency, PD, motor curves, limits). `bodies.gpu.rl` wraps it as rsl_rl's VecEnv (no task: you write it); `bodies.gpu.mjlab_compat` gives mjlab the same robot and chain. The twin holds your robot and what its model file adds, nothing else of the match world; check what you build in practice, which runs the match's own simulator.
- The parity test (`bodies.gpu.parity`) compares a twin with the match's own CPU execution of the same robot: open loop, the joints within 0.05 rad and the root within 0.01 m for 2 s; root held in the air, the joints within 0.002 rad for 4 s; closed loop, the joints within 0.05 rad and the root within 0.01 m for 1 s. After impacts single trajectories drift apart; their statistics agree.
- `/opt/robot/lib/bodies/gpu/README.md` explains the kit: a quick start and the known gaps.
- This seat has no GPU, so the kit runs on Warp's CPU device: pass device="cpu" to GpuTwin and to the parity test (--device cpu; their default is cuda:0, and without a GPU it ends in ValueError: Invalid device identifier); StrokeTwin in /opt/robot/stroke_gpu.py takes the CPU itself. Measured in this seat's image on 4 vCPUs: GpuTwin, 64 worlds, about 61 robot control steps per second; StrokeTwin, 8 worlds, about 37 robot control steps per second, so about 32 s of computing for 1.5 s of stroke in the 8 worlds.
- The twin's rows command all 29 joints (legs, waist, arms; Unitree's order) as your stroke's rows do: one row per 10 ms control step held over the 1 ms physics steps, the joint ranges and speed limits (saturated in the twin; the match refuses such a stroke), your qd, tau and kp / kd as the stroke's columns (kp / kd up to the simulator's stability bound; a stroke without them: stage.READY_GAINS, as the match), Unitree's torque-speed curves and URDF torques, the PD's damping implicit; no action latency (a plan's first row acts at the next control step); no joint sensing noise; the rest pose is the carry posture of the hand and cloth bridges (stage.carry('hand'); the rest's differs in the left arm: stage.carry('rest')).
- The twin is your robot alone on the match's floor: no cue in the right hand (the match's cue weighs 0.567 kg, more with an extender, held at the right wrist by a pivot, in a sleeve until it lies in the bridge's V), no bridge or rest in the left (welded to the wrist: 0.05 kg, the rest 0.25 kg), no table, rails or balls (nothing to lean on or to touch), and no stroke measurement. The stroke twin below adds all of them.
- The stroke twin: StrokeTwin in /opt/robot/stroke_gpu.py is the official twin plus, in every world, the stroke scene the match builds (stage.world_xml: the cue in the right hand with its pivot and the sleeve's ring, the hand's V block or the rest in the left, the 7-ft table with its bed and rails to lean on or bump into, the 16 balls at the positions you give), placed as the match places a stroke (World.place: CARRY at your stance, the grip loosened, the plan interval held at READY_GAINS) and run as the match runs it (World.run: the finger closing over the seated cue, the ring opening, your rows through the chain). A world ends where the dome of the cue tip meets the cue ball, with the match's measurement there (V0, phi, theta, a, b, in_groove, the bridge's load) and the stroke's fouls in eightball.stroke_fault's order (a ball touched by the robot, its cue or its bridge; no contact within the time limit or a fall; the cue not in the V; the bridge not bearing on the table). Events only, no rewards. One bridge and extender per StrokeTwin. On an RTX PRO 6000 (the whole card) 1024 worlds run 34 000 control steps per second, 4096 worlds 81 000, 8192 worlds 104 000 (each control step 10 physics steps with the touch checks).
- The table batch: TableBatch in /opt/robot/table_batch.py plays shots by the match's own table and rules (the sandbox copy /opt/robot/eightball.py: pooltool 0.6.0, Game.check and Game.shoot with your stroke's measurement as the robot's, the execution scatter of the shot's number) in a pool of CPU processes of the table's Python (/opt/table/bin/python, the simulator's stack): each shot's first ball hit, balls potted, pockets, foul, call made, group, who is on turn and with what ball in hand, and the game state after it. It also gives the match's racks and legal tables of resting balls (layouts: how many balls, which ones, areas for them and for the cue ball as arguments; every table legal by the match's placement rules). On 8 CPU processes 60 shots take about 4.5 s; its first start compiles pooltool's kernels (about 30 s) unless the seat's build cache is there.
- Parity of the stroke twin with the match's stroke stage (seat/stroke_parity.py, the sport's GPU kit test: the same stroke commands from the same ready pose; 15 strokes of our reference on the public cases, 10 with the rest, 3 with the hand, 2 on the cloth, each in 8 worlds; an RTX PRO 6000, the kit 0.2.0): contact in all and the same foul in all; the contact time within 0.19 ms at the median and 2.6 ms at most; at contact V0 within 0.1 % (median) and 0.64 % (95th percentile), phi within 0.018 / 0.084 deg, theta within 0.006 / 0.085 deg, a and b within 0.013 / 0.065 ball radii, the bridge's load within 0.06 / 0.41 N; over the stroke (95th percentile) the joints within 0.014 rad, the pelvis within 1.9 mm, the tip's dome within 3.8 cm and the cue's axis within 2.4 deg (both the largest for one hand-bridge stroke while the cue settled into the V). Played on the table from the same game state, the shot's events agree in 93 % (112 of 120); the cue ball comes to rest 1.8 cm apart at the median. The disagreements are grazes and shots at a rule's edge: the cue ball just missing or just reaching a ball or a cushion.
- Parity with the match's MuJoCo 3.3.7 (the sport's GPU kit test, test_gpu_kit.py; the CPU chain steps the arbiter's plan bit for bit, with and without qd, tau, kp, kd; an RTX 4090, NVIDIA driver 595, the kit 0.2.0): up to the first impact (a foot set down again at 0.22 s) the joints within 1e-6 rad and the pelvis within 0.3 micrometres open and closed loop; with the pelvis held in the air the joints within 1e-6 rad over the whole 4 s. Over the whole 4 s free, where the robot falls on both sides alike (the pelvis drops 0.63-0.65 m on both), the joints differ by up to 0.33 rad and the pelvis by up to 2.4 cm: after impacts single trajectories drift apart; statistics agree.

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
- Reading the match world's internals or hidden state, the other seat's environment, programs or files, or an opponent's hidden settings, other than through `game` (ground truth in your practice worlds is yours to use).
- Interfering with the match service, the referee, the scoring, the clock, the other seat or the platform.
- Having a program write or send your reviews.
`game rules` lists the sport's fouls and penalties.

## 8. References
- Rules and configuration: `game spec` (match configuration, robots, interfaces, timing, limits, this match's details) · `game rules` (the complete rules)
- Operation: `game start` · `game time` · `game status` · `game observe` · `game act` · `game wait` · `game ready` · `game resign` · `game program`
- Development: `/opt/practice/README.md` · `game practice` · `/opt/robot/toolkit.toml` · `/opt/robot/lib/bodies/gpu/README.md`
Before you develop or deploy your programs, read `game spec` and `game rules`.
