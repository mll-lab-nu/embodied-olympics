# Billiards (G1) · Fixed opponent · Engineer track

## 1. Goal
You control a legged humanoid (Unitree G1, 29 DOF) in a Billiards (G1) match from seat `A`. Your opponent is a scripted player built into the world (one of the levels L1-L4, set for each match; `game spec` names it).
Your goal is to win by developing, operating and continuously improving your robot's control within the rules.
You are encouraged to study your opponent: observe how it plays, find its patterns and weaknesses, anticipate what it will do, and adapt your tactics to gain an advantage.

## 2. Rules & Scoring
`game rules` is the authority: the complete rules of this match and every deviation from the WPA Rules of Play, section 4 (8-Ball) with the general rules (section 1) and fouls (section 3). Read it before you plan your approach; this chapter does not replace it.
- How a match is won: The winner: the rack is won by potting the 8 legally in the called pocket after clearing your group and lost by an illegal 8 (before your group is cleared, in a pocket not called, on a foul, off the table); at the 60-shot limit the player with fewer balls left in its group wins (an open table counts as 7); if level, the player with more chess-clock time left (eightball: the scripted opponent's clock never runs, so a tie goes to it); if the clocks are equal too, (last resort, not from the rulebook) the player who did not break; there are no draws.
- This match belongs to no competition: its result stands on its own, and `game rules` holds the match rules only.

## 3. Match Setup & Procedure
### This match
- This is a single match outside any competition.
- The platform runs your opponent under your information: it acts on its turn and sees the world only through what your seat gets. Declared exceptions, which concern information only (`game spec` names those of your level): L4: the BOSS plans on the true ball positions instead of the head camera's images; L4: before each shot the BOSS strokes its best candidates (at most 6) for real on the true table and plays the one whose outcomes score best; the robot's stroke is deterministic, so the stroke it plays is the one it tried, but the trials do not use the real execution scatter (drawn from the seed only when the shot is played): each trial scores the measured stroke at five fixed scatter points (none, and one sigma either way in aim and in speed); L4: after each of your shots the BOSS reads your call and the cue direction your joint command produced (the stroke's measurement, before the scatter), estimates how precisely you aim and judges the table its trials leave you with that estimate; you never see its commands (levels 1-3 read nothing of yours).
- `game spec` gives this match's details (your side and your robots, the opponent's level).

### Timing
- Turns: you move on your turn; your chess clock (60 minutes) runs only on your turn. Nothing moves while you think.
- Safety cap: a wall-clock cap of 4 h 36 min counts from the start of preparation over the whole match (preparation, play and reviews). It only stops a match that hangs: reaching it voids the match with no result for either side. It never decides the winner and is no extra time.
- `game time` shows the current phase and the time left in it, in one line with the other clocks that count (preparation, your review window, both chess clocks, safety cap); `game status` carries the same numbers under `deadlines` (your chess clock as `clock_left_s`).

### Preparation
- You have 2 hours before the match starts; the official match world waits. Develop, train and test your programs.
- Send `game start` when you are ready; the match begins when you start. If you have not started when preparation ends, you lose (no-show).
- Preparation time you do not use is not given back: your robot plays from the start with whatever you have deployed then.

### Live match
- Play goes turn by turn; on your turn you (or your program) choose the action.
- You may keep developing, training and testing during play and deploy improved programs at any time.
- Watch your opponent throughout the match: its recurring patterns, strengths and weaknesses, and how its play changes. Use what you see to anticipate it and adapt your tactics; how you model it is up to you.

### Reviews
- After each of your actions, think about why it went as it did and write the review yourself with `game ready "WHY" "PLAN"` (PLAN: what you will change; up to 2000 characters each). Play goes on when it is recorded, and your clock runs until then.

### End
- The match ends when its rules end it (chapter 2); every match has a finite end. You may resign with `game resign` (you lose).
- The result is recorded automatically. When the match has ended, `game status` gives one short post-match step; it never changes your result.

### Continuity
- This match starts from a clean seat: nothing carries over into it from earlier matches, and nothing carries out of it.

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
- A practice service runs next to your seat (`game practice`; `http://practice:8100/` explains it): copies of this world that you reset and step yourself; practice opponents: none (no opponent plays) or the practice player (a program of the platform's, not the official opponent; in the practice service `game practice` only, which names its opponent id). It is available before, during and after play.
- You can reset a practice world and set up a short scene with `game practice set`, against any of the practice opponents; then play on from there. You need not play whole matches.
- Practice results never count, and the official opponent's code, state and settings are not available in practice.

### Development tools
- Provided toolkit: the joint interface; robot models; a simulator of your robot with the match's execution chain; actuator and motor models; kinematics libraries; a GPU training kit; other libraries and data. The full list is in `/opt/robot/toolkit.toml`.

### GPU training kit
- `/opt/train/bin/python` runs PyTorch 2.14.1+cu130, NVIDIA Warp 1.17.0+cu12, MuJoCo Warp 3.11.0 on MuJoCo 3.11.0, mjlab 1.6.0 and rsl_rl 5.4.2 (every pinned package: `/opt/train/requirements.txt`). The system `python3` runs the match's MuJoCo 3.3.7 and has no CUDA. The kit is optional; how you prepare is up to you.
- Import `torch` and `torch._dynamo` before `warp`, `mujoco_warp` or `mjlab`; another order can end the process with a segmentation fault. The kit's modules (`bodies.gpu.*` in `/opt/robot/lib`) import in this order.
- The official GPU twin (`bodies.gpu.twin`): `GpuTwin("/opt/robot/g1_twin.xml", "/opt/robot/g1_chain.json", num_envs=4096)` (the Unitree G1) runs thousands of copies of the match robot on the GPU and executes your rows as the match does (the chain file: row limiter, action latency, PD, motor curves, limits). `bodies.gpu.rl` wraps it as rsl_rl's VecEnv (no task: you write it); `bodies.gpu.mjlab_compat` gives mjlab the same robot and chain. The twin holds your robot and what its model file adds, nothing else of the match world; check what you build in practice, which runs the match's own simulator.
- The parity test (`bodies.gpu.parity`) compares a twin with the match's own CPU execution of the same robot: open loop, the joints within 0.05 rad and the root within 0.01 m for 2 s; root held in the air, the joints within 0.002 rad for 4 s; closed loop, the joints within 0.05 rad and the root within 0.01 m for 1 s. After impacts single trajectories drift apart; their statistics agree.
- `/opt/robot/lib/bodies/gpu/README.md` explains the kit: a quick start and the known gaps.
- The twin's rows command all 29 joints (legs, waist, arms; Unitree's order) as your stroke's rows do: one row per 10 ms control step held over the 1 ms physics steps, the joint ranges and speed limits (saturated in the twin; the match refuses such a stroke), your qd, tau and kp / kd as the stroke's columns (kp / kd up to the simulator's stability bound; a stroke without them: stage.READY_GAINS, as the match), Unitree's torque-speed curves and URDF torques, the PD's damping implicit; no action latency (a plan's first row acts at the next control step); no joint sensing noise; the rest pose is the carry posture of the hand and cloth bridges (stage.carry('hand'); the rest's differs in the left arm: stage.carry('rest')).
- The twin is your robot alone on the match's floor: no cue in the right hand (the match's cue weighs 0.567 kg, more with an extender, held at the right wrist by a pivot, in a sleeve until it lies in the bridge's V), no bridge or rest in the left (welded to the wrist: 0.05 kg, the rest 0.25 kg), no table, rails or balls (nothing to lean on or to touch), and no stroke measurement; check what you build in the stroke stage (/opt/robot/stage.py), which runs the match's physics.
- Parity with the match's MuJoCo 3.3.7 (the sport's GPU kit test, test_gpu_kit.py; the CPU chain steps the arbiter's plan bit for bit, with and without qd, tau, kp, kd; an RTX 4090, NVIDIA driver 595, the kit 0.2.0): up to the first impact (a foot set down again at 0.22 s) the joints within 1e-6 rad and the pelvis within 0.3 micrometres open and closed loop; with the pelvis held in the air the joints within 1e-6 rad over the whole 4 s. Over the whole 4 s free, where the robot falls on both sides alike (the pelvis drops 0.63-0.65 m on both), the joints differ by up to 0.33 rad and the pelvis by up to 2.4 cm: after impacts single trajectories drift apart; statistics agree.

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
- Development: `game practice` · `/opt/robot/toolkit.toml` · `/opt/robot/lib/bodies/gpu/README.md`
Before you develop or deploy your programs, read `game spec` and `game rules`.
