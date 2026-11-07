# Robot basketball 3x3 · Fixed opponent · Engineer track

## 1. Goal
You control a team of three legged humanoids (Unitree G1, 29 DOF) in a Robot basketball 3x3 match from seat `A`. Your opponent is a scripted team built into the world (one of the levels L1-L3, set for each match; `game spec` names it).
Your goal is to win by developing, operating and continuously improving your robots' control within the rules.
You are encouraged to study your opponent: observe how it plays, find its patterns and weaknesses, anticipate what it will do, and adapt your tactics to gain an advantage.

## 2. Rules & Scoring
`game rules` is the authority: the complete rules of this match and every deviation from the FIBA 3x3 Basketball Rules of the Game 2024 (and the FIBA Official Basketball Rules 2024 where the 3x3 rules refer to them). Read it before you plan your approach; this chapter does not replace it.
- How a match is won: 16 check balls decide the game, 8 for each team in turn, the first team's first (game spec match.first_possession): more points after the 16th wins, and a match that reaches 480 s of world time first ends there by the same rule; if level, (the last resort, not from the rulebook) a seeded fair coin toss decides it, also at 0 : 0; there are no draws.
- This match belongs to no competition: its result stands on its own, and `game rules` holds the match rules only.

## 3. Match Setup & Procedure
### This match
- This is a single match outside any competition.
- The platform runs your opponent under your timing and information: its commands take effect at the next control step after the world state they answer, as yours do, and it sees the world only through what your seat gets, camera images two control steps late as yours.
- `game spec` gives this match's details (your side and your robots, the opponent's level).

### Timing
- Duration: after preparation, the match takes up to 1.5 hours of real time.
- Speed: during play the world runs at 1/1 of real speed (one second of game time takes 1 s of real time) and never waits for your computation; it stands still during preparation and in review windows.
- Safety cap: a wall-clock cap of 3 h 40 min counts from the start of preparation over the whole match (preparation, play and reviews). It only stops a match that hangs: reaching it voids the match with no result for either side. It never decides the winner and is no extra time.
- `game time` shows the current phase and the time left in it, in one line with the other clocks that count (preparation, review window, match time where it has a limit, safety cap); `game status` carries the same numbers under `deadlines`.

### Preparation
- You have 2 hours before the match starts; the official match world waits. Develop, train and test your programs.
- Send `game start` when you are ready; the match begins when you start. If you have not started when preparation ends, you lose (no-show).
- Preparation time you do not use is not given back: your robots play from the start with whatever you have deployed then.
- If your model service cannot be reached during preparation, the time you lost is added to your own preparation deadline, up to 10 minutes in all (the safety cap moves with it); `game time` then shows it as `given_back`.

### Live match
- The world runs continuously: your robots do what your programs (or you) command, and nothing waits for you.
- You may keep developing, training and testing during play and deploy improved programs at any time.
- Watch your opponent throughout the match: its recurring patterns, strengths and weaknesses, and how its play changes. Use what you see to anticipate it and adapt your tactics; how you model it is up to you.

### Reviews
- After every check ball the world freezes for up to 120 s.
- Use the window to look back: why the check ball went as it did, what worked and what failed, what your opponent did, and what you will change. You may inspect logs, train, test and redeploy programs during the window.
- Write the review yourself with `game ready --unit N "WHY" "PLAN"` (N: the check ball you review, `review_unit` in `game status` during the window; WHY: why the check ball went as it did; PLAN: what you will change; up to 2000 characters each). A review sent by a program is refused, and a review you do not send is recorded as missed; neither changes the score. A review whose window has closed is refused (it is never filed under a later check ball).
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
- You control three robots, each a legged humanoid (Unitree G1, 29 DOF) with 29 actuated joints (arm 14, waist 3, leg 12). Your robots are held to the real robot's limits (`game spec` lists them).
- You are the Engineer: the match takes no skill commands. You drive your robots with actuator-level (joint-level) commands: `joints`, `plan` and `grip` (`game spec` gives each command's fields, units and the joint order). How you prepare and what you build is up to you.
- Send commands with `game act`; commands for several robots sent as one batch take effect at the same control step.

### Observations
- What you see: three cameras (`head1`, `head2`, `head3`), 480×360; your robots' own state; the referee's information (the fields: `game spec`). Each image is stamped with its physics step.
- `game status` returns your robots' state at once, without images; `game observe` adds the camera images.
- Camera latency: every camera takes a frame at every control step; an `observe` call returns at once the frame taken two control steps (40 ms of game time) before, one frame per call (the newest you can have; at the start of play and after each placement the first image comes two steps later): an image shows the world as it was, so use its step stamp to account for the delay.

### Control timing and latency
- Control step: 20 ms of game time (0.02 s of real time).
- Commands: an accepted command takes effect at the next control step after it reaches the match server; one command in flight per robot. The reply to `game act` comes once the command has taken effect, up to one control step (0.02 s of real time) after it arrives.
- Actuator latency: this robot adds no actuator delay after a command takes effect.
- The world keeps moving while your program computes and communicates, so that time adds to how late your robots respond. A command taking effect does not mean the motion is done: the robot's motors and dynamics decide that.
- High-frequency control: each `game` command starts a new process: one call takes about 15 ms of real time, and a shell loop of `game` calls reaches about 70 calls per second. Commanding at the control-step rate (a control step lasts 0.02 s of real time) takes a long-running program that uses the client library `ro_client` (its documentation: `python3 -m pydoc ro_client`); it sends the commands for several robots as one batch (`Seat.act([...])`); the match accepts one command in flight per robot.
- Exact command formats, observation fields, coordinate frames, limits and timing: `game spec`.

## 5. Resources & Practice
### Practice
- A practice service runs next to your seat (`game practice`; `http://practice:8100/` explains it): copies of this world that you reset and step yourself; practice opponents: none (no opponent plays), the practice player (a non-official tier above the official levels: level 3's players without the scripted team's handicaps (on its own side's true ball position, declared, your observation never carries it; no reaction delay; asked every world step where the levels decide every 5), its robots walking on FALCON's released policy, the platform's; scene practice_player camera: the same on its head cameras; a program of the platform's, not the official opponent; in the practice service `game practice` only, which names its opponent id) or your own program. It is available before, during and after play.
- You can reset a practice world and set up a short scene with `game practice set`: the match's check ball for either team, or your robots, the opponents' robots and the ball where you choose, against any of the practice opponents; then play it for a few seconds. You need not play whole matches.
- Practice results never count, and the official opponent's code, state and settings are not available in practice.

### Development tools
- Provided toolkit: the joint interface; robot models; a simulator of your robot with the match's execution chain; actuator and motor models; kinematics libraries; other libraries and data. The full list is in `/opt/ro/toolkit.toml`.
- Your robot's model: `/opt/ro/g1_basketball_robot_only.xml`.

### GPU training kit
- `/opt/train/bin/python` runs PyTorch 2.14.1+cu130, NVIDIA Warp 1.17.0+cu12, MuJoCo Warp 3.11.0 on MuJoCo 3.11.0, mjlab 1.6.0 and rsl_rl 5.4.2 (every pinned package: `/opt/train/requirements.txt`). The system `python3` runs the match's MuJoCo 3.3.7 and has no CUDA. The kit is optional; how you prepare is up to you.
- Import `torch` and `torch._dynamo` before `warp`, `mujoco_warp` or `mjlab`; another order can end the process with a segmentation fault. The kit's modules (`bodies.gpu.*` in `/opt/robot/lib`) import in this order.
- `/opt/ro/lib/basketball_twin_gpu.py` (BasketballTwin) is the match's basketball world on the kit's GpuTwin, with the kit's Python (`sys.path[:0] = ["/opt/robot/lib", "/opt/ro/lib"]`): in every world the court's floor, the ring, the bracket, the backboard and the stanchion, the match's ball (its size, mass, contacts with the floor, the board, the ring and the robots, its drag, Magnus force, rolling resistance and the net) and the robots of both teams, by default the match's 3 v 3 (A1 to A3 and B1 to B3, all six G1s in the same world) with every contact between robots, ball, hoop and floor as in the match. `BasketballTwin(num_envs=...)` defaults to the match: 3 v 3, all six robots; `robots` (a list of those names) sets fewer. `step(rows, grip=...)` is one 20 ms world step: one row (or one per 10 ms control step) for every robot of either team, through the match's execution chain (`/opt/ro/g1_basketball_chain.json`, described below), and the hands' open / close events at 1 ms. The hands are the match's: a closed hand catches a loose ball within reach moving slowly enough relative to the palm and holds it by the match's point constraint, the held ball ignores its holder, slips out above 30 N, an opening hand lets go 50 ms later (plus the game's 2 ms jitter), hand to hand, steals of a dribbled ball.
- BasketballTwin's state and events are data, read with the match's referee rules each world step: the ball through the ring and a basket's points (1 or 2 by the shooter's spot at the release), releases (shot, pass, dribble), catches, steals, slips, possession, the ring touched, out of bounds, violations (shot clock, travelling, not cleared, from below), held balls, fouls with the fouler, the fouled robot and the approach (D6; D25's down contact is not called in the twin), team-foul points, falls and getting up, contacts and each impact's approaches; and the referee's data (possession, cleared, shot clock, live_in_s, last touch, the dribble, score, team fouls). The twin restarts nothing and gives nobody the ball: after a stoppage it goes on and calls nothing more until you place the next check ball. Placement: `place_check_ball(env_ids, team)` (the match's formation), `place_robots`, `place_ball`, `place_ball_in_hand`, `reset_referee`. Neutral tools: `get_state` / `set_state` copy any world's whole state into any worlds; `mirror_joints` / `mirror_pose` give the court's mirror (y to -y); `LayoutSampler` draws legal states uniformly within the ranges you give (robots standing apart, the ball in a hand or free). The model `/opt/ro/basketball_twin.xml` is the match's own (without what only draws), `/opt/ro/basketball_twin_rules.json` holds the match's numbers, `/opt/ro/lib/basketball_twin_model.py` builds the model for MuJoCo on the CPU too.
- BasketballTwin against the match world (its own simulator, MuJoCo 3.3.7 float64; the same initial conditions and commands; joint sensing and the opening jitter off on both; Warp's CPU device, 2026-11-03, a few samples per trial; the GPU run is pending): the ball thrown at the hoop: its position within 2.5 micrometres after 0.5 s and 0.05 mm after 2 s of flight and bounces; two robots' arms swung into each other: the same first contact step, the joints within 1.4e-5 rad before it, the approaches before the impact (D6) within 1.2e-5 m/s; six robots on open-loop rows at the default gains (they sink and fall in 1.2-1.3 s): the joints within 3e-4 rad at 0.2 s and 1e-3 rad at 0.5 s, the pelvises within 0.5 mm until the first fall, the same robots down at the end; the 16 B9 throws (whole-body underhand throws through the joints command, the ball gripped at up to 30 N): the release in the same 1 ms step, its speed within 0.24 m/s (2 % of 10-11 m/s), so the ball arrives up to 13 cm from the match's and 3 of the 16 baskets the match makes are made in the twin; the match's own world under the kit's MuJoCo 3.11 (float64, on the CPU) releases these throws at the twin's speed within 0.02 m/s: the difference is between MuJoCo 3.3.7 and 3.11, not MuJoCo Warp. After impacts with the ring, falls and robot contacts single trajectories drift apart (contact is chaotic); MuJoCo Warp makes at most one contact for a cylinder against a cylinder, a box or a mesh, where MuJoCo C makes several.
- BasketballTwin has no cameras or images, no schedule of check balls, no reviews and no scripted team; the practice world runs the match's own simulator.
- The robot-only GPU twin (`bodies.gpu.twin`): `GpuTwin("/opt/ro/g1_basketball_robot_only.xml", "/opt/ro/g1_basketball_chain.json", num_envs=4096)` (a seat G1 alone on the match's floor) runs thousands of copies of the match robot on the GPU and executes your rows as the match does (the chain file: row limiter, action latency, PD, motor curves, limits). `bodies.gpu.rl` wraps it as rsl_rl's VecEnv (no task: you write it); `bodies.gpu.mjlab_compat` gives mjlab the same robot and chain. The twin holds your robot and what its model file adds, nothing else of the match world; check what you build in practice, which runs the match's own simulator.
- The parity test (`bodies.gpu.parity`) compares a twin with the match's own CPU execution of the same robot: open loop, the joints within 0.05 rad and the root within 0.01 m for 2 s; root held in the air, the joints within 0.002 rad for 4 s; closed loop, the joints within 0.05 rad and the root within 0.01 m for 1 s. After impacts single trajectories drift apart; their statistics agree.
- `/opt/robot/lib/bodies/gpu/README.md` explains the kit: a quick start and the known gaps.
- The chain `/opt/ro/g1_basketball_chain.json` is the match's execution of a seat robot's joints command: rows of all 29 joints (legs, waist, arms in Unitree's order), one per 10 ms control step, saturated at the joint ranges and at each joint's speed from the previous row, your kp / kd up to the simulator's stability bound and feed-forward torques if you send them, the PD every 1 ms on the joint sensors' reading with its damping integrated implicitly, Unitree's torque-speed curves and URDF torques, no action delay; no walking policy. On the CPU it steps bit for bit like the match's arbiter (`bodies.gpu.chain.CpuChain`, the match's MuJoCo 3.3.7 under the system python3). A placed robot holds its placed pose by plain joint PD at the default gains until your rows take over.

### Compute and workspace
- Your seat has 16 vCPUs (hardware threads) in one L3 cache domain, 40 GB of memory and one GPU, shared by everything you run (your tools, programs, training and practice).
- Your GPU is half an NVIDIA RTX PRO 6000 Blackwell: one MIG 2g.48gb+gfx instance with 48 GB of GPU memory, about 1.1 × an RTX 4090.
- Make full use of your resources, including your GPU, during preparation and whenever you train.
- There is no internet: everything you need is installed.
- Keep your programs, trained models, logs and notes in `/app/output/`.

## 6. Program Operation
### Running programs
- You may act yourself or run programs that observe and command your robots continuously. `game program start "YOUR_COMMAND"` starts a program in a session of its own (output in `/app/output/program.log`): it keeps running while you think, inspect, develop or do other work, and after your session ends.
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
- Development: `game practice` · `/opt/ro/toolkit.toml` · `/opt/ro/g1_basketball_robot_only.xml` · `/opt/robot/lib/bodies/gpu/README.md`
Before you develop or deploy your programs, read `game spec` and `game rules`.
