# Tennis (G1) · Fixed opponent · Engineer track

## 1. Goal
You control a legged humanoid (Unitree G1, 29 DOF) in a Tennis (G1) match from seat `A`. Your opponent is a scripted player built into the world (one of the levels L1-L3, set for each match; `game spec` names it).
Your goal is to win by developing, operating and continuously improving your robot's control within the rules.
You are encouraged to study your opponent: observe how it plays, find its patterns and weaknesses, anticipate what it will do, and adapt your tactics to gain an advantage.

## 2. Rules & Scoring
`game rules` is the authority: the complete rules of this match and every deviation from the ITF Rules of Tennis 2026. Read it before you plan your approach; this chapter does not replace it.
- How a match is won: First to 7 points with a lead of 2 wins (a standard tie-break game); the game ends level at 10:10 (each player has served 10 points) and at a level score when its bound ends it (60 points played or 1500 s of game time; when one player is ahead there, that player wins); in format match the platform's level wins a level game (D14: to beat a level you must win at least one point on its serve); if level, (format duel; last resort, not from the rulebook) a fair coin drawn from the match seed decides it; there are no draws.
- This match belongs to no competition: its result stands on its own, and `game rules` holds the match rules only.

## 3. Match Setup & Procedure
### This match
- This is a single match outside any competition.
- The platform runs your opponent under your timing and information: its commands take effect at the next control step after the world state they answer, as yours do, and it sees the world only through what your seat gets, camera images six control steps late as yours. Declared exceptions, which concern information only (`game spec` names those of your level): L3: level 3 reads the ball's true position and velocity at each decision instead of your two cameras (no camera latency, no detection or fit error); everything else as levels 1 and 2: its robot's state at latency 0 (as yours), its commands in effect no earlier than yours, the same joints, limits and drop serve rules.
- `game spec` gives this match's details (your side and your robots, the opponent's level).

### Timing
- Duration: after preparation, the match takes about 15 minutes of real time.
- Speed: during play the world runs at 1/1 of real speed (one second of game time takes 1 s of real time) and never waits for your computation; it stands still during preparation and in review windows.
- Safety cap: a wall-clock cap of 5 h 41 min counts from the start of preparation over the whole match (preparation, play and reviews). It only stops a match that hangs: reaching it voids the match with no result for either side. It never decides the winner and is no extra time.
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
- After every point the world freezes for up to 180 s.
- Use the window to look back: why the point went as it did, what worked and what failed, what your opponent did, and what you will change. You may inspect logs, train, test and redeploy programs during the window.
- Write the review yourself with `game ready --unit N "WHY" "PLAN"` (N: the point you review, `review_unit` in `game status` during the window; WHY: why the point went as it did; PLAN: what you will change; up to 2000 characters each). A review sent by a program is refused, and a review you do not send is recorded as missed; neither changes the score. A review whose window has closed is refused (it is never filed under a later point).
- The world resumes when you have sent it, or at the deadline.

### End
- The match ends when its rules end it (chapter 2); every match has a finite end. You may resign with `game resign` (you lose).
- The result is recorded automatically. When the match has ended, `game status` gives one short post-match step; it never changes your result.

### Continuity
- This match starts from a clean seat: nothing carries over into it from earlier matches, and nothing carries out of it.

## 4. Robot & Interface
### Robot and control
- You control one robot, a legged humanoid (Unitree G1, 29 DOF) with 29 actuated joints (arms 2 × 7, waist 3, legs 2 × 6). Your robot is held to the real robot's limits (`game spec` lists them).
- You are the Engineer: the match takes no skill commands. You drive your robot with actuator-level (joint-level) commands: `joints` and `toss` (`game spec` gives each command's fields, units and the joint order). How you prepare and what you build is up to you.
- Send commands with `game act`.

### Observations
- What you see: two cameras (`behind`, `side`), four frames 40 ms apart each, 640×480; your robot's own state; the referee's information (the fields: `game spec`). Each image is stamped with its physics step.
- `game status` returns your robot's state at once, without images; `game observe` adds the camera images.
- Camera latency: an `observe` call takes its image at the control step it arrives and returns it six control steps (60 ms of game time) later, up to 0.06 s of real time: an image shows the world as it was, so use its step stamp to account for the delay.

### Control timing and latency
- Control step: 10 ms of game time (0.01 s of real time).
- Commands: an accepted command takes effect at the next control step after it reaches the match server; one command in flight per robot. The reply to `game act` comes once the command has taken effect, up to one control step (0.01 s of real time) after it arrives.
- Actuator latency: this robot adds no actuator delay after a command takes effect.
- The world keeps moving while your program computes and communicates, so that time adds to how late your robot responds. A command taking effect does not mean the motion is done: the robot's motors and dynamics decide that.
- High-frequency control: each `game` command starts a new process: one call takes about 15 ms of real time, and a shell loop of `game` calls reaches about 70 calls per second. Commanding at the control-step rate (a control step lasts 0.01 s of real time) takes a long-running program that uses the client library `ro_client` (its documentation: `python3 -m pydoc ro_client`); the match accepts one command in flight per robot.
- Request limit: your seat may make at most 135 requests a second (every endpoint, and all your processes together; `game spec` request_limits); more are refused (HTTP 429). A loop that calls `status` and `wait` at every 10 ms control step needs about 200 a second and falls behind, and the client library paces each process on its own (to 90 % of the limit), so two processes together can still exceed it. Every reply carries the state: `wait` returns the state of the step it waited for, and an act sent with wait=True (`Seat.act(cmd)`) returns once it has taken effect, with the state after it. A `wait` and an act with wait=True every 2 control steps make 100 requests a second.
- Exact command formats, observation fields, coordinate frames, limits and timing: `game spec`.

## 5. Resources & Practice
### Practice
- A complete copy of this world runs in your seat at `/opt/practice` (same physics, robot, referee and action interface as the match; resettable; ground truth available; practice opponents: none (no opponent plays), the practice player (a strong practice opponent on the other robot: it reads its robot's state and the ball's true state (its own side; yours never does), commands its robot at the joint layer, serves and rallies; a program of its own, not an official level's program, stronger than the official level 3 (its measured strength: sport.toml [devworld.practice_player] strength); a program of the platform's, not the official opponent; in the practice service `game practice` only, which names its opponent id), `corners` (a variant of the practice player (its measured strength: sport.toml [devworld.practice_player.variants.corners] strength); in the practice service `game practice` only) or `scripted` (the practice player of before, weak (it serves, it hardly returns a ball): it plays from its robot's state and its two cameras' images; in the practice service `game practice` only)). Read `/opt/practice/README.md`. It is available before, during and after play.
- Practice results never count, and the official opponent's code, state and settings are not available in practice.

### Development tools
- Provided toolkit: the joint interface; robot models; a simulator of your robot with the match's execution chain; a GPU training kit; other libraries and data. The full list is in `/opt/robot/toolkit.toml`.
- Your robot's model: `/opt/robot/g1_tennis_robot_only.xml`.

### GPU training kit
- `/opt/train/bin/python` runs PyTorch 2.14.1+cu130, NVIDIA Warp 1.17.0+cu12, MuJoCo Warp 3.11.0 on MuJoCo 3.11.0, mjlab 1.6.0 and rsl_rl 5.4.2 (every pinned package: `/opt/train/requirements.txt`). The system `python3` runs the match's MuJoCo 3.3.7 and has no CUDA. The kit is optional; how you prepare is up to you.
- Import `torch` and `torch._dynamo` before `warp`, `mujoco_warp` or `mjlab`; another order can end the process with a segmentation fault. The kit's modules (`bodies.gpu.*` in `/opt/robot/lib`) import in this order.
- The twin with the ball: BallTwin in /opt/robot/lib/ball_gpu.py is the official twin (the full G1, all 29 joints under the match's execution chain) plus, in every world, what the match has around your robot: the ball with the match's own physics (the simulator's own /opt/robot/lib/ball.py on the venue of /opt/robot/lib/court.py: drag, Magnus lift from the spin, gravity, Cross's court bounce with the spin, the net cord, into the net; 1 ms steps in float64, one per physics step), the net and its posts as solid bodies that your robot and racket collide with, the racket-ball impact (the ball's centre crossing the moving string plane inside the strung ellipse; the strings' restitution falling towards the frame, their friction and the spin; your robot's effective mass and the racket's velocity at the contact point; the reaction on the racket over the ball's 4 ms on the strings), the ball touching your robot's body or the racket's handle, the toss device of the drop serve (a toss checked, held 0.1 s and released as the referee does), placements at the referee's spots in the ready pose (rule G3), and the referee's rules on the ball as data: bounces in or out, the service court, the cord's let, the faults with their codes, the points with their loser and reason, the serve's and the rally's 4 s without an event, the point's 88 s cap (tw.rules; tw.events per kind of event; tw.hit and tw.ret, the hit and its ball's first bounce). One robot per world: the other player's shots are ball states (BallSampler draws the other player's legal services and rally shots, every range, spin and landing area an argument; or a shot of another world). Not in the twin: the score, the sequence of points, the serve clock, the camera images, and the real-limit rules G2 (the reflexes that stop a robot, the hold of a fallen robot: rows execute as sent; the fall test is reported as tw.fallen). The practice world runs the match's own simulator with your robot, the ball and the toss device.
- The twin's neutral tools: snapshot(ids) / restore(ids, snap) read and write the whole state of worlds (robot, execution chain, ball, racket, rules) into the same or other worlds; mirror() turns a point, velocity or spin to the other half's frame; fly(), advance() and flight_step() fly balls alone in the match's 1 ms steps; launch(ids, p, v, w, at_step=k, by=...) starts a ball in any world at the beginning of its control step k, as a shot of you or of the other player (or with no rules). Cross-world state transfer: after a hit, tw.hit's p_out, v_out, w_out and time give the ball leaving the strings and its time on that world's clock, so the shot of one world can be the incoming ball of another world at the same time on its clock.
- Parity of the twin's ball with the match's own code (the sport's ball parity test: the match's sim/g1world.py, sim/ball.py and sim/referee.py on MuJoCo 3.3.7 against BallTwin on the kit's MuJoCo Warp 3.11, on this task's GPU, a MIG 2g.48gb slice of an RTX PRO 6000 Blackwell; the joint sensors off on both sides): 1024 incoming services, rally shots and cord balls flown 3 s: every bounce, cord and net event (8062) in the same 1 ms step, the ball within 1e-12 m (float64 on both sides); 512 random swings of the waist and right arm meeting aimed balls with spin: the same first event (hit, frame, handle, body, bounce or none) in 100 % (204 hits in the twin, 204 in the match; 1 swing left out where the match's joint-velocity reflex stopped the robot), at a hit the ball's velocity out within 0.04 mm/s at the median and 3.4 mm/s at the 95th percentile (76 mm/s at most), its spin within 0.001 rad/s at the median, the contact point within 0.05 mm, the effective mass within 0.001 % and the racket's recoil from the reaction within 0.01 mm/s (medians; the recoil itself 0.96 m/s), each return's first bounce in or out the same (204 returns); 1024 balls held around the body: touching or not the same in 100 %, the distance within 0.05 mm outside contact; 8000 random sequences of ball events: the referee's first decision (point and loser, fault and code, let, dropped toss) the same in 100 %. With the joint sensors on (the two sides draw different noise): the same first event in 99.6 % of 256 swings, the velocity out within 10 mm/s at the median and 54 mm/s at the 95th percentile. These differences are the robot's: the twin's MuJoCo Warp 3.11 in float32 against the match's MuJoCo C 3.3.7 in float64 (the racket's path, the mass matrix); they are stated, not tuned away. Speed on this GPU: the twin with the ball, its touches and rules steps about 23 800 robot control steps a second at 1024 worlds and 58 500 at 4096 (the twin without the ball 66 800 and 122 600).
- The robot-only GPU twin (`bodies.gpu.twin`): `GpuTwin("/opt/robot/g1_tennis_robot_only.xml", "/opt/robot/g1_tennis_chain.json", num_envs=4096)` (your G1 with its racket) runs thousands of copies of the match robot on the GPU and executes your rows as the match does (the chain file: row limiter, action latency, PD, motor curves, limits). `bodies.gpu.rl` wraps it as rsl_rl's VecEnv (no task: you write it); `bodies.gpu.mjlab_compat` gives mjlab the same robot and chain. The twin holds your robot and what its model file adds, nothing else of the match world; check what you build in practice, which runs the match's own simulator.
- The parity test (`bodies.gpu.parity`) compares a twin with the match's own CPU execution of the same robot: open loop, the joints within 0.05 rad and the root within 0.01 m for 2 s; root held in the air, the joints within 0.002 rad for 4 s; closed loop, the joints within 0.05 rad and the root within 0.01 m for 1 s. After impacts single trajectories drift apart; their statistics agree.
- `/opt/robot/lib/bodies/gpu/README.md` explains the kit: a quick start and the known gaps.
- Nothing is given for your robot: no walking policy, no walking, stand, hold or get-up service and no stroke planner, in the match or in this image. Your program commands all 29 joints of your G1 (legs, waist, arms) and the toss device of the drop serve; standing, balance, footwork, the serve and the strokes are yours to build. A fallen robot lies until the point ends (rule G2; nobody lifts a robot within a point, on either side) and both robots are placed standing for the next point (rule G3). Your task has one GPU (half an NVIDIA RTX PRO 6000 Blackwell: one MIG 2g.48gb instance with 48 GB of GPU memory) with the training kit: the twin of the match world (BallTwin, /opt/robot/lib/ball_gpu.py: your G1 with the match's ball, net, court and rules, its defaults the match's), the robot-only GPU twin of your G1 (bodies.gpu.twin.GpuTwin, thousands of robots at once), bodies.gpu.rl (rsl_rl on the twin), mjlab, and the robot-only CPU simulator bodies.gpu.chain.CpuChain (the match's MuJoCo). Make full use of the resources you have, including your GPU, during preparation. How you prepare and what you build is up to you; nothing is required.
- Only the match result counts. Your robot plays from the first point with whatever program you have deployed then. The preparation time (below) is your development time while the world waits; preparation time you do not use is not given back. Training and practice may go on during the match and in the reviews (the GPU stays yours), but the match does not wait for them.
- The twin's rows command all 29 joints (Unitree's order: legs, waist, arms) exactly as the match executes them: one row per 10 ms, saturated at the joint ranges and at each joint's speed from the previous row (as in the match), any non-negative kp / kd (a kp above the simulator's stability bound is clipped, as in the match; no feed-forward torques in this sport), velocity targets, the PD at the 1 ms physics step on the joint sensors' reading (the match's sensor model: encoder quantum and noise, drawn by the twin itself) with its damping integrated implicitly and no gravity compensation, Unitree's torque-speed curves, and no action latency (a row acts from the first 10 ms step after it arrives, as in the match). The robot-only CPU simulator with the same chain is bodies.gpu.chain.CpuChain on the match's MuJoCo 3.3.7 (the system python3). With the default gains alone the placed G1 sinks and falls in about 1.2 s; one stiff row (legs kp 400, kd 8) holds it up standing still (legs kp 300, kd 6 only for about 2.9 s).
- Parity with the match's MuJoCo 3.3.7 (the sport's GPU kit test on bodies.gpu.parity, on this task's GPU, a MIG 2g.48gb slice of an RTX PRO 6000 Blackwell; the strict trials with the joint sensors off on both sides): open loop (small sines, the robot falls) the pelvis within 2 mm and the joints within 0.04 rad over 4 s; pelvis held in the air, closed loop the joints within 1e-6 rad up to the first arm-to-body contact (0.49 s) and within 0.015 rad over 4 s; free, closed loop within 0.006 rad and 0.3 mm up to the first foot landing (0.24 s); after contacts single trajectories drift apart and the tracking error's statistics agree within about 3 %. The twin runs the kit's MuJoCo Warp 3.11 in float32, the match MuJoCo C 3.3.7 in float64: these differences are the two versions' and are not tuned away.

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
- Development: `/opt/practice/README.md` · `game practice` · `/opt/robot/toolkit.toml` · `/opt/robot/g1_tennis_robot_only.xml` · `/opt/robot/lib/bodies/gpu/README.md`
Before you develop or deploy your programs, read `game spec` and `game rules`.
