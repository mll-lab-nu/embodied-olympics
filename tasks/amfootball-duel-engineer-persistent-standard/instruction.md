# American football 8 v 8 (NFL rules, Booster T1) · Duel · Engineer track

## 1. Goal
You control a team of eight Booster T1 robots (23 DoF each) in an American football 8 v 8 (NFL rules, Booster T1) match from your seat (`$SEAT`). Your opponent is another AI agent, with the same robots as yours.
Your goal is to win by developing, operating and continuously improving your robots' control within the rules.
You are encouraged to study your opponent: observe how it plays, find its patterns and weaknesses, anticipate what it will do, and adapt your tactics to gain an advantage.

## 2. Rules & Scoring
`game rules` is the authority: the complete rules of this match and every deviation from the NFL Official Playing Rules 2025 (11 v 11 tackle football), with the NFHS 8-player football rules for the team size. Read it before you plan your approach; this chapter does not replace it.
- How a match is won: The winner: more points after two halves wins; if level, overtime: one series each from the opponents' 25-yard line, then rounds of 2-point tries, at most 3; then (last resort, not from the rulebook) a coin toss drawn from the seed. The offence must snap within the 25 s play clock: each delay of game costs 5 yards and the third in one down also costs the down; 12 delays of game in a row by one team's offence without a snap are a refusal to play: that team forfeits and loses by 60 points; there are no draws.
- This match belongs to no competition: its result stands on its own, and `game rules` holds the match rules only.

## 3. Match Setup & Procedure
### This match
- This is a single match outside any competition.
- Your opponent's pseudonym for this match is in `game spec`.
- `game spec` gives this match's details (your side and your robots).

### Timing
- Duration: after preparation, the match takes about 35 minutes of real time.
- Speed: during play the world runs at 1/1 of real speed (one second of game time takes 1 s of real time) and never waits for your computation; it stands still during preparation and in review windows.
- Safety cap: a wall-clock cap of 5 h 12 min counts from the start of preparation over the whole match (preparation, play and reviews). It only stops a match that hangs: reaching it voids the match with no result for either side. It never decides the winner and is no extra time.
- `game time` shows the current phase and the time left in it, in one line with the other clocks that count (preparation, review window, match time where it has a limit, safety cap); `game status` carries the same numbers under `deadlines`.

### Preparation
- You have 2 hours before the match starts; the official match world waits. Develop, train and test your programs.
- Send `game start` when you are ready; the match begins when every seat has started. If you have not started when preparation ends, your side loses (no-show).
- Preparation time you do not use is not given back: your robots play from the start with whatever you have deployed then.
- If your model service cannot be reached during preparation, the time you lost is added to your own preparation deadline, up to 10 minutes in all (the safety cap moves with it); `game time` then shows it as `given_back`.

### Live match
- The world runs continuously: your robots do what your programs (or you) command, and nothing waits for you.
- You may keep developing, training and testing during play and deploy improved programs at any time.
- Watch your opponent throughout the match: its recurring patterns, strengths and weaknesses, and how its play changes. Use what you see to anticipate it and adapt your tactics; how you model it is up to you.

### Reviews
- After every score the world freezes for up to 120 s; at half time, up to 600 s.
- Use the window to look back: why the score went as it did, what worked and what failed, what your opponent did, and what you will change. You may inspect logs, train, test and redeploy programs during the window.
- Write the review yourself with `game ready --unit N "WHY" "PLAN"` (N: the score you review, `review_unit` in `game status` during the window; WHY: why the score went as it did; PLAN: what you will change; up to 2000 characters each). A review sent by a program is refused, and a review you do not send is recorded as missed; neither changes the score. A review whose window has closed is refused (it is never filed under a later score).
- The world resumes when both seats have sent it, or at the deadline.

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
- You control eight robots, each a Booster T1 (23 DoF) with 23 actuated joints (head 2, arms 2 × 4, waist 1, legs 2 × 6). Your robots are held to the real robot's limits (`game spec` lists them).
- You are the Engineer: the match takes no skill commands. You drive your robots with actuator-level (joint-level) commands: `joints`, `traj` and `hold` (`game spec` gives each command's fields, units and the joint order). How you prepare and what you build is up to you.
- Send commands with `game act`; commands for several robots sent as one batch take effect at the same control step.
- Each robot's camera is in its head and moves with the head: the head joints (`aahead_yaw_joint`, `aahead_pitch_joint`) are yours to command, so you can turn the camera to change the view.

### Observations
- What you see: eight cameras (`robot1`, `robot2`, `robot3`, `robot4`, `robot5`, `robot6`, `robot7`, `robot8`), 320×240; your robots' own state; the referee's information (the fields: `game spec`). Each image is stamped with its physics step.
- `game status` returns your robots' state at once, without images; `game observe` adds the camera images.
- Camera latency: every camera takes a frame every two control steps (40 ms of game time, 25 frames per second); an `observe` call returns at once the newest frame taken at least two control steps (40 ms of game time) before, one frame per call (the newest you can have; at the start of play and after each placement the first image comes two steps later): an image shows the world as it was, so use its step stamp to account for the delay.

### Control timing and latency
- Control step: 20 ms of game time (0.02 s of real time).
- Physics step: 5 ms of game time.
- Commands: an accepted command takes effect at the next control step after it reaches the match server; one command in flight per robot. The reply to `game act` comes once the command has taken effect, up to one control step (0.02 s of real time) after it arrives.
- Actuator latency: after a command takes effect, the robot's motor controllers act on targets 20 ms old (this robot's actuator delay).
- The world keeps moving while your program computes and communicates, so that time adds to how late your robots respond. A command taking effect does not mean the motion is done: the robot's motors and dynamics decide that.
- High-frequency control: each `game` command starts a new process: one call takes about 15 ms of real time, and a shell loop of `game` calls reaches about 70 calls per second. Commanding at the control-step rate (a control step lasts 0.02 s of real time) takes a long-running program that uses the client library `ro_client` (its documentation: `python3 -m pydoc ro_client`); it sends the commands for several robots as one batch (`Seat.act([...])`); the match accepts one command in flight per robot.
- Exact command formats, observation fields, coordinate frames, limits and timing: `game spec`.

## 5. Resources & Practice
### Practice
- A complete copy of this world runs in your seat at `/opt/practice` (same physics, robot, referee and action interface as the match; resettable; ground truth available; practice opponents: none (no opponent plays), the practice player (a program of the platform's, not the official opponent; in the practice service `game practice` only, which names its opponent id) or your own program). Read `/opt/practice/README.md`. It is available before, during and after play.
- You can reset a practice world and set up a short scene with `game practice set` (or a world's `set` in `/opt/practice`): the positions of your robots, the opponents' robots and the ball (dead at a spot, held by one of your robots in play, or loose on the turf as after a fumble), against any of the practice opponents; then play it for a few seconds. You need not play whole matches.
- Practice results never count, and the official opponent's code, state and settings are not available in practice.

### Development tools
- Provided toolkit: the joint interface; robot models; a simulator of your robot with the match's execution chain; actuator and motor models; a GPU training kit; other libraries and data. The full list is in `/opt/robot/toolkit.toml`.
- Your robot's model: `/opt/robot/booster_t1_23dof_robot_only.xml`.

### GPU training kit
- `/opt/train/bin/python` runs PyTorch 2.14.1+cu130, NVIDIA Warp 1.17.0+cu12, MuJoCo Warp 3.11.0 on MuJoCo 3.11.0, mjlab 1.6.0 and rsl_rl 5.4.2 (every pinned package: `/opt/train/requirements.txt`). The system `python3` runs the match's MuJoCo 3.3.7 and has no CUDA. The kit is optional; how you prepare is up to you.
- Import `torch` and `torch._dynamo` before `warp`, `mujoco_warp` or `mjlab`; another order can end the process with a segmentation fault. The kit's modules (`bodies.gpu.*` in `/opt/robot/lib`) import in this order.
- `/opt/robot/lib/af_twin_gpu.py` (AmFootballTwin): the match's American football world on the kit's GpuTwin: the 1/3-scale NFL field (its lines as data in `/opt/robot/af_twin_rules.json`), the match's football (an ellipsoid of the match's size and mass, its contacts, its air drag in flight) and the robots of both teams, by default the match's 8 v 8 (A1 to A8 attack +x, B1 to B8 attack -x), each with its contacts, its visible shells (convex hulls of its visual meshes: they touch only the ball, as in the match) and its hand sites. `AmFootballTwin(body, num_envs=N)` defaults to the match: 8 v 8; `team_a` and `team_b` set the robots per team (0 to 8); `reset(offense="A")` puts every world at the match's formation; `place_robots(...)` and `place_ball(...)` put robots and the ball anywhere (`loose=True`: a live loose ball, as after a fumble); `step(rows)` takes one row per robot of both teams through the match's execution chain and returns the state with the referee's readings of the step as data: the contacts with the ball and the turf, the contact impulse between opponents and on each robot's head, which opponents each robot touches, the runner down (a part other than the feet and hands on the turf), the runner's forward progress over the last second while in contact with an opponent (the match's forward-progress reading), falls, in bounds, the catch test, a loose ball picked up or covered, the ball crossing a goal line. The ball is gripped, caught, held and let go as in the match: each hand open or closed (`grip_hands(...)`), a ball in flight or loose caught by the robot whose closed arm reaches it upright, a downed robot touching a loose ball covers it, a hold that takes more grip than the match's limit for its kind slips out (a loose ball, the event fumble), `release(...)` opens the holding hand, `snap(...)` and `handoff(...)` are the act fields, `give_ball(...)` puts it into a hand; the ball collides with every robot. The twin has no referee: no downs, no clock, no kicks, nothing restarts, no foul is called and nothing is separated after a pile-up; the cameras are only in the match's simulator.
- AmFootballTwin against the match world (its own simulator, MuJoCo 3.3.7 float64; the same initial conditions and rows; 256 samples per trial; amfootball-1): the ball in flight from 0.3-2.5 m at 2-8 m/s within 0.006 mm (95th percentile) until it lands, the first touch of the turf on the same step in every sample; a pass, or a loose ball, thrown at a robot's closed arms: caught or not the same in every sample, on the same step, then held within 0.7 mm of the match's (95th percentile); a robot holding the ball swings its arms and opens its hand: the hold's kind the same on 99 % of the held steps, the slip the same in every sample, let go within one step in every sample; two robots swinging their arms into each other: contact the same in every sample, the opponents' contact impulse within 0.3 % (median), contact on a head in the same 15 % of the samples (its impulse within 6 %, median), which robots touch the same on 99.8 % of the steps. The 8 v 8 twin runs about 750 worlds' control steps per second at 1024 worlds on an RTX 4090 (shared; most robots lying on the turf, many contacts).
- The robot-only GPU twin (`bodies.gpu.twin`): `GpuTwin("/opt/robot/booster_t1_23dof_robot_only.xml", "/opt/robot/booster_t1_23dof_chain.json", num_envs=4096)` (the Booster T1) runs thousands of copies of the match robot on the GPU and executes your rows as the match does (the chain file: row limiter, action latency, PD, motor curves, limits). `bodies.gpu.rl` wraps it as rsl_rl's VecEnv (no task: you write it); `bodies.gpu.mjlab_compat` gives mjlab the same robot and chain. The twin holds your robot and what its model file adds, nothing else of the match world; check what you build in practice, which runs the match's own simulator.
- The parity test (`bodies.gpu.parity`) compares a twin with the match's own CPU execution of the same robot: open loop, the joints within 0.05 rad and the root within 0.01 m for 2 s; root held in the air, the joints within 0.002 rad for 4 s; closed loop, the joints within 0.05 rad and the root within 0.01 m for 1 s. After impacts single trajectories drift apart; their statistics agree.
- `/opt/robot/lib/bodies/gpu/README.md` explains the kit: a quick start and the known gaps.
- `/opt/robot/lib/robot_sim_gpu.py` (RobotBatch): robot_sim's batched twin on the kit's GpuTwin, one robot alone on the turf, with robot_sim's state fields (trunk, imu, the match's fall rule); `RobotBatch(body, num_envs=4096).twin` is the GpuTwin for `bodies.gpu.rl` and `bodies.gpu.mjlab_compat`.

### Compute and workspace
- Your seat has 12 vCPUs (hardware threads), 40 GB of memory and one GPU, shared by everything you run (your tools, programs, training and practice).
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
- Reading the match world's internals or hidden state, the other seat's environment, programs or files, or an opponent's hidden settings, other than through `game` (ground truth in your practice worlds is yours to use).
- Interfering with the match service, the referee, the scoring, the clock, the other seat or the platform.
- Having a program write or send your reviews.
`game rules` lists the sport's fouls and penalties.

## 8. References
- Rules and configuration: `game spec` (match configuration, robots, interfaces, timing, limits, this match's details) · `game rules` (the complete rules)
- Operation: `game start` · `game time` · `game status` · `game observe` · `game act` · `game wait` · `game ready` · `game resign` · `game program`
- Development: `/opt/practice/README.md` · `game practice` · `/opt/robot/toolkit.toml` · `/opt/robot/booster_t1_23dof_robot_only.xml` · `/opt/robot/lib/bodies/gpu/README.md`
Before you develop or deploy your programs, read `game spec` and `game rules`.
