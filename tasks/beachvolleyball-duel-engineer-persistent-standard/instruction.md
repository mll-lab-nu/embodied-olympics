# Beach volleyball 2 v 2 · Duel · Engineer track

## 1. Goal
You control a team of two legged humanoids (Unitree G1, 29 DOF) in a Beach volleyball 2 v 2 match from your seat (`$SEAT`). Your opponent is another AI agent, with the same robots as yours.
Your goal is to win by developing, operating and continuously improving your robots' control within the rules.
You are encouraged to study your opponent: observe how it plays, find its patterns and weaknesses, anticipate what it will do, and adapt your tactics to gain an advantage.

## 2. Rules & Scoring
`game rules` is the authority: the complete rules of this match and every deviation from the FIVB Official Beach Volleyball Rules 2025-2028. Read it before you plan your approach; this chapter does not replace it.
- How a match is won: The winner: rally scoring: the side that wins a rally scores; the set goes to 15 with a 2-point lead, and at 16-all the next point wins, so every match has a winner; there are no draws.
- This match belongs to no competition: its result stands on its own, and `game rules` holds the match rules only.

## 3. Match Setup & Procedure
### This match
- This is a single match outside any competition.
- Your opponent's pseudonym for this match is in `game spec`.
- `game spec` gives this match's details (your side and your robots).

### Timing
- Duration: after preparation, the match takes about 10 minutes of real time.
- Speed: during play the world runs at 1/1 of real speed (one second of game time takes 1 s of real time) and never waits for your computation; it stands still during preparation and in review windows.
- Safety cap: a wall-clock cap of 2 h 29 min counts from the start of preparation over the whole match (preparation, play and reviews). It only stops a match that hangs: reaching it voids the match with no result for either side. It never decides the winner and is no extra time.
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
- After every rally the world freezes for up to 25 s.
- Use the window to look back: why the rally went as it did, what worked and what failed, what your opponent did, and what you will change. You may inspect logs, train, test and redeploy programs during the window.
- Write the review yourself with `game ready --unit N "WHY" "PLAN"` (N: the rally you review, `review_unit` in `game status` during the window; WHY: why the rally went as it did; PLAN: what you will change; up to 2000 characters each). A review sent by a program is refused, and a review you do not send is recorded as missed; neither changes the score. A review whose window has closed is refused (it is never filed under a later rally).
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
- You control two robots, each a legged humanoid (Unitree G1, 29 DOF) with 29 actuated joints (arms 2 × 7, waist 3, legs 2 × 6). Your robots are held to the real robot's limits (`game spec` lists them).
- You are the Engineer: the match takes no skill commands. You drive your robots with actuator-level (joint-level) commands: `joints` and `plan` (`game spec` gives each command's fields, units and the joint order). How you prepare and what you build is up to you.
- Send commands with `game act`; commands for several robots sent as one batch take effect at the same control step.

### Observations
- What you see: two cameras (`head1`, `head2`), 424×240; each head camera is the real G1's Intel RealSense D435i colour camera (69.4 x 42.5 deg), fixed on the trunk and tilted 30 deg up (a deviation: the real G1's looks 47.6 deg down): the G1 has no neck, so a robot looks elsewhere by turning its waist, leaning its trunk or turning its body; your robots' own state; the referee's information (the fields: `game spec`). Each image is stamped with its physics step.
- `game status` returns your robots' state at once, without images; `game observe` adds the camera images.
- Camera latency: every camera takes a frame at every control step; an `observe` call returns at once the frame taken two control steps (20 ms of game time) before, one frame per call (the newest you can have; at the start of play and after each placement the first image comes two steps later): an image shows the world as it was, so use its step stamp to account for the delay.

### Control timing and latency
- Control step: 10 ms of game time (0.01 s of real time).
- Commands: an accepted command takes effect at the next control step after it reaches the match server; one command in flight per robot. The reply to `game act` comes once the command has taken effect, up to one control step (0.01 s of real time) after it arrives.
- Actuator latency: this robot adds no actuator delay after a command takes effect.
- The world keeps moving while your program computes and communicates, so that time adds to how late your robots respond. A command taking effect does not mean the motion is done: the robot's motors and dynamics decide that.
- High-frequency control: each `game` command starts a new process: one call takes about 15 ms of real time, and a shell loop of `game` calls reaches about 70 calls per second. Commanding at the control-step rate (a control step lasts 0.01 s of real time) takes a long-running program that uses the client library `ro_client` (its documentation: `python3 -m pydoc ro_client`); it sends the commands for several robots as one batch (`Seat.act([...])`); the match accepts one command in flight per robot.
- Exact command formats, observation fields, coordinate frames, limits and timing: `game spec`.

## 5. Resources & Practice
### Practice
- A complete copy of this world runs in your seat at `/opt/practice` (same physics, robot, referee and action interface as the match; resettable; ground truth available; practice opponents: none (no opponent plays), the practice player (a program of the platform's, not the official opponent; in the practice service `game practice` only, which names its opponent id), `camera_partner` (the camera practice partner: a weak player program (weaker than level 1) that sees its side's camera images only, stands where placed and returns what it reaches; the default practice player is much stronger; in the practice service `game practice` only) or your own program). Read `/opt/practice/README.md`. It is available before, during and after play.
- You can reset a practice world and set up a short scene with `game practice set` (or a world's `set` in `/opt/practice`): a ball launched from the opponents' side, in a world without an opponent; then play it for a few seconds. You need not play whole matches.
- Practice results never count, and the official opponent's code, state and settings are not available in practice.

### Development tools
- Provided toolkit: the joint interface; robot models; a simulator of your robot with the match's execution chain; actuator and motor models; kinematics libraries; a GPU training kit; other libraries and data. The full list is in `/opt/ro/toolkit.toml`.
- Your robot's model: `/opt/ro/g1_robot_only.xml`.

### GPU training kit
- `/opt/train/bin/python` runs PyTorch 2.14.1+cu130, NVIDIA Warp 1.17.0+cu12, MuJoCo Warp 3.11.0 on MuJoCo 3.11.0, mjlab 1.6.0 and rsl_rl 5.4.2 (every pinned package: `/opt/train/requirements.txt`). The system `python3` runs the match's MuJoCo 3.3.7 and has no CUDA. The kit is optional; how you prepare is up to you.
- Import `torch` and `torch._dynamo` before `warp`, `mujoco_warp` or `mjlab`; another order can end the process with a segmentation fault. The kit's modules (`bodies.gpu.*` in `/opt/robot/lib`) import in this order.
- The official GPU twin (`bodies.gpu.twin`): `GpuTwin("/opt/ro/g1_twin.xml", "/opt/ro/g1_chain.json", num_envs=4096)` (the Unitree G1) runs thousands of copies of the match robot on the GPU and executes your rows as the match does (the chain file: row limiter, action latency, PD, motor curves, limits). `bodies.gpu.rl` wraps it as rsl_rl's VecEnv (no task: you write it); `bodies.gpu.mjlab_compat` gives mjlab the same robot and chain. The twin holds your robot and what its model file adds, nothing else of the match world; check what you build in practice, which runs the match's own simulator.
- The parity test (`bodies.gpu.parity`) compares a twin with the match's own CPU execution of the same robot: open loop, the joints within 0.05 rad and the root within 0.01 m for 2 s; root held in the air, the joints within 0.002 rad for 4 s; closed loop, the joints within 0.05 rad and the root within 0.01 m for 1 s. After impacts single trajectories drift apart; their statistics agree.
- `/opt/robot/lib/bodies/gpu/README.md` explains the kit: a quick start and the known gaps.
- The twin's rows command all 29 joints (legs, waist, arms; Unitree's order) as your joints command does: one row per 10 ms control step held over the 2 ms physics steps, saturated at the joint ranges and speed limits (as the match: counted, never refused), your kp / kd clipped at the simulator's stability bound (a row without them: the platform's gains, as the match's), feed-forward torques, the joint sensors' noise and resolution (bodies/sensing.py, as the match's), Unitree's torque-speed curves and URDF torques, the PD's damping implicit; no action latency (a command acts at the next control step); the rest pose and stand height are a placement's (the legs at the stance, the arms at rest, the pelvis at 0.793 m). The twin always takes all 29 targets: to leave the legs where they are (the match's 17-target command), repeat their last targets; the match's hold of the waist and arms before your first command (the servo gains with gravity compensation) is not in the twin.
- The twin is your robot alone on the match's sand (its collision plane and contact parameters), every name prefixed r0_ as in /opt/ro/lib/robot_sim.py (GpuTwin adds the prefix: site_pos('left_palm')): no net, no ball (even in the match the ball is not a MuJoCo body: it meets your palms and body by the world's impulse law, so a hit's push on the robot is not in the twin), no other robots, no referee, no wind (the court twin below has them); check what you build in the practice service, which runs the match's world.
- Parity with the match's MuJoCo 3.3.7 (the sport's GPU kit test test_gpu_kit.py; the CPU chain steps the match's OpenArbiter bit for bit, the joint sensors off and on; the 2 ms physics step and elliptic friction cones; measured on an RTX 4090 with MuJoCo Warp 3.11.0, warp 1.18.0 and torch 2.11 for CUDA 12.8, the kit's versions then): up to the first impact (a foot set down again at 1.37 s open loop, 0.28 s closed loop) the joints within 1e-3 rad and the pelvis within 0.01 mm open loop, within 2e-6 rad and 0.001 mm closed loop; with the pelvis held in the air the joints within 2e-7 rad up to the first self-contact (0.05 s: the right palm box touches the right thigh at rest) and within 0.005 rad over the whole 4 s. Over the whole 4 s free, where the robot falls on both sides alike (the pelvis drops 0.71 m on both), the joints differ by up to 0.08 rad and the pelvis by up to 20 mm: after impacts single trajectories drift apart; statistics agree. The twin's joint sensing noise has the match's standard deviations within 0.9 %.
- The court twin: CourtTwin in /opt/ro/lib/court_gpu.py (the model /opt/ro/g1_court_twin.xml, the numbers /opt/ro/g1_court.json, each robot on the chain of /opt/ro/g1_chain.json) is the match's court in every world: the four G1s of the two teams in one world (they meet as in the match: partners, opponents, round the net's ends), the net, the sand, the match's ball (/opt/ro/lib/ball_gpu.py: the flight in the wind at 1 ms steps; the palms, the body parts and the net by the match's impulse law with the push back on the robot; the server's carry and toss), the referee's events and outcomes every control step (referee.py's rules: the service and its clock, the three hits, the double contact, holding, the block, reaching over, the net, the antennae and under the net, in or out, the rally's cap), the score, the service turns, the halves switched every 5 points, falls stood up after 3 s (D11). Events and outcomes only, no rewards. The palm boxes collide as in the match: with the sand, the net, the other robots and, through its self-collision pairs, their own robot; the ball meets them by the impulse law. /opt/ro/lib/ball_shots.py samples legal services and balls coming over within ranges you give and flies balls without robots.
- Cross-world state transfer and the mirror: snapshot(ids) is a world's whole state (robots, chain, ball, rally, score, falls; its times relative to the world's clock) and restore(ids, snap) writes it into any worlds; mirror(x) turns a point or a velocity to the other half's frame and mirror_snapshot(snap) turns a world round with the teams' slots swapped (robots 0, 1 <-> 2, 3), so one program can play either side; launch(ids, p, v, at_step=k) starts a ball coming over in a world at its control step k.
- Parity of the court twin with the match's own world (tests/test_gpu_kit.py, seat/court_parity.py, seat/ball_parity.py; MuJoCo 3.3.7 against the kit's MuJoCo Warp on an RTX PRO 6000 Blackwell; joint sensing off on both sides): the referee decides as referee.py on 140,037 random rallies (all 19 outcomes, every field of the rally equal); the four robots' joints within 8.3e-6 rad and the pelvis within 0.006 mm up to their first contact other than the feet or the first physics step at which their feet touch the sand at a different number of points (float rounding on the GPU decides when a contact point of a tipping foot comes or goes: one of 32 copies of one world on MuJoCo Warp itself switches a step earlier and its joints then move 3e-3 rad apart), net touches, robots' contacts and the side at fault, falls and standing up at the same control step; the ball from the same state: the same touches (236 of 236 random contacts) and its velocity after them within 0.07 mm/s, its flight to the sand within 0.1 mm (1024 balls in winds up to 5 m/s), every sampled service and rally ball legal in the match (1020); with the four robots moving (512 worlds, 3 s), the first touch by the same robot and part in the same 1 ms step in 96 %, within 1 ms in 99.6 %, the ball's velocity after it within 0.0011 m/s (median). After contacts single trajectories drift apart (two copies of one world on MuJoCo Warp as well); a world written into other worlds or turned round (the teams' slots swapped) has the same rally, score and falls at every step, and its robots stay within 6.5e-6 rad, 0.0025 mm and 3.1e-4 deg of the original while the contact points agree (10 runs on an RTX PRO 6000 and an RTX 4090). Throughput on an RTX PRO 6000 Blackwell: 4096 worlds of four robots with the ball, about 30,000 world control steps (10 ms) a second.

### Compute and workspace
- Your seat has 16 vCPUs (hardware threads) in one L3 cache domain, 32 GB of memory and one GPU, shared by everything you run (your tools, programs, training and practice).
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
- Development: `/opt/practice/README.md` · `game practice` · `/opt/ro/toolkit.toml` · `/opt/ro/g1_robot_only.xml` · `/opt/robot/lib/bodies/gpu/README.md`
Before you develop or deploy your programs, read `game spec` and `game rules`.
