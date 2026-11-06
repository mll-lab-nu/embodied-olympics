# Robot baseball · Fixed opponent · Engineer track

## 1. Goal
You control a team of five legged humanoids (Unitree G1, 29 DOF) in a Robot baseball match from seat `A`. Your opponent is a scripted team built into the world (one of the levels L1-L4, set for each match; `game spec` names it).
Your goal is to win by developing, operating and continuously improving your robots' control within the rules.
You are encouraged to study your opponent: observe how it plays, find its patterns and weaknesses, anticipate what it will do, and adapt your tactics to gain an advantage.

## 2. Rules & Scoring
`game rules` is the authority: the complete rules of this match and every deviation from the MLB Official Baseball Rules (OBR). Read it before you plan your approach; this chapter does not replace it.
- How a match is won: The winner: more runs; level after the two innings, up to 2 extra innings, each half begun with the batter due last in that half on second (Little League's tournament tie-breaker); still level after them (not from the rulebook): more hits; then fewer walks issued; then (last resort) a drawing of lots made from the match seed; there are no draws.
- This match belongs to no competition: its result stands on its own, and `game rules` holds the match rules only.

## 3. Match Setup & Procedure
### This match
- This is a single match outside any competition.
- The platform runs your opponent under your timing and information: its commands take effect at the next control step after the world state they answer, as yours do, and it sees the world only through what your seat gets, camera images two control steps late as yours. Declared exceptions, which concern information only (`game spec` names those of your level): L1, L2, L3: its sight is a geometric model of the broadcast, centre-field and its own fielders' head cameras (no image drawn: the frame budget): a look every 2 control steps (40 ms) at the ball as it was 2 steps before (as old as your images: the camera latency), the head cameras posed as they are now; its noise and misses fitted to the camera reference (D13); L4: the BOSS reads the true world state instead of cameras: the ball's position, velocity and spin, every robot's state (your runners too), 2 control steps old as your images are, and the umpire's contact calls (D14); L4: the BOSS reads your commands 2 control steps after they take effect (the camera latency): your batter's rows sent before its pitch that turn the waist 0.5 rad are a committed swing, and it throws its chase pitch, not at three balls nor after 2 reads your batter did not swing at (D14).
- `game spec` gives this match's details (your side and your robots, the opponent's level).

### Timing
- Duration: after preparation, the match takes about 15 minutes of real time.
- Speed: during play the world runs at 1/1 of real speed (one second of game time takes 1 s of real time) and never waits for your computation; it stands still during preparation and in review windows.
- Safety cap: a wall-clock cap of 4 h 7 min counts from the start of preparation over the whole match (preparation, play and reviews). It only stops a match that hangs: reaching it voids the match with no result for either side. It never decides the winner and is no extra time.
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
- After every half-inning the world freezes for up to 120 s.
- Use the window to look back: why the half-inning went as it did, what worked and what failed, what your opponent did, and what you will change. You may inspect logs, train, test and redeploy programs during the window.
- Write the review yourself with `game ready --unit N "WHY" "PLAN"` (N: the half-inning you review, `review_unit` in `game status` during the window; WHY: why the half-inning went as it did; PLAN: what you will change; up to 2000 characters each). A review sent by a program is refused, and a review you do not send is recorded as missed; neither changes the score. A review whose window has closed is refused (it is never filed under a later half-inning).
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
- You control five robots, each a legged humanoid (Unitree G1, 29 DOF). Your robots are held to the real robot's limits (`game spec` lists them).
- You are the Engineer: the match takes no skill commands. You drive your robots with actuator-level commands: `joints`, `plan`, `release`, `drop_bat`, `align` and `batch` (`game spec` gives each command's fields and units). How you prepare and what you build is up to you.
- Send commands with `game act`; commands for several robots sent as one batch take effect at the same control step.

### Observations
- What you see: three cameras (`b1`, `broadcast`, `centrefield`); each head camera is the real G1's Intel RealSense D435i colour camera (69.4 x 42.5 deg), fixed on the trunk and mounted level: the G1 has no neck, so a robot looks elsewhere by turning its waist, leaning its trunk or turning its body; the broadcast's two cameras are fixed, behind the backstop and behind the pitcher; your robots' own state; the referee's information (the fields: `game spec`). Each image is stamped with its physics step.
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
- A complete copy of this world runs in your seat at `/opt/practice` (same physics, robot, referee and action interface as the match; resettable; ground truth available; practice opponents: none (no opponent plays), your own program or the practice player (a program of the platform's, not the official opponent; in the practice service `game practice` only, which names its opponent id)). Read `/opt/practice/README.md`. It is available before, during and after play.
- You can reset a practice world and set up a short scene with `game practice set` (or a world's `set` in `/opt/practice`), against any of the practice opponents; then play it for a few seconds. You need not play whole matches.
- Practice results never count, and the official opponent's code, state and settings are not available in practice.

### Development tools
- Provided toolkit: the joint interface; robot models; a simulator of your robot with the match's execution chain; actuator and motor models; kinematics libraries; a GPU training kit; other libraries and data. The full list is in `/opt/ro/toolkit.toml`.

### GPU training kit
- `/opt/train/bin/python` runs PyTorch 2.14.1+cu130, NVIDIA Warp 1.17.0+cu12, MuJoCo Warp 3.11.0 on MuJoCo 3.11.0, mjlab 1.6.0 and rsl_rl 5.4.2 (every pinned package: `/opt/train/requirements.txt`). The system `python3` runs the match's MuJoCo 3.3.7 and has no CUDA. The kit is optional; how you prepare is up to you.
- Import `torch` and `torch._dynamo` before `warp`, `mujoco_warp` or `mjlab`; another order can end the process with a segmentation fault. The kit's modules (`bodies.gpu.*` in `/opt/robot/lib`) import in this order.
- The official GPU twin (`bodies.gpu.twin`): `GpuTwin("/opt/ro/g1_batter_twin.xml", "/opt/ro/g1_batter_chain.json", num_envs=4096)` (the Unitree G1, an offence robot (the batter, the runners; no bat)) and `GpuTwin("/opt/ro/g1_fielder_twin.xml", "/opt/ro/g1_fielder_chain.json", num_envs=4096)` (the Unitree G1, a defence robot (the pitcher, the fielders, the catcher; the glove and the throwing hand)) runs thousands of copies of the match robot on the GPU and executes your rows as the match does (the chain file: row limiter, action latency, PD, motor curves, limits). `bodies.gpu.rl` wraps it as rsl_rl's VecEnv (no task: you write it); `bodies.gpu.mjlab_compat` gives mjlab the same robot and chain. The twin holds your robot and what its model file adds, nothing else of the match world; check what you build in practice, which runs the match's own simulator.
- The parity test (`bodies.gpu.parity`) compares a twin with the match's own CPU execution of the same robot: open loop, the joints within 0.05 rad and the root within 0.01 m for 2 s; root held in the air, the joints within 0.002 rad for 4 s; closed loop, the joints within 0.05 rad and the root within 0.01 m for 1 s. After impacts single trajectories drift apart; their statistics agree.
- `/opt/robot/lib/bodies/gpu/README.md` explains the kit: a quick start and the known gaps.
- The twins' rows command all 29 joints (legs, waist, arms; Unitree's order) as your joints and plan commands do: one row per 20 ms control step held over the 2 ms physics steps, the joint ranges and speed limits (saturated in the twin; the match refuses such a plan), your kp up to the simulator's stability bound and any kd (a command without them: the platform's gains, the legs Unitree's deployment PD, the waist and arms the body's [lowlevel.default]), feed-forward torques, Unitree's torque-speed curves and URDF torques, the PD's damping implicit, the joint sensing on (the encoders' quantum and noise, bodies/sensing.py); no action latency (a command acts at the next control step); the rest pose is the role's placing without a stance (the legs' stance, the role's ready pose, the soles on the ground).
- At every pitch the match places your robots and holds their legs until your first command replaces the hold: the stance gains 1000 / 20 with the stance's static leg torques fed forward (the batter, the pitcher and the catcher in their own stances; the observation's robots[R] joints, gains and tau_ff show it). The twin's reset does not hold: send those gains and torques with your first rows to start as the match does.
- Each twin is one robot alone on the match's ground: no bat in the batter's hands (the match's bat, 0.454 kg, is a free body held by two equality constraints, so a swing carries it), no ball (a caught ball is held in the glove or the hand by a weld), no field, fence, umpire or other robot; check what you build in the practice world, which runs the match's simulator.
- Parity with the match's MuJoCo 3.3.7 (the sport's GPU kit test, test_gpu_kit.py; the CPU chain steps the open-control arbiter's commands bit for bit, the joint sensing on; an RTX 4090, NVIDIA driver 595, the kit 0.2.0): up to the first impact (a foot set down again at 0.8-0.9 s open loop, 0.3 s closed loop) the joints within 1.3e-3 rad and the pelvis within 0.7 mm open loop and within 7e-3 rad and 1.1 mm closed loop; with the pelvis held in the air the joints within 2e-6 rad up to the first self-contact (the batter 0.36 s, the fielder 2.47 s). Over the whole 4 s, where the robot falls on both sides alike (the pelvis drops 0.65-0.73 m on both), the joints differ by up to 0.27 rad and the pelvis by up to 9 cm: after impacts single trajectories drift apart; statistics agree. The twins' joint sensing noise has the match's standard deviations within 0.5 %.
- The field twin: FieldTwin in /opt/ro/lib/field_gpu.py runs the match's whole field in every world (the model /opt/ro/g1_field_twin.xml: the nine G1s, each under its role's chain above, the ball, the bat, the ground, the outfield fence, the backstop net; the robots touch each other and the ball), places the robots as the match places a pitch, and damps and stands up fallen robots as the match does; UmpireMixin in /opt/ro/lib/umpire_gpu.py adds the referee's calls as events per world (pitch, strike, ball, foul tip, hit by pitch, in play, fair, foul, fly caught, home run, ground-rule double, base touched, force out, tag out, run); there is no score, count or reward. Against the match's world from the same state under the same commands (test_gpu_kit.py, seat/field_parity.py; an RTX 4090, the kit 0.2.0): all nine robots' joints within 0.012 rad and pelvises within 1.7 mm up to the first impact, the same falls at the same physics steps, the umpire's geometry the referee's (the tag's distance within 6.4 mm). 1024 worlds step 3800 world control steps per second in 1.9 GB on the RTX 4090. Parked offence slots stay in the air off the field (the match parks them under the ground).
- The ball: in FieldTwin alone the ball and the bat are plain MuJoCo bodies; BallMixin in /opt/ro/lib/ball_gpu.py adds what the match computes around MuJoCo, per world and per 2 ms physics step: the air's drag, lift and spin decay; the bat in the batter's hands (its two equality constraints switched per world; arm_bat, drop_bat); the ball off the bat (the swept touch and the rigid-body impulse with the bat's restitution and friction); the glove's catch weld drawn into the pocket, spills, the throwing hand's slips, the transfer, drops on a fall, scheduled releases with their timing scatter (give, schedule_release) and the 0.1 s after a release when the ball meets neither the glove nor the hands that let it go (there the releasing robot's glove and hands are soft in that world: MuJoCo Warp cannot switch contact bits per world). Events bat, catch, transfer, release, slip, drop, ball_ground, ball_fence, ball_net, ball_robot; FullTwin = UmpireMixin + BallMixin + FieldTwin, the umpire reading the ball's holder and the bat's slot. PitchSampler gives incoming pitches from the pitcher's hand aimed to cross the plate's plane in the ranges you ask (strikes, balls; defaults the practice world's pitching machine's bounds). Against the match's world from the same state under the same commands (256 cases each, the joint sensing off; an RTX PRO 6000, the kit 0.2.0): the flight within 0.05 mm (p95) to its first contact and that contact (ground, fence or net) at the same control step; the bat met in the same cases (99 %), the exit velocity within 0.17 m/s (p95) and the contact point within 1.2 mm; the same catches at the same step, the ball held within 0.12 mm; the same releases and slips, the release speed within 0.007 m/s. With a pitch every second in every world, 4096 worlds of FullTwin step 5900 world control steps per second on the RTX PRO 6000 (FieldTwin alone 6200 in the same run).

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
- Reading the match world's internals or hidden state, other seats' environments, programs or files, or an opponent's hidden settings, other than through `game` (ground truth in your practice worlds is yours to use).
- Interfering with the match service, the referee, the scoring, the clock, other seats or the platform.
- Having a program write or send your reviews.
`game rules` lists the sport's fouls and penalties.

## 8. References
- Rules and configuration: `game spec` (match configuration, robots, interfaces, timing, limits, this match's details) · `game rules` (the complete rules)
- Operation: `game start` · `game time` · `game status` · `game observe` · `game act` · `game wait` · `game ready` · `game resign` · `game program`
- Development: `/opt/practice/README.md` · `game practice` · `/opt/ro/toolkit.toml` · `/opt/robot/lib/bodies/gpu/README.md`
Before you develop or deploy your programs, read `game spec` and `game rules`.
