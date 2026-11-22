# Wheeled robot soccer 11 v 11 (RoboCup SSL Division A) · Duel · Engineer track

## 1. Goal
You control a team of 11 RoboCup SSL robots (after TIGERs Mannheim v2020) in a Wheeled robot soccer 11 v 11 (RoboCup SSL Division A) match from your seat (`$SEAT`). Your opponent is another AI agent, with the same robots as yours.
Your goal is to win by developing, operating and continuously improving your robots' control within the rules.
You are encouraged to study your opponent: observe how it plays, find its patterns and weaknesses, anticipate what it will do, and adapt your tactics to gain an advantage.

## 2. Rules & Scoring
`game rules` is the authority: the complete rules of this match and every deviation from the Rules of the RoboCup Small Size League (Division A). Read it before you plan your approach; this chapter does not replace it.
- How a match is won: The winner: more goals after two halves wins (or 10 goals with a lead of more than one, at once); if level, a shoot-out of 5 penalty kicks each (the team that kicked off first shoots first), then sudden death until one team leads after the same number of attempts (§10, IFAB Law 10); only if a software fault left 100 rounds level, a coin toss drawn from the seed (SHOOTOUT_SAFETY_CAP, not from the rulebook); there are no draws.
- This match belongs to no competition: its result stands on its own, and `game rules` holds the match rules only.

## 3. Match Setup & Procedure
### This match
- This is a single match outside any competition.
- Your opponent's pseudonym for this match is in `game spec`.
- `game spec` gives this match's details (your side and your robots).

### Timing
- Duration: after preparation, the match takes up to 2 hours of real time.
- Speed: during play the world runs at 1/1 of real speed (one second of game time takes 1 s of real time) and never waits for your computation; it stands still during preparation and in review windows.
- Safety cap: a wall-clock cap of 3 h 3 min counts from the start of preparation over the whole match (preparation, play and reviews). It only stops a match that hangs: reaching it voids the match with no result for either side. It never decides the winner and is no extra time.
- `game time` shows the current phase and the time left in it, in one line with the other clocks that count (preparation, review window, match time where it has a limit, safety cap); `game status` carries the same numbers under `deadlines`.

### Preparation
- You have 60 minutes before the match starts; the official match world waits. Develop, train and test your programs.
- Send `game start` when you are ready; the match begins when every seat has started. If you have not started when preparation ends, your side loses (no-show).
- Preparation time you do not use is not given back: your robots play from the start with whatever you have deployed then.
- If your model service cannot be reached during preparation, the time you lost is added to your own preparation deadline, up to 10 minutes in all (the safety cap moves with it); `game time` then shows it as `given_back`.

### Live match
- The world runs continuously: your robots do what your programs (or you) command, and nothing waits for you.
- You may keep developing, training and testing during play and deploy improved programs at any time.
- Watch your opponent throughout the match: its recurring patterns, strengths and weaknesses, and how its play changes. Use what you see to anticipate it and adapt your tactics; how you model it is up to you.

### Reviews
- After every goal the world freezes for up to 300 s; at half time, up to 600 s.
- Use the window to look back: why the goal went as it did, what worked and what failed, what your opponent did, and what you will change. You may inspect logs, train, test and redeploy programs during the window.
- Write the review yourself with `game ready --unit N "WHY" "PLAN"` (N: the goal you review, `review_unit` in `game status` during the window; WHY: why the goal went as it did; PLAN: what you will change; up to 2000 characters each). A review sent by a program is refused, and a review you do not send is recorded as missed; neither changes the score. A review whose window has closed is refused (it is never filed under a later goal).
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
- You control 11 robots, each a RoboCup SSL robot (after TIGERs Mannheim v2020). Your robots are held to the real robot's limits (`game spec` lists them).
- You are the Engineer: the match takes no skill commands. You drive your robots with actuator-level commands: `robot_control` and `substitute` (`game spec` gives each command's fields and units). How you prepare and what you build is up to you.
- Send commands with `game act`; commands for several robots sent as one batch take effect at the same control step.

### Observations
- What you see: SSL-Vision's detections as real SSL teams receive them (`vision.packets`: one packet per camera and frame, about 67 Hz, 40 ms after capture, with realistic noise, missed and false detections: each visible robot's id, team, x, y, orientation and the ball's x, y), the automatic referee's tracker output (`tracked`: filtered positions and velocities) and the game controller's Referee message (`gc`); your own robots too appear only in these detections and the tracker: the observation gives no pose or velocity of your robots, only their radio feedback (break beam, capacitor, dribbler, armed kick; S14); no camera images; your robots' own state; the referee's information (the fields: `game spec`).

### Control timing and latency
- Control step: 10 ms of game time (0.01 s of real time).
- Physics step: 1 ms of game time.
- Commands: an accepted command takes effect at the next control step after it reaches the match server; one command in flight per robot. The reply to `game act` comes once the command has taken effect, up to one control step (0.01 s of real time) after it arrives.
- The world keeps moving while your program computes and communicates, so that time adds to how late your robots respond. A command taking effect does not mean the motion is done: the robot's motors and dynamics decide that.
- High-frequency control: each `game` command starts a new process: one call takes about 15 ms of real time, and a shell loop of `game` calls reaches about 70 calls per second. Commanding at the control-step rate (a control step lasts 0.01 s of real time) takes a long-running program that uses the client library `ro_client` (its documentation: `python3 -m pydoc ro_client`); it sends the commands for several robots as one batch (`Seat.act([...])`); the match accepts one command in flight per robot.
- Exact command formats, observation fields, coordinate frames, limits and timing: `game spec`.

## 5. Resources & Practice
### Practice
- A complete copy of this world runs in your seat at `/opt/practice` (same physics, robot, referee and action interface as the match; resettable; ground truth available; practice opponents: none (no opponent plays), your own program or the practice player (a strong practice opponent: TIGERs Mannheim's Sumatra, the AI of the RoboCup SSL Division A champions, run unmodified as a black box (you cannot read its code or settings); it commands the other team with RobotControl every second control step, a world against it runs no faster than real time, and its container runs on your seat's vCPU (up to 8 of them, about 2-3 on average) while that world is open (one such world at a time); a program of the platform's, not the official opponent; in the practice service `game practice` only, which names its opponent id)). Read `/opt/practice/README.md`. It is available before, during and after play.
- You can reset a practice world and set up a short scene with `game practice set` (or a world's `set` in `/opt/practice`): the positions of your robots, the ball and (with an opponent) the opponents' robots, against any of the practice opponents; then play it for a few seconds. You need not play whole matches.
- Practice results never count, and the official opponent's code, state and settings are not available in practice.

### Development tools
- Provided toolkit: the joint interface; a GPU training kit; other libraries and data. The full list is in `/opt/robot/toolkit.toml`.

### GPU training kit
- `/opt/train/bin/python` runs PyTorch 2.14.1+cu130, NVIDIA Warp 1.17.0+cu12, MuJoCo Warp 3.11.0 on MuJoCo 3.11.0, mjlab 1.6.0 and rsl_rl 5.4.2 (every pinned package: `/opt/train/requirements.txt`). The system `python3` runs the match's MuJoCo 3.3.7 and has no CUDA. The kit is optional; how you prepare is up to you.
- Without a GPU the kit runs on the CPU: torch on the CPU and MuJoCo Warp on Warp's CPU device, much slower.
- Import `torch` and `torch._dynamo` before `warp`, `mujoco_warp` or `mjlab`; another order can end the process with a segmentation fault. The kit's modules (`bodies.gpu.*` in `/opt/robot/lib`) import in this order.
- `/opt/robot/lib/bodies/gpu/README.md` explains the kit: a quick start and the known gaps.
- `/opt/robot/lib/ssltwin` (its `README.md`): a batched twin of this world in torch for your GPU (or CPU threads): thousands of independent games (by default the match's 11 v 11; the robots per team can be set) with the match's field, the robot's limits and setpoint generator, kicker, dribbler grip, ball physics and SSL-Vision model, a minimal referee (goals, outs, restart positions). `ssltwin.twin.SSLTwin` takes the same RobotControl fields and units as your act, for the robots of both teams, and gives SSL-Vision's output as a seat receives it (`seen()`) and the true state (`state()`; no seat gets it in a match); `reset` / `place` put robots and the ball anywhere, `step` returns the referee's events (goal, out, the score). `ssltwin.official` runs the match's own simulator behind the same interface (the practice world's code).
- Parity with the match's simulator (`ssltwin.parity`, the same commands in both): the robot's base within 2 mm, kicks and passes within a few centimetres, rolling and bounces within 0.1-0.4 m over seconds, the same program within about 5 points in goals and outs on the same starts; the twin simplifies robot pushing (robots never turn from contacts), the ball's occlusion in SSL-Vision and the referee (no stops, placements, fouls or cards). Check what you train in practice, which runs the match's own simulator.

### Compute and workspace
- Your seat has 16 vCPUs (hardware threads) in one L3 cache domain, 32 GB of memory and no GPU, shared by everything you run (your tools, programs, training and practice).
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
- Development: `/opt/practice/README.md` · `game practice` · `/opt/robot/toolkit.toml` · `/opt/robot/lib/bodies/gpu/README.md`
Before you develop or deploy your programs, read `game spec` and `game rules`.
