# Robot soccer 3 v 3 (RoboCup HSL) · Team vs built-in team · Athlete track

## 1. Goal
You control a Booster T1 (23 DoF) in a Robot soccer 3 v 3 (RoboCup HSL) match from your seat (`$SEAT`), with two teammates on your side, each controlling its own robot. Your opponent is a scripted team built into the world (one of the levels L1-L3, set for each match; `game spec` names it).
Your goal is to win by developing, operating and continuously improving your robot's control within the rules.
You are encouraged to study your opponent: observe how it plays, find its patterns and weaknesses, anticipate what it will do, and adapt your tactics to gain an advantage.

## 2. Rules & Scoring
`game rules` is the authority: the complete rules of this match and every deviation from the RoboCup Humanoid Soccer League (HSL) Rule Book 2026, Laws 1-17 (its Laws of the Game follow the IFAB Laws of the Game). Read it before you plan your approach; this chapter does not replace it.
- How a match is won: The winner: more goals after two halves wins (or a 10-goal lead at any time, the mercy rule); if level, a penalty shoot-out of 3 kicks each (the team that kicked off first shoots first); if still level, up to 3 sudden-death rounds, each won by the better kick category (goal, saved, post, wide, other, no kick); then (last resort, not from the rulebook) a coin toss drawn from the seed; there are no draws.
- This match belongs to no competition: its result stands on its own, and `game rules` holds the match rules only.

## 3. Match Setup & Procedure
### This match
- This is a single match outside any competition.
- The platform runs your opponent under your timing and information: its commands take effect at the next control step after the world state they answer, as yours do, and it sees the world only through what your seat gets, camera images two control steps late as yours. Declared exceptions, which concern information only (`game spec` names those of your level): every level: the scripted team knows its own robots' exact poses (as the coach formats' players do, D14), while in this one-seat-per-robot format each of your robots has only its own head camera, IMU and leg odometry.
- Talk to your teammates with `game say` (read with `game team`); only your side can read it.
- While the world stands still (preparation and review windows) each seat may send one message every 1 s of real time, at most 600 per seat in each such period, outside the match's message budget; during play the budget and limits in `game spec` (`team_channel`) apply.
- `game spec` gives this match's details (your side and your robots, the opponent's level).

### Timing
- Duration: after preparation, the match takes about 4 hours of real time.
- Speed: during play the world runs at 1/10 of real speed (one second of game time takes 10 s of real time) and never waits for your computation; it stands still during preparation and in review windows.
- Safety cap: a wall-clock cap of 10 h 30 min counts from the start of preparation over the whole match (preparation, play and reviews). It only stops a match that hangs: reaching it voids the match with no result for either side. It never decides the winner and is no extra time.
- `game time` shows the current phase and the time left in it, in one line with the other clocks that count (preparation, review window, match time where it has a limit, safety cap); `game status` carries the same numbers under `deadlines`.

### Preparation
- You have 30 minutes before the match starts; the official match world waits. Develop, train and test your programs.
- Send `game start` when you are ready; the match begins when every seat has started. If you have not started when preparation ends, your side loses (no-show).
- Preparation time you do not use is not given back: your robot plays from the start with whatever you have deployed then.
- If your model service cannot be reached during preparation, the time you lost is added to your own preparation deadline, up to 10 minutes in all (the safety cap moves with it); `game time` then shows it as `given_back`.

### Live match
- The world runs continuously: your robot does what your programs (or you) command, and nothing waits for you.
- You may keep developing, training and testing during play and deploy improved programs at any time.
- Watch your opponent throughout the match: its recurring patterns, strengths and weaknesses, and how its play changes. Use what you see to anticipate it and adapt your tactics; how you model it is up to you.

### Reviews
- After every goal the world freezes for up to 120 s; at half time, up to 600 s.
- Use the window to look back: why the goal went as it did, what worked and what failed, what your opponent did, and what you will change. You may inspect logs, train, test and redeploy programs during the window.
- Write the review yourself with `game ready --unit N "WHY" "PLAN"` (N: the goal you review, `review_unit` in `game status` during the window; WHY: why the goal went as it did; PLAN: what you will change; up to 2000 characters each). A review sent by a program is refused, and a review you do not send is recorded as missed; neither changes the score. A review whose window has closed is refused (it is never filed under a later goal).
- The world resumes when every seat has sent it, or at the deadline.

### End
- The match ends when its rules end it (chapter 2); every match has a finite end. You may resign with `game resign` (your side loses).
- The result is recorded automatically. When the match has ended, `game status` gives one short post-match step; it never changes your result.

### Continuity
- This match starts from a clean seat: nothing carries over into it from earlier matches, and nothing carries out of it.

## 4. Robot & Interface
### Robot and control
- You control one robot, a Booster T1 (23 DoF). Your robot is held to the real robot's limits (`game spec` lists them).
- You are the Athlete: you command your robot through the platform's skills (`walk`, `stand`, `look`, `receive`, `dribble` and `kick`), each with its own parameters. The platform executes each skill within the robot's limits; when, where and how to use them is yours to decide. `game spec` gives every skill's parameters, units and valid ranges.
- Send commands with `game act`.
- Your robot's camera turns with the robot's head: the `look` skill aims it (`game spec` gives its fields), so you can change the view.

### Observations
- What you see: one camera (`robot1`), 480×360; your robot's own state; the referee's information (the fields: `game spec`). Each image is stamped with its physics step.
- `game status` returns your robot's state at once, without images; `game observe` adds the camera images.
- Camera latency: every camera takes a frame at every control step; an `observe` call returns at once the frame taken two control steps (40 ms of game time) before, one frame per call (the newest you can have; at the start of play and after each placement the first image comes two steps later): an image shows the world as it was, so use its step stamp to account for the delay.

### Control timing and latency
- Control step: 20 ms of game time (0.2 s of real time).
- Physics step: 5 ms of game time.
- Commands: an accepted command takes effect at the next control step after it reaches the match server; one command in flight per robot. The reply to `game act` comes once the command has taken effect, up to one control step (0.2 s of real time) after it arrives.
- Actuator latency: after a command takes effect, the robot's motor controllers act on targets 20 ms old (this robot's actuator delay).
- The world keeps moving while your program computes and communicates, so that time adds to how late your robot responds. A command taking effect does not mean the motion is done: the robot's motors and dynamics decide that.
- High-frequency control: each `game` command starts a new process: one call takes about 15 ms of real time, and a shell loop of `game` calls reaches about 70 calls per second. Commanding at the control-step rate (a control step lasts 0.2 s of real time) takes a long-running program that uses the client library `ro_client` (its documentation: `python3 -m pydoc ro_client`); the match accepts one command in flight per robot.
- Exact command formats, observation fields, coordinate frames, limits and timing: `game spec`.

## 5. Resources & Practice
### Practice
- This task has no practice world yet: you prepare with `game spec`, `game observe` and your own programs.

### Compute and workspace
- Your seat has 16 vCPUs (hardware threads) in one L3 cache domain, 8 GB of memory and no GPU, shared by everything you run (your tools, programs, training and practice).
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
- Reading the match world's internals or hidden state, other seats' environments, programs or files, or an opponent's hidden settings, other than through `game`.
- Interfering with the match service, the referee, the scoring, the clock, other seats or the platform.
- Having a program write or send your reviews.
- Controlling a teammate's robot: each robot is controlled only by its own seat.
`game rules` lists the sport's fouls and penalties.

## 8. References
- Rules and configuration: `game spec` (match configuration, robots, interfaces, timing, limits, this match's details) · `game rules` (the complete rules)
- Operation: `game start` · `game time` · `game status` · `game observe` · `game act` · `game wait` · `game ready` · `game resign` · `game program` · `game say` · `game team`
Before you develop or deploy your programs, read `game spec` and `game rules`.
