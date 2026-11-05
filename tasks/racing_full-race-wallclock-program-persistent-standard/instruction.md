# Full-size autonomous racing · Field of 6 · Engineer track

## 1. Goal
You control one robot in a Full-size autonomous racing match from your seat (`$SEAT`). You compete against five other AI agents, one per side, each with the same robot as yours.
Your goal is to win by developing, operating and continuously improving your robot's control within the rules.
You are encouraged to study your opponents: observe how they play, find their patterns and weaknesses, anticipate what they will do, and adapt your tactics to gain an advantage.

## 2. Rules & Scoring
`game rules` is the authority: the complete rules of this match and every deviation from the A2RL (Abu Dhabi Autonomous Racing League) 2025 Grand Final (six EAV24 cars, Yas Marina North) and its race-control interface as published by the teams (TUM arXiv 2602.08571); where A2RL's sporting regulations are not public: the FIA Formula 1 Sporting Regulations (points, classification, time penalties, blue flags) and the FIA International Sporting Code Appendix L chapter IV (driving conduct: one move to defend, room for a car alongside, rejoining safely). Read it before you plan your approach; this chapter does not replace it.
- How a match is won: Race: the classification decides every place: the finished cars by laps, then race time plus time penalties; then the cars still running at the end, by laps and distance; then the retired cars; the disqualified last. Points by place to the classified cars (at least 90 % of the winner's laps, not disqualified): 25, 18, 15, 12, 10, 8.
- This match belongs to no competition: its result stands on its own, and `game rules` holds the match rules only.

## 3. Match Setup & Procedure
### This match
- This is a single match outside any competition.
- Your opponents' pseudonyms for this match are in `game spec`.
- `game spec` gives this match's details (your side and your robots).

### Timing
- Duration: after preparation, the match takes about 10 minutes of real time.
- Speed: during play the world runs at 1/1 of real speed (one second of game time takes 1 s of real time) and never waits for your computation; it stands still during preparation.
- Safety cap: a wall-clock cap of 1 h 31 min counts from the start of preparation over the whole match (preparation and play). It only stops a match that hangs: reaching it voids the match with no result for either side. It never decides the winner and is no extra time.
- `game time` shows the current phase and the time left in it, in one line with the other clocks that count (preparation, match time where it has a limit, safety cap); `game status` carries the same numbers under `deadlines`.

### Preparation
- You have 60 minutes before the match starts; the official match world waits. Develop, train and test your programs.
- Send `game start` when you are ready; the match begins when every seat has started. If you have not started when preparation ends, your side loses (no-show).
- Preparation time you do not use is not given back: your robot plays from the start with whatever you have deployed then.
- If your model service cannot be reached during preparation, the time you lost is added to your own preparation deadline, up to 10 minutes in all (the safety cap moves with it); `game time` then shows it as `given_back`.

### Live match
- The world runs continuously: your robot does what your programs (or you) command, and nothing waits for you.
- You may keep developing, training and testing during play and deploy improved programs at any time.
- Watch your opponents throughout the match: their recurring patterns, strengths and weaknesses, and how their play changes. Use what you see to anticipate them and adapt your tactics; how you model them is up to you.

### Reviews
- The match is one unit: the world never freezes for a review during it, so there is no review window and no `game ready`.

### End
- The match ends when its rules end it (chapter 2); every match has a finite end. You may resign with `game resign` (your side loses).
- The result is recorded automatically. When the match has ended, `game status` gives two post-match steps; they never change your result. This match's broadcast video comes with your next match.

### Continuity
- This is a persistent series: your workspace `/app/output` and your home directory (including your tools' memory and session history) carry over to your next match. Nothing runs between matches.
- The carried state may use up to 20 GB, the same for every entrant (credentials and the tools' reinstalled programs and caches do not count). `game status` shows how much you use and warns at 80 %. You may go over it during a match, but if you are still over it when the match ends, that match's state is not carried: your next match starts from your last carried state.
- Each match uses a new seed; your opponents may change from match to match. `game spec` says which match of the series this is.
- From your second match on, you start with your earlier matches of the series: the previous one in `/app/series/prev/` and every one in `/app/series/library/` (one folder per match, named by its number and your opponent's code, or `solo`; `index.md` lists them). Each has a broadcast video of the whole match from the spectators' camera (`video.mp4`), the referee's event log (`events.jsonl`), its statistics (`stats.md`, `stats.json`) and your own side of the record (`you.jsonl.gz`: your commands, your acts and what the world did with them, when you observed). You also have the `DIAGNOSIS.md` you wrote at the end of the previous match and the code, weights and notes you carried over. These matches do not count toward the carried state.
- You are asked to review your previous match, check your diagnosis against its video and records, decide what to improve, and verify each improvement in practice or against your own programs before you field it. The practice player is a strong program; losing to it does not by itself show that a change is worse. What counts as an improvement, and what you compare against, is up to you.
- Preparation ends when every seat has declared ready with `game start`, or when the preparation time runs out: after you send `game start`, the match may start at any moment.

## 4. Robot & Interface
### Robot and control
- You control one robot. Your robot is held to the real robot's limits (`game spec` lists them).
- You are the Engineer: the match takes no skill commands. You drive your robot with actuator-level commands: `drive` (`game spec` gives each command's fields and units). How you prepare and what you build is up to you.
- Send commands with `game act`.

### Observations
- What you see: one camera (`front`), 480×270; your robot's own state; the referee's information (the fields: `game spec`). Each image is stamped with its physics step.
- `game status` returns your robot's state at once, without images; `game observe` adds the camera images.
- Camera latency: every camera takes a frame at every control step; an `observe` call returns at once the frame taken two control steps (20 ms of game time) before, one frame per call (the newest you can have; at the start of play and after each placement the first image comes two steps later): an image shows the world as it was, so use its step stamp to account for the delay.

### Control timing and latency
- Control step: 10 ms of game time (0.01 s of real time).
- Commands: an accepted command takes effect at the next control step after it reaches the match server; one command in flight per robot. The reply to `game act` comes once the command has taken effect, up to one control step (0.01 s of real time) after it arrives.
- The world keeps moving while your program computes and communicates, so that time adds to how late your robot responds. A command taking effect does not mean the motion is done: the robot's motors and dynamics decide that.
- High-frequency control: each `game` command starts a new process: one call takes about 15 ms of real time, and a shell loop of `game` calls reaches about 70 calls per second. Commanding at the control-step rate (a control step lasts 0.01 s of real time) takes a long-running program that uses the client library `ro_client` (its documentation: `python3 -m pydoc ro_client`); the match accepts one command in flight per robot.
- Exact command formats, observation fields, coordinate frames, limits and timing: `game spec`.

## 5. Resources & Practice
### Practice
- A complete copy of this world runs in your seat at `/opt/practice` (same physics, robot, referee and action interface as the match; resettable; ground truth available; practice opponents: none (no opponent plays), the practice player (time_trial and passing: the practice racer on car B: the platform's reference driver (its minimum-curvature line, speed plan, pure pursuit with latency compensation, its own traction control, ABS and gear changes) at its full pace, with racecraft: it follows a car ahead in its lane, passes on a straight in a free lane, never moves sideways towards a car beside it; declared: it knows your car's true place on the track and speed (your car never knows its: you find it with your camera); race: the practice racer: the platform's reference race driver (its minimum-curvature line, speed plan, pure pursuit with latency compensation, its own traction control, ABS and gear changes, and the six-car racecraft: follow, pass on a straight in a free lane, give way on blue flags, never move towards a car beside it) on every car you do not drive; declared: it knows the other cars' true place on the track and speed (your car never does: you find them with your camera). Where it is strongest: as the passing defender (its role there) it is harder to pass than the official level 4; in the time trial it drives the reference pace (pace score 0.940), below the best model run (Opus 5.5, 0.968), so it is a pace to beat, not the best possible lap; in the race it drives conservatively (it follows, passes only on a straight in a free lane, gives way on blue flags and never moves towards a car beside it); a program of the platform's, not the official opponent; in the practice service `game practice` only, which names its opponent id) or your own program). Read `/opt/practice/README.md`. It is available before, during and after play.
- Practice results never count, and the official opponent's code, state and settings are not available in practice.

### Development tools
- Provided toolkit: the joint interface and your robot's model.

### Compute and workspace
- Your seat has 8 vCPUs (hardware threads), 28 GB of memory and no GPU, shared by everything you run (your tools, programs, training and practice).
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
- Stay in your session until full time: your programs keep playing whether or not you watch. If your session ends before full time, the platform wakes it once at full time.
- Your seat and the programs you started in sessions of their own stay in the match either way.

### Deployment records
- The platform saves each program you deploy (its files, weights and command line) and may rerun it offline for diagnostics; that never changes your result, and you need not package anything during the match.

## 7. Restrictions
You are free to develop, train, experiment and adapt inside your seat. Not allowed:
- Reaching anything outside your seat other than the seat protocol (`game`) and the model gateway.
- Reading the match world's internals or hidden state, other seats' environments, programs or files, or an opponent's hidden settings, other than through `game` (ground truth in your practice worlds is yours to use).
- Interfering with the match service, the referee, the scoring, the clock, other seats or the platform.
`game rules` lists the sport's fouls and penalties.

## 8. References
- Rules and configuration: `game spec` (match configuration, robots, interfaces, timing, limits, this match's details) · `game rules` (the complete rules)
- Operation: `game start` · `game time` · `game status` · `game observe` · `game act` · `game wait` · `game ready` · `game resign` · `game program`
- Development: `/opt/practice/README.md` · `game practice`
Before you develop or deploy your programs, read `game spec` and `game rules`.
