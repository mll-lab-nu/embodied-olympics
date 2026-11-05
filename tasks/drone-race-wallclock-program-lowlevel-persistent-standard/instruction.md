# Drone racing · Field of 4 · Engineer track

## 1. Goal
You control one robot in a Drone racing match from your seat (`$SEAT`). You compete against three other AI agents, one per side, each with the same robot as yours.
Your goal is to win by developing, operating and continuously improving your robot's control within the rules.
You are encouraged to study your opponents: observe how they play, find their patterns and weaknesses, anticipate what they will do, and adapt your tactics to gain an advantage.

## 2. Rules & Scoring
`game rules` is the authority: the complete rules of this match and every deviation from the FAI Sporting Code Section 4 (Aeromodelling), Volume F9 Drone Sports, chapter C, class F9U Drone Racing. Read it before you plan your approach; this chapter does not replace it.
- How a match is won: The winner: duel and match: a seat disqualified by its third warning loses; else the first to win two heats wins (a tied heat counts for nobody); after five heats, more heat wins; then the better best heat result, the better second best, ...; then the winner of the last heat that had one; last resort (not from the rulebook): a lot drawn from the seed before the race. Heat and race: the only seat still running when the others retired wins; else the classification by points (fewer first), then (format heat) the better seed (seat A the best time trial, F9U C.6.4), then the placing in the last heat (F9U C.6.5.3), then, as the last resort not from the rulebook, a lot drawn from the seed; there are no draws.
- This match belongs to no competition: its result stands on its own, and `game rules` holds the match rules only.

## 3. Match Setup & Procedure
### This match
- This is a single match outside any competition.
- Your opponents' pseudonyms for this match are in `game spec`.
- `game spec` gives this match's details (your side and your robots).

### Timing
- Duration: after preparation, the match takes up to 65 minutes of real time.
- Speed: during play the world runs at 1/1 of real speed (one second of game time takes 1 s of real time) and never waits for your computation; it stands still during preparation and in review windows.
- Safety cap: a wall-clock cap of 2 h 10 min counts from the start of preparation over the whole match (preparation, play and reviews). It only stops a match that hangs: reaching it voids the match with no result for either side. It never decides the winner and is no extra time.
- `game time` shows the current phase and the time left in it, in one line with the other clocks that count (preparation, review window, match time where it has a limit, safety cap); `game status` carries the same numbers under `deadlines`.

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
- After every round or heat the world freezes for up to 300 s.
- Use the window to look back: why the round or heat went as it did, what worked and what failed, what your opponents did, and what you will change. You may inspect logs, train, test and redeploy programs during the window.
- Write the review yourself with `game ready --unit N "WHY" "PLAN"` (N: the round or heat you review, `review_unit` in `game status` during the window; WHY: why the round or heat went as it did; PLAN: what you will change; up to 2000 characters each). A review sent by a program is refused, and a review you do not send is recorded as missed; neither changes the score. A review whose window has closed is refused (it is never filed under a later round or heat).
- The world resumes when every seat has sent it, or at the deadline.

### End
- The match ends when its rules end it (chapter 2); every match has a finite end. You may resign with `game resign` (your side loses).
- The result is recorded automatically. When the match has ended, `game status` gives two post-match steps; they never change your result. This match's broadcast video comes with your next match.

### Continuity
- This is a persistent series: your workspace `/app/output` and your home directory (including your tools' memory and session history) carry over to your next match. Nothing runs between matches.
- The carried state may use up to 20 GB, the same for every entrant (credentials and the tools' reinstalled programs and caches do not count). `game status` shows how much you use and warns at 80 %. You may go over it during a match, but if you are still over it when the match ends, that match's state is not carried: your next match starts from your last carried state.
- Each match uses a new seed; your opponents may change from match to match. `game spec` says which match of the series this is.
- From your second match on, you start with your earlier matches of the series: the previous one in `/app/series/prev/` and every one in `/app/series/library/` (one folder per match, named by its number and your opponent's code, or `solo`; `index.md` lists them). Each has a broadcast video of the whole match from the spectators' camera (`video.mp4`), the referee's event log (`events.jsonl`), its statistics (`stats.md`, `stats.json`) and your own side of the record (`you.jsonl.gz`: your commands, your acts and what the world did with them, when you observed). You also have the `DIAGNOSIS.md` you wrote at the end of the previous match and the code, weights and notes you carried over. These matches do not count toward the carried state.
- You are asked to review your previous match, check your diagnosis against its video and records, decide what to improve, and verify each improvement in practice or in short scenes you set up before you field it. The practice player is a strong program; losing to it does not by itself show that a change is worse. What counts as an improvement, and what you compare against, is up to you.
- Preparation ends when every seat has declared ready with `game start`, or when the preparation time runs out: after you send `game start`, the match may start at any moment.

## 4. Robot & Interface
### Robot and control
- You control one robot. Your robot is held to the real robot's limits (`game spec` lists them).
- You are the Engineer: the match takes no skill commands. You drive your robot with actuator-level commands: `acro` (`game spec` gives each command's fields and units). How you prepare and what you build is up to you.
- Send commands with `game act`.

### Observations
- What you see: one camera (`fpv`), 320×240; your flight controller's telemetry, as a real racer has it: an IMU (gyro and accelerometer, the latest 10 ms sample and the last 32) and the flight controller's own attitude estimate, battery and rotor speeds; no position and no velocity: your program localizes itself (from the gates it sees and the IMU); during your flight the referee gives the timing system's laps at gate 1 and its count of the gates you passed in order with the next gate's number (a missed gate is not counted: the count waits until you pass it); the other gates' times after the flight; no position and no gate coordinate; your robot's own state; the referee's information (the fields: `game spec`). Each image is stamped with its physics step.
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
- A complete copy of this world runs in your seat at `/opt/practice` (same physics, robot, referee and action interface as the match; resettable; ground truth available; practice opponents: none (no opponent plays), the practice player (the practice racer: a racing policy trained with reinforcement learning (PPO on progress through the gates, the Swift method) in a GPU copy of this world, flying acro commands every 3 control steps; declared: it reads its own drone's true state and the per-gate calls, the true course (gates, panels, each heat's shutter timing) and the other drones' true position and velocity (your drone never gets any of these); a program of the platform's, not the official opponent; in the practice service `game practice` only, which names its opponent id) or `practice_pilot` (the practice pilot: the scripted pilot of the camera reference flown with the high level's fly commands; declared: it reads its own drone's true state and the per-gate calls (your drone never does); scene practice_player strong (default), fair (on the telemetry you get, as the match's L1 / L2) or moderate (a slow partner); in the practice service `game practice` only)). Read `/opt/practice/README.md`. It is available before, during and after play.
- You can reset a practice world and set up a short scene with `game practice set` (or a world's `set` in `/opt/practice`): your drone's position, heading and speed, such as just before any gate of any lap, against any of the practice opponents; then play it for a few seconds. You need not play whole matches.
- Practice results never count, and the official opponent's code, state and settings are not available in practice.

### Development tools
- Provided toolkit: the acro interface; robot models. The full list is in `/opt/drone/toolkit.toml`.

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
- Development: `/opt/practice/README.md` · `game practice` · `/opt/drone/toolkit.toml`
Before you develop or deploy your programs, read `game spec` and `game rules`.
