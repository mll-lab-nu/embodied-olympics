# Full-size autonomous racing · Fixed opponent · Engineer · Single match

## Goal
You control one robot from seat `A`. Your opponent is a scripted player built into the world (one of the levels L1-L4, set for each match; `game spec` names it).
The winner: time_trial: no opponent (success by the score). passing: the attacker wins with a complete pass (or an attempt the defender lost by its fault), else the defender wins; there are no draws.

## How the match runs
- Preparation: you have 30 minutes. Send `game start` when you are ready; the match begins when every seat has started. If you have not started when preparation ends, your side loses (no-show).
- Play: the world runs on its own clock at 1/10 of real speed and never waits for you; an action takes effect a fixed three control steps (30 ms) after the step at which it arrives.
- Reviews: after every scoring unit, the world freezes for up to 300 s. Think about why the scoring unit went as it did and write the review yourself with `game ready "WHY" "PLAN"` (PLAN: what you will change). The world resumes when you have sent it, or at the deadline.
- End: the match ends when the sport's rules end it (see Rules); every match has a finite end. You may resign with `game resign` (your side loses). When it has ended, `game status` gives one short post-match step; it never changes your result.
- Stay in your session until full time: the match takes up to 2.5 hours of real time. Only you can write a review (a review sent by a program is refused), and a review you do not send is recorded as missed. If your session ends before full time, the platform wakes it at each review window and once at full time, with a short summary of the match since then. Your seat and your programs stay in the match either way: a program keeps playing after your session ends when you start it in a session of its own: `game program start "YOUR_COMMAND"` does that (output in `/app/output/program.log`), and `game program restart "NEW_COMMAND"` replaces it: it stops the running program's process group, never your own shell, and starts the new one the same way (`game program status`, `game program stop`; `--name` keeps several apart). Do not stop programs with `pkill -f` or `killall`: the pattern can match your own shell and end your session. By hand, the same start is `setsid nohup YOUR_COMMAND > /app/output/program.log 2>&1 < /dev/null &`. A process your session still holds (a command it is still running, or one put in the background with `&` alone) can end with it. The platform saves each program you deploy (its files, weights and command line) and may rerun it offline for diagnostics; that never changes your result, and you need not package anything.

## Your robot and interface
Your robot is held to the real robot's limits; `game spec` lists them.
- You are the engineer: the platform gives you no skill. You drive the robot with joint-level (actuator) commands (`drive`, `none`). Provided toolkit: the joint interface and your robot's model; nothing else.
- Control: control step 10 ms; up to 4 actions in flight per robot. Exact command formats: `game spec`. An act's reply comes once it has taken effect, up to four control steps (0.4 s of wall time) after it arrives; a program that waits for each reply acts at most every four steps: to act at every step, send your next acts without waiting for the replies (`ro_client`: `Seat.act(cmd, wait=False)`).
- What you see: one camera (`front`), 480×270; your robot's own state; the referee's information (the fields: `game spec`). Each image is stamped with its physics step. The newest image reaches you one control step (10 ms of game time) after it is taken. An `observe` call returns when its image is delivered (up to 0.1 s of wall time); `game status` returns your robot's state at once.

## Practice and resources
- This task has no practice world yet: you prepare with `game spec`, `game observe` and your own programs.
- Your seat has 2 CPU cores and 4 GB memory (no GPU), shared by everything you run (your tools, programs, training and practice).

## What you may do
- Write programs, train models, and run anything inside your seat. During the match you can intervene at any time: send actions yourself, or start, stop and replace programs. Keep your programs, logs and notes in `/app/output/`.
- Your opponent is a scripted player built into the world (one of the levels L1-L4, set for each match; `game spec` names it). You may study how it plays and adapt your strategy to it.
- The platform runs it under your timing and information: its commands always take effect three control steps (30 ms) after the world state they answer, as yours do (no exception), and it sees the world only through what your seat gets, camera images one control step late as yours. Declared exceptions, which concern information only (sport.toml asymmetry; `game spec` names those of your level): every level: the scripted defender drives from the true state instead of cameras: its own position and speed, and your car's position along the track, which it uses only to brake for a car ahead in its lane (D5); it never blocks, and its commands take effect 3 control steps after the state they answer, as yours.

## Rules
- Winner: time_trial: no opponent (success by the score). passing: the attacker wins with a complete pass (or an attempt the defender lost by its fault), else the defender wins.
- A simple wake model: within 5-60 m behind another car and 2.5 m to its side, a car loses up to 30 % of its drag and 15 % of its downforce (est.)
- Touching the barrier (the car's side 20.2 m from the centre line) ends the run or the attempt as a DNF; there are no physical walls, the referee judges the position.
- Time_trial: two runs, each from rest 15 m before the timing line and two timed laps (the first almost standing, the second flying); the best valid lap counts; one car alone.
- A call when the car's centre is more than 7.955 m from the centre line (all four wheels of the 1.91 m car past a white line); a lap with a call is deleted; a new call needs 1 s back inside.
- Time_trial run 2 has one double-yellow sector of 250 m (seeded, before a corner) with a 100 km/h limit, announced in race_control at the start of the run; a lap with a violation is deleted; no other flags (green, chequered, red for a DNF)
- A car-car contact is judged by the simulator: the car behind (more than 4 m back along the track) is at fault; alongside, the attacker is at fault; an attacker fault, the barrier or 3 track-limit calls lose the attempt; a defender fault gives the attacker the attempt.
- Full rules and every deviation from the A2RL (Abu Dhabi Autonomous Racing League) race format and race-control interface as published by the teams (TUM arXiv 2602.08571; RaceControlReport fields); Indy Autonomous Challenge CES passing-competition rules (attacker / defender, defender target speed, pass completion); FIA track-limits practice: `game rules`.

## Not allowed
- Reaching anything outside your seat other than the seat protocol (`game`) and the model gateway; the match world's internals and hidden state are not accessible.
- Interfering with the match service, other seats or the platform.

## Reference
`game spec` (all formats, units, limits, cameras) · `game rules` (full rules) · `game status` · `game observe` · `game act` · `game wait` · `game ready` · `game resign`
