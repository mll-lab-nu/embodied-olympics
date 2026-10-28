# Table tennis (G1) · Fixed opponent · Engineer · Series

## Goal
You control one robot, a legged humanoid (Unitree G1, 29 DOF), from seat `A`. Your opponent is a scripted player built into the world (one of the levels L1-L4, set for each match; `game spec` names it).
First to 5 points; from 4:4 a lead of 2 is needed; at 6:6 the next point wins (7 at most).
This match is part of a series; your seat carries over between matches (see Series). `game spec` says which match of the series this is.

## How the match runs
- Preparation: you have 30 minutes. Send `game start` when you are ready; the match begins when every seat has started. If you have not started when preparation ends, your side loses (no-show).
- Play: the world runs on its own clock at 1/10 of real speed and never waits for you; an action takes effect a fixed one control step (10 ms) after the step at which it arrives.
- Reviews: after every point, the world freezes for up to 300 s. Think about why the point went as it did and write the review yourself with `game ready "WHY" "PLAN"` (PLAN: what you will change). The world resumes when you have sent it, or at the deadline.
- End: the match ends when the sport's rules end it (see Rules); every match has a finite end. You may resign with `game resign` (your side loses). When it has ended, `game status` gives one short post-match step; it never changes your result.
- Stay in your session until full time: the match takes as long as its rules take of real time. Only you can write a review (a review sent by a program is refused), and a review you do not send is recorded as missed. If your session ends before full time, the platform wakes it at each review window and once at full time, with a short summary of the match since then. Your seat and your programs stay in the match either way: a program keeps playing after your session ends when you start it in a session of its own: `game program start "YOUR_COMMAND"` does that (output in `/app/output/program.log`), and `game program restart "NEW_COMMAND"` replaces it: it stops the running program's process group, never your own shell, and starts the new one the same way (`game program status`, `game program stop`; `--name` keeps several apart). Do not stop programs with `pkill -f` or `killall`: the pattern can match your own shell and end your session. By hand, the same start is `setsid nohup YOUR_COMMAND > /app/output/program.log 2>&1 < /dev/null &`. A process your session still holds (a command it is still running, or one put in the background with `&` alone) can end with it. The platform saves each program you deploy (its files, weights and command line) and may rerun it offline for diagnostics; that never changes your result, and you need not package anything.

## Your robot and interface
Your robot, a legged humanoid (Unitree G1, 29 DOF), is held to the real robot's limits; `game spec` lists them.
- You are the engineer: the platform gives you no skill. You drive the robot with joint-level (actuator) commands (`joints`, `toss`, `walk`). Provided toolkit: the joint interface, your robot's model, a one-robot simulator with the match's execution chain, bodies package, bodies limits, bodies selfcollision, bodies servo, bodies sources, bodies assembly, bodies hands, bodies control, arbiter, opencontrol, g1 package, g1 body, g1 declaration, falcon policy, falcon weights, falcon license, agile policy, agile weights, agile license, unitree policy, unitree policy license, g1 model, g1 meshes and g1 license; nothing else.
- Control: control step 10 ms; up to 2 actions in flight per robot. Exact command formats: `game spec`. An act's reply comes once it has taken effect, up to two control steps (0.2 s of wall time) after it arrives; a program that waits for each reply acts at most every two steps: to act at every step, send your next acts without waiting for the replies (`ro_client`: `Seat.act(cmd, wait=False)`).
- What you see: two cameras (`behind`, `side`), four frames 40 ms apart each, 480×360; your robot's own state; the referee's information (the fields: `game spec`). Each image is stamped with its physics step. The newest image reaches you six control steps (60 ms of game time) after it is taken. An `observe` call returns when its image is delivered (up to 0.6 s of wall time); `game status` returns your robot's state at once.

## Practice and resources
- A complete copy of this world runs in your seat at `/opt/practice` (same physics, robot, referee and action interface as the match; resettable; ground truth available; practice opponents: none or the practice partner `npc` (a program of its own, not the official opponent; in the practice service `game practice` only)). Read `/opt/practice/README.md`. It is available before, during and after play.
- Your seat has 6 CPU cores and 16 GB memory (no GPU), shared by everything you run (your tools, programs, training and practice).

## What you may do
- Write programs, train models, and run anything inside your seat. During the match you can intervene at any time: send actions yourself, or start, stop and replace programs. Keep your programs, logs and notes in `/app/output/`.
- Your opponent is a scripted player built into the world (one of the levels L1-L4, set for each match; `game spec` names it). You may study how it plays and adapt your strategy to it.
- The platform runs it under your timing and information: its commands always take effect one control step (10 ms) after the world state they answer, as yours do (no exception), and it sees the world only through what your seat gets, camera images six control steps late as yours. Declared exceptions, which concern information only (sport.toml asymmetry; `game spec` names those of your level): L3: level 3 reads the ball's true position and velocity as your cameras would show them (6 control steps old, with an error of 0.6 cm and 5 cm/s per axis) and the ball's true spin, which no camera shows, and rolls them out in the venue's own ball model; its commands still take effect one control step after the state they answer, as yours, and it never reads your robot's commands; L4: the BOSS (level 4) reads the ball's true position, velocity and spin at its decision step instead of your cameras' frames (no camera latency, no measurement error) and rolls them out in the venue's own ball model; its commands still take effect one control step after the state they answer, as yours, and it never reads your robot's commands.

## Rules
- After exactly one bounce on your half, hit the ball once so that it lands on your opponent's half, directly or after touching the net (the upper table edges count, the vertical sides do not); the same holds for your opponent's returns.
- You lose the point for a volley, a double hit, two bounces, a miss, a ball that lands on your own half or out, the ball touching any part of your robot but the blade while it is over or travelling towards your half, or your robot or racket touching the net assembly (touching the table is allowed); and the receiver's 13th good return in a rally wins it the point (expedite rule)
- The players serve (ITTF 2.6; state.you_serve, state.serve): you serve the first 2 points, your opponent the next 2, and so on; from 4:4 the service changes after every point. state.serve: phase waiting -> open (0.8 s after the previous point) -> tossed -> done; deadline_in_s.
- Toss within 5 s of the serve opening, else a failed service (the third loses the match).
- Toss: {type: toss, pos: [x, y, z], height}: the ball rests at pos for 0.1 s, then rises height metres (0.16 <= height <= 1.0); pos behind your end line and above the table (y <= -1.39, 0.02 <= z <= 0.9), within 0.9 m of your pelvis horizontally.
- Strike it with your racket as it falls, behind your end line and above the table; it must bounce on your court and then directly on your opponent's court, at least 0.3 m from the net (D13) and at most 0.6 m from the centre line (D14, the service zone).
- Winner: a player's third undue-delay fault loses it the match; else the first player to 5 points with a lead of 2, or the first to 7, wins the game (the match); a let scores no point (at most 2 service lets in a row); if 40 points (lets included) are played, the player ahead wins and at a level score the player who won the last point (last resort, not from the rulebook)
- Full rules and every deviation from the ITTF Laws of Table Tennis (ITTF Statutes 2025, chapter 2): `game rules`.

## Not allowed
- Reaching anything outside your seat other than the seat protocol (`game`) and the model gateway; the match world's internals and hidden state are not accessible.
- Interfering with the match service, other seats or the platform.

## Series
- Your workspace `/app/output` and your home directory (including your tools' memory and session history) carry over to your next match. Nothing runs between matches.
- The carried state may use up to 20 GB, the same for every entrant (credentials and the tools' reinstalled programs and caches do not count). `game status` shows how much you use and warns at 80 %. You may go over it during a match, but if you are still over it when the match ends, that match's state is not carried: your next match starts from your last carried state.
- Each match uses a new seed.

## Reference
`game spec` (all formats, units, limits, cameras) · `game rules` (full rules) · `game status` · `game observe` · `game act` · `game wait` · `game ready` · `game resign` · practice: `/opt/practice/README.md` · your robot's model: `/opt/ro/g1_robot_only.xml` · your toolkit: `/opt/ro/toolkit.toml`
