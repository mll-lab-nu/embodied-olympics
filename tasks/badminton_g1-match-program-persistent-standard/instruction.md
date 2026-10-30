# Robot badminton (Unitree G1) · Fixed opponent · Athlete · Series

## Goal
You control one robot, a legged humanoid (Unitree G1, 29 DOF), from seat `A`. Your opponent is a scripted player built into the world (level L1).
The winner: the side with more points; at equal points (the match limit) the side that won the last point; if no point was won, the side that received first (format match: the opponent); there are no draws.
This match is part of a series; your seat carries over between matches (see Series). `game spec` says which match of the series this is.

## How the match runs
- Preparation: you have 30 minutes. Send `game start` when you are ready; the match begins when every seat has started. If you have not started when preparation ends, your side loses (no-show).
- Play: the world runs on its own clock at 1/20 of real speed and never waits for you; an action takes effect a fixed 11 control steps (110 ms) after the step at which it arrives.
- Reviews: after every scoring unit, the world freezes for up to 300 s. Think about why the scoring unit went as it did and write the review yourself with `game ready "WHY" "PLAN"` (PLAN: what you will change). The world resumes when you have sent it, or at the deadline.
- End: the match ends when the sport's rules end it (see Rules); every match has a finite end. You may resign with `game resign` (your side loses). When it has ended, `game status` gives one short post-match step; it never changes your result.
- Stay in your session until full time: the match takes as long as its rules take of real time. Only you can write a review (a review sent by a program is refused), and a review you do not send is recorded as missed. If your session ends before full time, the platform wakes it at each review window and once at full time, with a short summary of the match since then. Your seat and your programs stay in the match either way: a program keeps playing after your session ends when you start it in a session of its own: `game program start "YOUR_COMMAND"` does that (output in `/app/output/program.log`), and `game program restart "NEW_COMMAND"` replaces it: it stops the running program's process group, never your own shell, and starts the new one the same way (`game program status`, `game program stop`; `--name` keeps several apart). Do not stop programs with `pkill -f` or `killall`: the pattern can match your own shell and end your session. By hand, the same start is `setsid nohup YOUR_COMMAND > /app/output/program.log 2>&1 < /dev/null &`. A process your session still holds (a command it is still running, or one put in the background with `&` alone) can end with it. The platform saves each program you deploy (its files, weights and command line) and may rerun it offline for diagnostics; that never changes your result, and you need not package anything.

## Your robot and interface
Your robot, a legged humanoid (Unitree G1, 29 DOF), is held to the real robot's limits; `game spec` lists them.
- You are the athlete: you command your robot through the platform's skills (`act`, `toss`, `move`); the platform executes each one within the robot's limits.
- Control: control step 10 ms; up to 12 actions in flight per robot. Exact command formats: `game spec`. An act's reply comes once it has taken effect, up to 12 control steps (2.4 s of wall time) after it arrives; a program that waits for each reply acts at most every 12 steps: to act at every step, send your next acts without waiting for the replies (`ro_client`: `Seat.act(cmd, wait=False)`).
- What you see: two cameras (`head_left`, `head_right`), four frames 60 ms apart each, 480×360; your robot's own state; the referee's information (the fields: `game spec`). Each image is stamped with its physics step. The newest image reaches you five control steps (50 ms of game time) after it is taken. An `observe` call returns when its image is delivered (up to 1 s of wall time); `game status` returns your robot's state at once.

## Practice and resources
- A complete copy of this world runs in your seat at `/opt/practice` (same physics, robot, referee and action interface as the match; resettable; ground truth available; practice opponents: none or the practice player `practice_player` (a program of the platform's, not the official opponent; in the practice service `game practice` only)). Read `/opt/practice/README.md`. It is available before, during and after play.
- Your seat has 6 CPU cores and 16 GB memory (no GPU), shared by everything you run (your tools, programs, training and practice).

## What you may do
- Write programs, train models, and run anything inside your seat. During the match you can intervene at any time: send actions yourself, or start, stop and replace programs. Keep your programs, logs and notes in `/app/output/`.
- Your opponent is a scripted player built into the world (level L1). You may study how it plays and adapt your strategy to it.
- The platform runs it under your timing and information: its commands always take effect 11 control steps (110 ms) after the world state they answer, as yours do (no exception), and it sees the world only through what your seat gets, camera images five control steps late as yours. Declared exceptions, which concern information only (sport.toml asymmetry; `game spec` names those of your level): every level: the reference opponent's camera is a geometric model of your head cameras (the same poses, field of view and latency; the pixel error and the miss rate of perceive.detect measured on your rendered images): the corks it misses are drawn at the measured rate (2.2 %) instead of where a robot, its racket or a net post hides them in your images.

## Rules
- Rally scoring, one game: first to 11 points; from 10-10 a side must lead by 2, and at 14-14 the next point wins (at most 15); the match also ends after 400 hits (both sides) or 40 points played (lets included): then the side with more points wins, at equal points the side that won the last point.
- Winner: the side with more points; at equal points (the match limit) the side that won the last point; if no point was won, the side that received first (format match: the opponent)
- No toss for service: format duel: the runner plays both orders of the first server (match.first_server); format match: you serve the first point.
- The last resort of the no-draw rule (equal points at the match limit and no point won) is not from the rulebook: the side that received first wins (format match: the opponent)
- Undue delay has a fixed limit: the server must toss the shuttle within 3 s after the receiver is ready, else it is a service fault (the receiver wins the rally); every undue delay is such a fault, never a disqualification.
- One short game instead of best of three games to 21: first to 11 points, from 10-10 a two-point lead is needed, at most 15 (14-14: the next point wins); the match also ends after 400 hits (both sides) or 40 points played (lets included): the side ahead wins, at equal points the winner of the last point.
- The shuttle is a point mass: a crossing of the net plane below the net top (between the posts) is a fault of the hitter; touching the net or reaching over it is not judged; a racket meets the shuttle only on its own half and only on its side's turn (no double hits); the shuttle passes through the robots' bodies (only the strings play it)
- Full rules and every deviation from the BWF Laws of Badminton (BWF Statutes, Section 4.1, version 5.0): `game rules`.

## Not allowed
- Reaching anything outside your seat other than the seat protocol (`game`) and the model gateway; the match world's internals and hidden state are not accessible.
- Interfering with the match service, other seats or the platform.

## Series
- Your workspace `/app/output` and your home directory (including your tools' memory and session history) carry over to your next match. Nothing runs between matches.
- The carried state may use up to 20 GB, the same for every entrant (credentials and the tools' reinstalled programs and caches do not count). `game status` shows how much you use and warns at 80 %. You may go over it during a match, but if you are still over it when the match ends, that match's state is not carried: your next match starts from your last carried state.
- Each match uses a new seed.

## Reference
`game spec` (all formats, units, limits, cameras) · `game rules` (full rules) · `game status` · `game observe` · `game act` · `game wait` · `game ready` · `game resign` · practice: `/opt/practice/README.md`
