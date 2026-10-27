# Drone racing · Fixed opponent · Engineer · Single match

## Goal
You control one robot from seat `A`. Your opponent is a scripted player built into the world (one of the levels L1-L3, set for each match; `game spec` names it).
The winner: duel and match: a seat disqualified by its third warning loses; else the first to win two heats wins (a tied heat counts for nobody); after five heats, more heat wins; then the better best heat result, the better second best, ...; then the winner of the last heat that had one; last resort (not from the rulebook): a lot drawn from the seed before the race. Race: the only seat still running when the others retired wins; else the classification by points (fewer first), then the placing in the last heat, then, as the last resort not from the rulebook, a lot drawn from the seed; there are no draws.

## How the match runs
- Preparation: you have 30 minutes. Send `game start` when you are ready; the match begins when every seat has started. If you have not started when preparation ends, your side loses (no-show).
- Play: the world runs on its own clock at 1/10 of real speed and never waits for you; an action takes effect a fixed three control steps (30 ms) after the step at which it arrives.
- Reviews: after every scoring unit, the world freezes for up to 300 s. Think about why the scoring unit went as it did and write the review yourself with `game ready "WHY" "PLAN"` (PLAN: what you will change). The world resumes when you have sent it, or at the deadline.
- End: the match ends when the sport's rules end it (see Rules); every match has a finite end. You may resign with `game resign` (your side loses). When it has ended, `game status` gives one short post-match step; it never changes your result.
- Stay in your session until full time: the match takes up to 6 hours of real time. Only you can write a review (a review sent by a program is refused), and a review you do not send is recorded as missed. If your session ends before full time, the platform wakes it at each review window and once at full time, with a short summary of the match since then. Your seat and your programs stay in the match either way: a program keeps playing after your session ends when you start it in a session of its own: `game program start "YOUR_COMMAND"` does that (output in `/app/output/program.log`), and `game program restart "NEW_COMMAND"` replaces it: it stops the running program's process group, never your own shell, and starts the new one the same way (`game program status`, `game program stop`; `--name` keeps several apart). Do not stop programs with `pkill -f` or `killall`: the pattern can match your own shell and end your session. By hand, the same start is `setsid nohup YOUR_COMMAND > /app/output/program.log 2>&1 < /dev/null &`. A process your session still holds (a command it is still running, or one put in the background with `&` alone) can end with it. The platform saves each program you deploy (its files, weights and command line) and may rerun it offline for diagnostics; that never changes your result, and you need not package anything.

## Your robot and interface
Your robot is held to the real robot's limits; `game spec` lists them.
- You are the engineer: the platform gives you no skill. You drive the robot with joint-level (actuator) commands (`acro`, `noop`). Provided toolkit: the joint interface, acro interface and vehicle model; nothing else.
- Control: control step 10 ms; up to 4 actions in flight per robot. Exact command formats: `game spec`. An act's reply comes once it has taken effect, up to four control steps (0.4 s of wall time) after it arrives; a program that waits for each reply acts at most every four steps: to act at every step, send your next acts without waiting for the replies (`ro_client`: `Seat.act(cmd, wait=False)`).
- What you see: one camera (`fpv`), 320×240; your robot's own state; the referee's information (the fields: `game spec`). Each image is stamped with its physics step. The newest image reaches you two control steps (20 ms of game time) after it is taken. An `observe` call returns when its image is delivered (up to 0.2 s of wall time); `game status` returns your robot's state at once.

## Practice and resources
- A complete copy of this world runs in your seat at `/opt/practice` (same physics, robot, referee and action interface as the match; resettable; ground truth available; practice opponents: none or the practice partner `npc` (a program of its own, not the official opponent; in the practice service `game practice` only)). Read `/opt/practice/README.md`. It is available before, during and after play.
- Your seat has 6 CPU cores and 16 GB memory (no GPU), shared by everything you run (your tools, programs, training and practice).

## What you may do
- Write programs, train models, and run anything inside your seat. During the match you can intervene at any time: send actions yourself, or start, stop and replace programs. Keep your programs, logs and notes in `/app/output/`.
- Your opponent is a scripted player built into the world (one of the levels L1-L3, set for each match; `game spec` names it). You may study how it plays and adapt your strategy to it.
- The platform runs it under your timing and information: its commands always take effect three control steps (30 ms) after the world state they answer, as yours do (no exception), and it sees the world only through what your seat gets, camera images two control steps late as yours. Declared exceptions, which concern information only (sport.toml asymmetry; `game spec` names those of your level): L2: it knows the true course (the gates, the panels and each heat's shutter timing) instead of mapping it from its camera; it still sees the other drone only through its camera (D11); L3: the RL racing policy reads the true world state instead of a camera: its own drone's state, the true course with each heat's shutter timing, and the other drone's true position and velocity (D11).

## Rules
- Any contact (gate, stand, panel, shutter, floor, wall, ceiling) ends the flight; leaving the arena (the safety line) ends it as in C.9.1.
- A gate counts only when the drone's centre crosses its plane forwards at least 0.2 m inside every edge (the whole drone through the opening); a missed gate may be flown again.
- Added: moving shutters across gates (every level), wind and gusts (levels 2, 3) and floor-to-ceiling panels to fly round (level 3); the circuit is fixed by the seed, the wind, the gusts and the shutter phases change every round.
- Format racing: exactly 3 qualifying rounds, Option 1 ranking (the best result; the 2nd and 3rd results split ties); a round's result is its finish time, or the gates passed and the time at the last gate when it did not finish (gates as the sectors C.2 allows)
- Full rules and every deviation from the FAI Sporting Code Section 4 (Aeromodelling), Volume F9 Drone Sports, chapter C, class F9U Drone Racing: `game rules`.

## Not allowed
- Reaching anything outside your seat other than the seat protocol (`game`) and the model gateway; the match world's internals and hidden state are not accessible.
- Interfering with the match service, other seats or the platform.

## Reference
`game spec` (all formats, units, limits, cameras) · `game rules` (full rules) · `game status` · `game observe` · `game act` · `game wait` · `game ready` · `game resign` · practice: `/opt/practice/README.md` · your toolkit: `/opt/drone/toolkit.toml`
