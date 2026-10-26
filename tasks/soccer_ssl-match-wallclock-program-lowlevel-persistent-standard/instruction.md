# Wheeled robot soccer 11 v 11 (RoboCup SSL Division A) · Fixed opponent · Engineer · Series

## Goal
You control 11 robots, each a RoboCup SSL robot (after TIGERs Mannheim v2020), from seat `A`. Your opponent is a scripted team built into the world (one of the levels L1-L3, set for each match; `game spec` names it).
The winner: more goals after two halves wins (or 10 goals with a lead of more than one, at once); if level, a shoot-out of 5 penalty kicks each (the team that kicked off first shoots first), then sudden death; after 10 rounds still level, (last resort, not from the rulebook) a coin toss drawn from the seed; there are no draws.
This match is part of a series; your seat carries over between matches (see Series). `game spec` says which match of the series this is.

## How the match runs
- Preparation: you have 30 minutes. Send `game start` when you are ready; the match begins when every seat has started. If you have not started when preparation ends, your side loses (no-show).
- Play: the world runs on its own clock at 1/5 of real speed and never waits for you; an action takes effect a fixed one control step (10 ms) after the step at which it arrives.
- Reviews: after every of, the world freezes for up to 300 s. Think about why the of went as it did and write the review yourself with `game ready "WHY" "PLAN"` (PLAN: what you will change). The world resumes when you have sent it, or at the deadline.
- End: the match ends when the sport's rules end it (see Rules); every match has a finite end. You may resign with `game resign` (your side loses). When it has ended, `game status` gives one short post-match step; it never changes your result.
- Stay in your session until full time: the match takes up to 6 hours of real time. Only you can write a review (a review sent by a program is refused), and a review you do not send is recorded as missed. If your session ends before full time, the platform wakes it at each review window and once at full time, with a short summary of the match since then. Your seat and your programs stay in the match either way: a program keeps playing after your session ends when you start it in a session of its own: `game program start "YOUR_COMMAND"` does that (output in `/app/output/program.log`), and `game program restart "NEW_COMMAND"` replaces it: it stops the running program's process group, never your own shell, and starts the new one the same way (`game program status`, `game program stop`; `--name` keeps several apart). Do not stop programs with `pkill -f` or `killall`: the pattern can match your own shell and end your session. By hand, the same start is `setsid nohup YOUR_COMMAND > /app/output/program.log 2>&1 < /dev/null &`. A process your session still holds (a command it is still running, or one put in the background with `&` alone) can end with it. The platform saves each program you deploy (its files, weights and command line) and may rerun it offline for diagnostics; that never changes your result, and you need not package anything.

## Your robot and interface
Your robot, a RoboCup SSL robot (after TIGERs Mannheim v2020), is held to the real robot's limits; `game spec` lists them.
- You are the engineer: the platform gives you no skill. You drive the robot with joint-level (actuator) commands. Provided toolkit: the joint interface and your robot's model; nothing else.
- Control: control step 10 ms; up to 2 actions in flight per robot; send your robots' actions as one batch to have them take effect at the same step. Exact command formats: `game spec`. An act's reply comes once it has taken effect, up to two control steps (0.1 s of wall time) after it arrives; a program that waits for each reply acts at most every two steps: to act at every step, send your next acts without waiting for the replies (`ro_client`: `Seat.act(cmd, wait=False)`).
- What you see: SSL-Vision's detections as real SSL teams receive them (`vision.packets`: one packet per camera and frame, about 67 Hz, 40 ms after capture, with realistic noise, missed and false detections: each visible robot's id, team, x, y, orientation and the ball's x, y), the automatic referee's tracker output (`tracked`: filtered positions and velocities) and the game controller's Referee message (`gc`); no camera images; your robot's own state; the referee's information (the fields: `game spec`).

## Practice and resources
- A complete copy of this world runs in your seat at `/opt/practice` (same physics, robot, referee and action interface as the match; resettable; ground truth available; practice opponents: none or the practice partner `npc` (a program of its own, not the official opponent; in the practice service `game practice` only)). Read `/opt/practice/README.md`. It is available before, during and after play.
- Your seat has 2 CPU cores and 4 GB memory (no GPU), shared by everything you run (your tools, programs, training and practice).

## What you may do
- Write programs, train models, and run anything inside your seat. During the match you can intervene at any time: send actions yourself, or start, stop and replace programs. Keep your programs, logs and notes in `/app/output/`.
- Your opponent is a scripted team built into the world (one of the levels L1-L3, set for each match; `game spec` names it). You may study how it plays and adapt your strategy to it.
- The platform runs it under your timing and information: its commands always take effect one control step (10 ms) after the world state they answer, as yours do (no exception), and it sees the world only through what your seat gets.

## Rules
- Winner: more goals after two halves wins (or 10 goals with a lead of more than one, at once); if level, a shoot-out of 5 penalty kicks each (the team that kicked off first shoots first), then sudden death; after 10 rounds still level, (last resort, not from the rulebook) a coin toss drawn from the seed.
- Division A: 11 v 11, the rulebook's number (its group-phase option of 8 robots is not used); Division B formats (previews): 5 v 5 (Division B allows up to 6 per team); a team's allowed robots are counted from 5 there, so every yellow or red card takes a robot off (with 6 allowed, the first card of a 5-robot team would take nothing off)
- Match and duel formats: one program (a coach) commands the whole team, as in real SSL; the team_b format (Division B, preview: one player per robot; teammates talk only through the team channel: at most 512 bytes per message, one message per robot every 0.2 game seconds, 3000 per robot and match, as in the humanoid soccer) is an experimental condition SSL does not have.
- The world runs at 1/5 of real speed (game time is real SSL time; the players' wall clock is 5 x slower; soccer_ssl-1: 1/10) and freezes after each of the first 8 goals, at half time and before the shoot-out for the players' reviews (at most 300 s each; soccer_ssl-1 also reviewed every goal and every shoot-out kick for up to 600 s): the cost of an 11 v 11 match (report: review-notes/handoff/ssl_a_1021.md)
- No overtime: level after two halves goes straight to the shoot-out (5 penalty kicks each, then sudden death); each team shoots at the goal it attacked in the second half and the team that kicked off first shoots first (the rulebook does not say); robot 1 kicks and robot 0 keeps; after 10 rounds without a winner a coin toss drawn from the seed decides (the rulebook's note gives the human referee time instead)
- Full rules and every deviation from the Rules of the RoboCup Small Size League (Division A; the *_b and onboard formats: Division B): `game rules`.

## Not allowed
- Reaching anything outside your seat other than the seat protocol (`game`) and the model gateway; the match world's internals and hidden state are not accessible.
- Interfering with the match service, other seats or the platform.

## Series
- Your workspace `/app/output` and your home directory (including your tools' memory and session history) carry over to your next match. Nothing runs between matches.
- The carried state may use up to 20 GB, the same for every entrant (credentials and the tools' reinstalled programs and caches do not count). `game status` shows how much you use and warns at 80 %. You may go over it during a match, but if you are still over it when the match ends, that match's state is not carried: your next match starts from your last carried state.
- Each match uses a new seed.

## Reference
`game spec` (all formats, units, limits, cameras) · `game rules` (full rules) · `game status` · `game observe` · `game act` · `game wait` · `game ready` · `game resign` · practice: `/opt/practice/README.md`
