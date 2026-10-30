# Robot soccer 3 v 3 (RoboCup HSL) · Fixed opponent · Engineer · Single match

## Goal
You control three robots, each a Booster T1 (23 DoF), from seat `A`. Your opponent is a scripted team built into the world (one of the levels L1-L3, set for each match; `game spec` names it).
The winner: more goals after two halves wins (or a 10-goal lead at any time, the mercy rule); if level, a penalty shoot-out of 3 kicks each (the team that kicked off first shoots first); if still level, up to 3 sudden-death rounds, each won by the better kick category (goal, saved, post, wide, other, no kick); then (last resort, not from the rulebook) a coin toss drawn from the seed; there are no draws.

## How the match runs
- Preparation: you have 30 minutes. Send `game start` when you are ready; the match begins when every seat has started. If you have not started when preparation ends, your side loses (no-show).
- Play: the world runs on its own clock at 1/1 of real speed and never waits for you; an action takes effect at the next 20 ms control step after it arrives.
- Reviews: after every scoring unit, the world freezes for up to 120 s. Think about why the scoring unit went as it did and write the review yourself with `game ready "WHY" "PLAN"` (PLAN: what you will change). The world resumes when you have sent it, or at the deadline.
- End: the match ends when the sport's rules end it (see Rules); every match has a finite end. You may resign with `game resign` (your side loses). When it has ended, `game status` gives one short post-match step; it never changes your result.
- Stay in your session until full time: the match takes about 30 minutes of real time. Only you can write a review (a review sent by a program is refused), and a review you do not send is recorded as missed. If your session ends before full time, the platform wakes it at each review window and once at full time, with a short summary of the match since then. Your seat and your programs stay in the match either way: a program keeps playing after your session ends when you start it in a session of its own: `game program start "YOUR_COMMAND"` does that (output in `/app/output/program.log`), and `game program restart "NEW_COMMAND"` replaces it: it stops the running program's process group, never your own shell, and starts the new one the same way (`game program status`, `game program stop`; `--name` keeps several apart). Do not stop programs with `pkill -f` or `killall`: the pattern can match your own shell and end your session. By hand, the same start is `setsid nohup YOUR_COMMAND > /app/output/program.log 2>&1 < /dev/null &`. A process your session still holds (a command it is still running, or one put in the background with `&` alone) can end with it. The platform saves each program you deploy (its files, weights and command line) and may rerun it offline for diagnostics; that never changes your result, and you need not package anything.

## Your robot and interface
Your robot, a Booster T1 (23 DoF), is held to the real robot's limits; `game spec` lists them.
- You are the engineer: the platform gives you no skill. You drive the robot with joint-level (actuator) commands. Provided toolkit: the joint interface, robot model t1, robot model t2, a one-robot simulator with the match's execution chain, walking skill, skill runtime, walking skill weights t1, walking skill weights t2, getup skill weights t1, platform pd, body realism, self collision plan, the motor model, bodies package, robot limits t1, robot entry t1, robot limits t2 and robot entry t2; nothing else.
- Control: control step 20 ms; one action in flight per robot; send your robots' actions as one batch to have them take effect at the same step. Exact command formats: `game spec`. An act's reply comes once it has taken effect, up to one control step (0.02 s of wall time) after it arrives.
- What you see: three cameras (`robot1`, `robot2`, `robot3`), 480×360; your robot's own state; the referee's information (the fields: `game spec`). Each image is stamped with its physics step. Every camera takes a frame at every control step; an `observe` call returns at once the frame taken two control steps (40 ms of game time) before, one frame per call (the newest you can have; at the start of play and after each placement the first image comes two steps later); `game status` returns your robot's state at once.

## Practice and resources
- A complete copy of this world runs in your seat at `/opt/practice` (same physics, robot, referee and action interface as the match; resettable; ground truth available; practice opponents: none, the practice partner `npc` (a program of its own, not the official opponent; in the practice service `game practice` only) or your own program). Read `/opt/practice/README.md`. It is available before, during and after play.
- Your seat has 8 CPU cores and 16 GB memory and one GPU, shared by everything you run (your tools, programs, training and practice).

## What you may do
- Write programs, train models, and run anything inside your seat. During the match you can intervene at any time: send actions yourself, or start, stop and replace programs. Keep your programs, logs and notes in `/app/output/`.
- Your opponent is a scripted team built into the world (one of the levels L1-L3, set for each match; `game spec` names it). You may study how it plays and adapt your strategy to it.
- The platform runs it under your timing and information: its commands always take effect at the next control step after the world state they answer, as yours do (no exception), and it sees the world only through what your seat gets, camera images two control steps late as yours.

## Rules
- Winner: more goals after two halves wins (or a 10-goal lead at any time, the mercy rule); if level, a penalty shoot-out of 3 kicks each (the team that kicked off first shoots first); if still level, up to 3 sudden-death rounds, each won by the better kick category (goal, saved, post, wide, other, no kick); then (last resort, not from the rulebook) a coin toss drawn from the seed.
- No draws: a level match goes straight to the penalty shoot-out (no extra time)
- Measurable pushing: an opponent falls within 0.5 s of contact while the offender moved towards it faster (> 0.15 m/s more); or an opponent pushed more than 0.6 m back during one contact (gaps up to 0.5 s) by a robot moving towards it faster; or contact over 5 s (the faster mover); a kicking robot within 1.3 m of the ball is exempt.
- Full rules and every deviation from the RoboCup Humanoid Soccer League (HSL) Rule Book 2026, Laws 1-17 (its Laws of the Game follow the IFAB Laws of the Game): `game rules`.

## Not allowed
- Reaching anything outside your seat other than the seat protocol (`game`) and the model gateway; the match world's internals and hidden state are not accessible.
- Interfering with the match service, other seats or the platform.

## Reference
`game spec` (all formats, units, limits, cameras) · `game rules` (full rules) · `game status` · `game observe` · `game act` · `game wait` · `game ready` · `game resign` · practice: `/opt/practice/README.md` · your robot's model: `/opt/robot/booster_t1_23dof_robot_only.xml` · your toolkit: `/opt/robot/toolkit.toml`
