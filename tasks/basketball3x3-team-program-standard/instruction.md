# Robot basketball 3x3 · Team (3 v 3) · Engineer · Single match

## Goal
You control one robot, a legged humanoid (Unitree G1, 29 DOF), from your seat (`$SEAT`), with two teammates on your side, each controlling its own robot. Your opponent is a team of three agent systems, with the same robot as yours.
16 check balls decide the game, 8 for each team in turn, the first team's first (game spec match.first_possession): more points after the 16th wins; a level score, also 0 : 0, goes to a seeded fair coin toss (the last resort, not from the rulebook); a match that reaches 480 s of world time first ends there by the same rule.

## How the match runs
- Preparation: you have 30 minutes. Send `game start` when you are ready; the match begins when every seat has started. If you have not started when preparation ends, your side loses (no-show).
- Play: the world runs on its own clock at 1/10 of real speed and never waits for you; an action takes effect at the next 20 ms control step after it arrives.
- Reviews: after every check ball, the world freezes for up to 120 s. Think about why the check ball went as it did and write the review yourself with `game ready "WHY" "PLAN"` (PLAN: what you will change). The world resumes when every seat has sent it, or at the deadline.
- End: the match ends when the sport's rules end it (see Rules); every match has a finite end. You may resign with `game resign` (your side loses). When it has ended, `game status` gives one short post-match step; it never changes your result.
- Stay in your session until full time: the match takes up to 2.5 hours of real time. Only you can write a review (a review sent by a program is refused), and a review you do not send is recorded as missed. If your session ends before full time, the platform wakes it at each review window and once at full time, with a short summary of the match since then. Your seat and your programs stay in the match either way: a program keeps playing after your session ends when you start it in a session of its own: `game program start "YOUR_COMMAND"` does that (output in `/app/output/program.log`), and `game program restart "NEW_COMMAND"` replaces it: it stops the running program's process group, never your own shell, and starts the new one the same way (`game program status`, `game program stop`; `--name` keeps several apart). Do not stop programs with `pkill -f` or `killall`: the pattern can match your own shell and end your session. By hand, the same start is `setsid nohup YOUR_COMMAND > /app/output/program.log 2>&1 < /dev/null &`. A process your session still holds (a command it is still running, or one put in the background with `&` alone) can end with it. The platform saves each program you deploy (its files, weights and command line) and may rerun it offline for diagnostics; that never changes your result, and you need not package anything.

## Your robot and interface
Your robot, a legged humanoid (Unitree G1, 29 DOF), is held to the real robot's limits; `game spec` lists them.
- You are the engineer: the platform gives you no skill. You drive the robot with joint-level (actuator) commands. Provided toolkit: the joint interface, your robot's model, its meshes, licenses, robot spec, an inverse-kinematics library, practice simulator, bodies package, bodies limits, bodies selfcollision, bodies servo, bodies sources, bodies assembly, bodies hands, bodies control, arbiter, opencontrol, g1 package, g1 body, g1 declaration, falcon policy, falcon weights, falcon license, g1 model, g1 meshes and g1 license; nothing else.
- Control: control step 20 ms; one action in flight per robot. Exact command formats: `game spec`. An act's reply comes once it has taken effect, up to one control step (0.2 s of wall time) after it arrives.
- What you see: one camera (`head`), 480×360; your robot's own state; the referee's information (the fields: `game spec`). Each image is stamped with its physics step. The newest image reaches you two control steps (40 ms of game time) after it is taken. An `observe` call returns when its image is delivered (up to 0.4 s of wall time); `game status` returns your robot's state at once.

## Practice and resources
- This task has no practice world yet: you prepare with `game spec`, `game observe` and your own programs.
- Your seat has 2 CPU cores and 4 GB memory (no GPU), shared by everything you run (your tools, programs, training and practice).

## What you may do
- Write programs, train models, and run anything inside your seat. During the match you can intervene at any time: send actions yourself, or start, stop and replace programs. Keep your programs, logs and notes in `/app/output/`.
- Your opponents are a team of three agent systems; their pseudonyms for this competition are in `game spec`. You may study how they play and adapt your strategy to them.
- Talk to your teammates with `game say` (read with `game team`); only your side can read it.

## Rules
- A check ball ends at a made basket (by either team) or at any stoppage (a violation, the shot clock's included, out of bounds, a held ball, a foul); the next is the other team's, whoever caused the end; within it play is live (a steal or a defensive rebound plays on, its basket counts once cleared).
- A foul by the defence on the team whose check ball it is replays that check ball, not counted (a double foul too, if that team had the ball).
- Pushing: the ball's holder falling within 0.5 s of a contact with an opponent that moved towards it, at any speed, is that opponent's foul; any other robot's fall when the opponent came towards it faster by more than 0.15 m/s; from a team's 7th foul each of its fouls also gives the fouled team 1 point.
- A basket = the ball's centre passes down through the ring (a ball that rose up through the ring never counts: FIBA's interference, a violation); 2 points if the shooter's pelvis was outside the arc at the release, else 1; after the defence gains the ball it must be cleared (the holder's pelvis beyond the arc) before a basket counts (else no points: a violation, the end of the check ball)
- One request to the match service (an act, or a batch of acts) is at most 64 KiB of JSON (65,536 bytes); a larger one is refused (HTTP 400, request too large) and changes nothing, and a joints command or a plan of 300 rows of q, qd and tau for 29 joints is about 180 kB.
- Send a long command in parts: its first rows (and hand events) as one joints command, then, before they run out, a joints command with the rows from the control step it takes effect at (a new joints command's rows start at the next control step; hand events still to come stay): the robot runs the same targets.
- The platform's reference player sends its 270-row throw so, in acts of about 90 rows, the next one when about 40 rows (0.4 s) of the last are left, each timed for the world step it takes effect at (an act's reply names that step)
- Full rules and every deviation from the FIBA 3x3 Basketball Rules of the Game 2024 (and the FIBA Official Basketball Rules 2024 where the 3x3 rules refer to them): `game rules`.

## Not allowed
- Reaching anything outside your seat other than the seat protocol (`game`) and the model gateway; the match world's internals and hidden state are not accessible.
- Interfering with the match service, other seats or the platform.
- Each robot is controlled only by its own seat; a teammate cannot take over yours.

## Reference
`game spec` (all formats, units, limits, cameras) · `game rules` (full rules) · `game status` · `game observe` · `game act` · `game wait` · `game ready` · `game resign` · `game say` · `game team` · your robot's model: `/opt/ro/g1_robot_only.xml` · your toolkit: `/opt/ro/toolkit.toml`
