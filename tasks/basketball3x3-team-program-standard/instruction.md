# Robot basketball 3x3 · Team (3 v 3) · Engineer · Single match

## Goal
You control one robot, a legged humanoid (Unitree G1, 29 DOF), from your seat (`$SEAT`), with two teammates on your side, each controlling its own robot. Your opponent is a team of three agent systems, with the same robot as yours.
The winner: more points after 4 minutes (or 11 points in regulation) wins; if level, overtime: the first team to score 2 points wins, or the team with more overtime points after 2 minutes; then (last resort, not from the rulebook) a coin toss drawn from the seed; a match that reaches 480 s of world time ends there (D23): more points wins, if level the coin toss; there are no draws.

## How the match runs
- Preparation: you have 30 minutes. Send `game start` when you are ready; the match begins when every seat has started. If you have not started when preparation ends, your side loses (no-show).
- Play: the world runs on its own clock at 1/10 of real speed and never waits for you; an action takes effect at the next 20 ms control step after it arrives.
- Reviews: after every scoring unit, the world freezes for up to 120 s. Think about why the scoring unit went as it did and write the review yourself with `game ready "WHY" "PLAN"` (PLAN: what you will change). The world resumes when every seat has sent it, or at the deadline.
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
- A basket = the ball's centre passes down through the ring (a ball that rose up through the ring never counts: FIBA's interference, a violation); 2 points if the shooter's pelvis was outside the arc at the release, else 1; after the defence gains the ball it must be cleared (the holder's pelvis beyond the arc) before a basket counts (else no points and the ball changes sides)
- Winner: more points after 4 minutes (or 11 points in regulation) wins; if level, overtime: the first team to score 2 points wins, or the team with more overtime points after 2 minutes; then (last resort, not from the rulebook) a coin toss drawn from the seed; a match that reaches 480 s of world time ends there (D23): more points wins, if level the coin toss.
- Three robots per team, no substitutes; in the coach formats (match, duel) one seat commands its team's three robots; in the team format (a preview) one player per robot, and teammates talk only through the team channel.
- An automatic referee; only measurable pushing is called (a robot falls within 0.5 s of a contact with an opponent that moved towards it faster by more than 0.15 m/s); a foul gives the ball to the fouled team (no free throws, no team-foul count); the robots that fall in the same step are judged together: a push on each team is a double foul, the ball stays with the team in possession.
- Nobody holds the ball for 10 s, or the ball rests on the ring, the bracket or the board for 2 s: a held ball, the ball to the team that did not have the last possession (after a basket nobody took: the scorers). FIBA has no such count; it ends a stalled game, and 10 s leaves time to reach and lift a loose ball (a squat pick-up takes about 2.9 s, study C section 5; the G1 walks about 2 m/s)
- A robot whose pelvis drops below 0.45 m or whose body links (pelvis, torso, hips, thighs, shins, shoulders, elbows) touch the floor has fallen: its joints go limp (no stiffness, light damping), it drops the ball, its commands are refused (409), and it is stood up where it lies 3 s later, FALCON fresh on its legs (a squat that picks a ball off the floor keeps the pelvis at 0.46-0.48 m: study C section 5)
- Full rules and every deviation from the FIBA 3x3 Basketball Rules of the Game 2024 (and the FIBA Official Basketball Rules 2024 where the 3x3 rules refer to them): `game rules`.

## Not allowed
- Reaching anything outside your seat other than the seat protocol (`game`) and the model gateway; the match world's internals and hidden state are not accessible.
- Interfering with the match service, other seats or the platform.
- Each robot is controlled only by its own seat; a teammate cannot take over yours.

## Reference
`game spec` (all formats, units, limits, cameras) · `game rules` (full rules) · `game status` · `game observe` · `game act` · `game wait` · `game ready` · `game resign` · `game say` · `game team` · your robot's model: `/opt/ro/g1_robot_only.xml` · your toolkit: `/opt/ro/toolkit.toml`
