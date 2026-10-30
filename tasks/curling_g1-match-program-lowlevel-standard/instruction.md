# Curling (G1) · Fixed opponent · Engineer · Single match

## Goal
You control one robot, a legged humanoid (Unitree G1, 29 DOF), from seat `A`. Your opponent is a scripted player built into the world (one of the levels L1-L4, set for each match; `game spec` names it).
The winner: the higher total after 4 ends wins; if level, extra ends are played until a team scores, at most 3; if still level, the player with more chess-clock time left wins (match format: the scripted team's clock never runs, so a tie goes to it); if the clocks are equal too, (last resort, not from the rulebook) the player who had the hammer in end 1; there are no draws.

## How the match runs
- Preparation: you have 30 minutes. Send `game start` when you are ready; the match begins when every seat has started. If you have not started when preparation ends, your side loses (no-show).
- Play: you move on your turn; your chess clock (60 minutes) runs only on your turn. Nothing moves while you think.
- Reviews: after each of your actions, think about why it went as it did and write the review yourself with `game ready "WHY" "PLAN"` (PLAN: what you will change). Play goes on when it is recorded, and your clock runs until then.
- End: the match ends when the sport's rules end it (see Rules); every match has a finite end. You may resign with `game resign` (your side loses). When it has ended, `game status` gives one short post-match step; it never changes your result.
- Your seat stays in the match until it ends, whether or not your own session is still running. A program keeps playing after your session ends when you start it in a session of its own: `game program start "YOUR_COMMAND"` does that (output in `/app/output/program.log`), and `game program restart "NEW_COMMAND"` replaces it: it stops the running program's process group, never your own shell, and starts the new one the same way (`game program status`, `game program stop`; `--name` keeps several apart). Do not stop programs with `pkill -f` or `killall`: the pattern can match your own shell and end your session. By hand, the same start is `setsid nohup YOUR_COMMAND > /app/output/program.log 2>&1 < /dev/null &`. A process your session still holds (a command it is still running, or one put in the background with `&` alone) can end with it. The platform saves each program you deploy (its files, weights and command line) and may rerun it offline for diagnostics; that never changes your result, and you need not package anything.

## Your robot and interface
Your robot, a legged humanoid (Unitree G1, 29 DOF), is held to the real robot's limits; `game spec` lists them.
- You are the engineer: the platform gives you no skill. You drive the robot with joint-level (actuator) commands (`deliver`). Provided toolkit: the joint interface, deliver interface, delivery model, your robot's model, delivery numbers, rehearsal, g1 model, g1 body, g1 declaration, g1 package, g1 license, g1 meshes, g1 policy motion npz, g1 policy license unitree rl gym, robot library init, servo, selfcollision, limits, sources, assembly, hands, control init, arbiter, open control and an inverse-kinematics library; nothing else.
- Control: one action at a time, on your turn. Exact command formats: `game spec`.
- What you see: two cameras (`house`, `head`); the head camera is the real G1's Intel RealSense D435i colour camera (69.4 x 42.5 deg), fixed on the trunk where the real robot has it, tilted 47.6 deg down: the G1 has no neck; your robot stands ready in the hack whenever you observe, so its head camera shows the ice just ahead of the hack and the house camera shows the far house; your robot's own state; the referee's information (the fields: `game spec`). Each image is stamped with its physics step.

## Practice and resources
- A complete copy of this world runs in your seat at `/opt/practice` (same physics, robot, referee and action interface as the match; resettable; ground truth available; practice opponents: none). Read `/opt/practice/README.md`. It is available before, during and after play.
- Your seat has 6 CPU cores and 16 GB memory (no GPU), shared by everything you run (your tools, programs, training and practice).

## What you may do
- Write programs, train models, and run anything inside your seat. During the match you can intervene at any time: send actions yourself, or start, stop and replace programs. Keep your programs, logs and notes in `/app/output/`.
- Your opponent is a scripted player built into the world (one of the levels L1-L4, set for each match; `game spec` names it). You may study how it plays and adapt your strategy to it.
- The platform runs it under your information: it acts on its turn and sees the world only through what your seat gets. Declared exceptions, which concern information only (sport.toml asymmetry; `game spec` names those of your level): every level: the scripted team (every level) acts only on its own turn of the turn protocol and its throw takes effect at once, as your deliver does on yours (no action delay or latency for either side); it decides one throw from the stones at rest and that throw runs through the same G1 delivery as yours, so there is no timing to compare; L1, L2, L3, L4: the scripted team (levels 1-4) reads the true stone positions and the true ice scale kd (D8): you get the three cameras and the house image after each of your throws, and learn the ice from your own throws; a difficulty lever of the levels, as a home team knows its own ice; L4: the BOSS (level 4) also reads its own execution scatter's draw before each of its throws and cancels it, and the deliver commands you sent in this match (replayed without scatter to learn which spins you use) (D11); you never see its scatter, its commands or its program.

## Rules
- After all 10 stones of an end, the team with the stone closest to the tee (among stones in the house: centre distance < 1.829 + 0.145) scores one point for each of its stones in the house closer than the other team's closest stone; no stone in the house: a blank end.
- Winner: the higher total after 4 ends wins; if level, extra ends are played until a team scores, at most 3; if still level, the player with more chess-clock time left wins (match format: the scripted team's clock never runs, so a tie goes to it); if the clocks are equal too, (last resort, not from the rulebook) the player who had the hammer in end 1.
- No sweeping.
- No no-tick rule (R7 does not apply to mixed doubles either)
- At most 3 extra ends while tied; then the player with more chess-clock time left wins (official: extra ends until a team scores)
- 4 ends of 5 stones per team (official: 8 or 10 ends of 8 stones; mixed doubles, R17: 8 ends of 5 delivered stones and 1 placed stone per team)
- The ice's deceleration scale kd (hidden, drawn per match from 0.97-1.03, the same for both teams) is learnt during the match: there is no pre-game practice on the sheet. Match format: the scripted computer team plays on the true ice (it knows kd, like a home team on its own ice); you learn it from your throws.
- Full rules and every deviation from the World Curling, The Rules of Curling and Rules of Competition: `game rules`.

## Not allowed
- Reaching anything outside your seat other than the seat protocol (`game`) and the model gateway; the match world's internals and hidden state are not accessible.
- Interfering with the match service, other seats or the platform.

## Reference
`game spec` (all formats, units, limits, cameras) · `game rules` (full rules) · `game status` · `game observe` · `game act` · `game wait` · `game ready` · `game resign` · practice: `/opt/practice/README.md` · your robot's model: `/opt/robot/robot_only.xml` · your toolkit: `/opt/robot/toolkit.toml`
