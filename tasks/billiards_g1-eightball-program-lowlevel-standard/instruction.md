# Billiards (G1) · Fixed opponent · Engineer · Single match

## Goal
You control one robot, a legged humanoid (Unitree G1, 29 DOF), from seat `A`. Your opponent is a scripted player built into the world (one of the levels L1-L4, set for each match; `game spec` names it).
The winner: the rack is won by potting the 8 legally in the called pocket after clearing your group and lost by an illegal 8 (before your group is cleared, in a pocket not called, on a foul, off the table); at the 60-shot limit the player with fewer balls left in its group wins (an open table counts as 7); if level, the player with more chess-clock time left (eightball: the scripted opponent's clock never runs, so a tie goes to it); if the clocks are equal too, (last resort, not from the rulebook) the player who did not break; there are no draws.

## How the match runs
- Preparation: you have 30 minutes. Send `game start` when you are ready; the match begins when every seat has started. If you have not started when preparation ends, your side loses (no-show).
- Play: you move on your turn; your chess clock (60 minutes) runs only on your turn. Nothing moves while you think.
- Reviews: after each of your actions, think about why it went as it did and write the review yourself with `game ready "WHY" "PLAN"` (PLAN: what you will change). Play goes on when it is recorded, and your clock runs until then.
- End: the match ends when the sport's rules end it (see Rules); every match has a finite end. You may resign with `game resign` (your side loses). When it has ended, `game status` gives one short post-match step; it never changes your result.
- Your seat stays in the match until it ends, whether or not your own session is still running. A program keeps playing after your session ends when you start it in a session of its own: `game program start "YOUR_COMMAND"` does that (output in `/app/output/program.log`), and `game program restart "NEW_COMMAND"` replaces it: it stops the running program's process group, never your own shell, and starts the new one the same way (`game program status`, `game program stop`; `--name` keeps several apart). Do not stop programs with `pkill -f` or `killall`: the pattern can match your own shell and end your session. By hand, the same start is `setsid nohup YOUR_COMMAND > /app/output/program.log 2>&1 < /dev/null &`. A process your session still holds (a command it is still running, or one put in the background with `&` alone) can end with it. The platform saves each program you deploy (its files, weights and command line) and may rerun it offline for diagnostics; that never changes your result, and you need not package anything.

## Your robot and interface
Your robot, a legged humanoid (Unitree G1, 29 DOF), is held to the real robot's limits; `game spec` lists them.
- You are the engineer: the platform gives you no skill. You drive the robot with joint-level (actuator) commands (`stroke`). Provided toolkit: the joint interface, stroke stage, stroke codec, grip, kit package, g1 model, g1 body, g1 declaration, g1 package, g1 license, g1 meshes, g1 policy motion npz, g1 policy license unitree rl gym, robot library init, servo, selfcollision, limits, sources, assembly, hands, control init, arbiter and an inverse-kinematics library; nothing else.
- Control: one action at a time, on your turn. Exact command formats: `game spec`.
- What you see: one camera (`head`), 1280×720; the head camera is the real G1's Intel RealSense D435i colour camera (69.4 x 42.5 deg), fixed on the trunk where the real robot has it, tilted 47.6 deg down: the G1 has no neck, so your robot looks elsewhere by where it stands and by turning its waist or leaning its trunk (a look's q); your robot's own state; the referee's information (the fields: `game spec`). Each image is stamped with its physics step.

## Practice and resources
- A practice service runs next to your seat (`game practice`; `http://practice:8100/` explains it): copies of this world that you reset and step yourself; practice opponents: none. It is available before, during and after play.
- Your seat has 4 CPU cores and 16 GB memory (no GPU), shared by everything you run (your tools, programs, training and practice).

## What you may do
- Write programs, train models, and run anything inside your seat. During the match you can intervene at any time: send actions yourself, or start, stop and replace programs. Keep your programs, logs and notes in `/app/output/`.
- Your opponent is a scripted player built into the world (one of the levels L1-L4, set for each match; `game spec` names it). You may study how it plays and adapt your strategy to it.
- The platform runs it under your information: it acts on its turn and sees the world only through what your seat gets. Declared exceptions, which concern information only (sport.toml asymmetry; `game spec` names those of your level): L4: the BOSS plans on the true ball positions instead of the head camera's images; L4: before each shot the BOSS strokes its best candidates (at most 6) for real on the true table and plays the one whose outcomes score best; the robot's stroke is deterministic, so the stroke it plays is the one it tried, but the trials do not use the real execution scatter (drawn from the seed only when the shot is played): each trial scores the measured stroke at five fixed scatter points (none, and one sigma either way in aim and in speed); L4: after each of your shots the BOSS reads your call and the cue direction your joint command produced (the stroke's measurement, before the scatter), estimates how precisely you aim and judges the table its trials leave you with that estimate; you never see its commands (levels 1-3 read nothing of yours).

## Rules
- Balls potted on a foul stay down; after a foul the other player has ball in hand anywhere.
- With ball in hand above the head string you cannot ask for an object ball above it to be spotted.
- Every shot after the break is called explicitly (a ball and a pocket, or safety): no obvious shots.
- A foul on the break gives the other player ball in hand above the head string (no option to accept the table)
- The 8 pocketed on the break is always spotted and the breaker continues if the break was legal (no re-break option)
- A miscue is not simulated: a contact farther than 0.5 ball radii from the centre is played with the tip offset clipped to 0.5.
- A ball the robot, its cue or its bridge touches before the tip meets the cue ball is a foul and the touched ball stays where it was (the stroke stage does not move balls); the shot ends there.
- Full rules and every deviation from the WPA Rules of Play, section 4 (8-Ball) with the general rules (section 1) and fouls (section 3): `game rules`.

## Not allowed
- Reaching anything outside your seat other than the seat protocol (`game`) and the model gateway; the match world's internals and hidden state are not accessible.
- Interfering with the match service, other seats or the platform.

## Reference
`game spec` (all formats, units, limits, cameras) · `game rules` (full rules) · `game status` · `game observe` · `game act` · `game wait` · `game ready` · `game resign` · practice: `game practice` · your toolkit: `/opt/robot/toolkit.toml`
