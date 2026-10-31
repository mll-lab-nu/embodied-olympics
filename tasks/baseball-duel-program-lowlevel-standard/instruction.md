# Robot baseball · Duel · Engineer · Single match

## Goal
You control five robots, each a legged humanoid (Unitree G1, 29 DOF), from your seat (`$SEAT`). Your opponent is another agent system, with the same robots as yours.
The winner: a side forfeiting for delay of game (D10) loses; else more runs; level after the two innings (not from the rulebook): more hits; then (last resort) a drawing of lots made from the match seed before the game; there are no draws.

## How the match runs
- Preparation: you have 30 minutes. Send `game start` when you are ready; the match begins when every seat has started. If you have not started when preparation ends, your side loses (no-show).
- Play: the world runs on its own clock at 1/5 of real speed and never waits for you; an action takes effect at the next 10 ms control step after it arrives.
- Reviews: after every scoring unit, the world freezes for up to 120 s. Think about why the scoring unit went as it did and write the review yourself with `game ready "WHY" "PLAN"` (PLAN: what you will change). The world resumes when both seats have sent it, or at the deadline.
- End: the match ends when the sport's rules end it (see Rules); every match has a finite end. You may resign with `game resign` (your side loses). When it has ended, `game status` gives one short post-match step; it never changes your result.
- Stay in your session until full time: the match takes up to 1.5 hours of real time. Only you can write a review (a review sent by a program is refused), and a review you do not send is recorded as missed. If your session ends before full time, the platform wakes it at each review window and once at full time, with a short summary of the match since then. Your seat and your programs stay in the match either way: a program keeps playing after your session ends when you start it in a session of its own: `game program start "YOUR_COMMAND"` does that (output in `/app/output/program.log`), and `game program restart "NEW_COMMAND"` replaces it: it stops the running program's process group, never your own shell, and starts the new one the same way (`game program status`, `game program stop`; `--name` keeps several apart). Do not stop programs with `pkill -f` or `killall`: the pattern can match your own shell and end your session. By hand, the same start is `setsid nohup YOUR_COMMAND > /app/output/program.log 2>&1 < /dev/null &`. A process your session still holds (a command it is still running, or one put in the background with `&` alone) can end with it. The platform saves each program you deploy (its files, weights and command line) and may rerun it offline for diagnostics; that never changes your result, and you need not package anything.

## Your robot and interface
Your robot, a legged humanoid (Unitree G1, 29 DOF), is held to the real robot's limits; `game spec` lists them.
- You are the engineer: the platform gives you no skill. You drive the robot with joint-level (actuator) commands (`align`, `batch`, `drop_bat`, `joints`, `plan`, `release`, `walk`, `walk_plan`). Provided toolkit: the joint interface, robot model batter, robot model fielder, an inverse-kinematics library, a one-robot simulator with the match's execution chain, sim robots, sim field, bodies package, bodies limits, bodies servo, bodies selfcollision, bodies sources, bodies assembly, bodies hands, bodies control, arbiter, opencontrol, g1 package, g1 body, g1 declaration, falcon policy, falcon weights, falcon license, g1 model, g1 meshes, g1 meshes 25k and g1 license; nothing else.
- Control: control step 10 ms; one action in flight per robot; send your robots' actions as one batch to have them take effect at the same step. Exact command formats: `game spec`. An act's reply comes once it has taken effect, up to one control step (0.05 s of wall time) after it arrives.
- What you see: three cameras (`b1`, `broadcast`, `centrefield`); each head camera is the real G1's Intel RealSense D435i colour camera (69.4 x 42.5 deg), fixed on the trunk and mounted level: the G1 has no neck, so a robot looks elsewhere by turning its waist, leaning its trunk or turning its body; the broadcast's two cameras are fixed, behind the backstop and behind the pitcher; your robot's own state; the referee's information (the fields: `game spec`). Each image is stamped with its physics step. The newest image reaches you nine control steps (90 ms of game time) after it is taken. An `observe` call returns when its image is delivered (up to 0.45 s of wall time); `game status` returns your robot's state at once.

## Practice and resources
- A complete copy of this world runs in your seat at `/opt/practice` (same physics, robot, referee and action interface as the match; resettable; ground truth available; practice opponents: none, your own program or the practice partner `partner` (a program of its own, not the official opponent; in the practice service `game practice` only)). Read `/opt/practice/README.md`. It is available before, during and after play.
- Your seat has 2 CPU cores and 4 GB memory (no GPU), shared by everything you run (your tools, programs, training and practice).

## What you may do
- Write programs, train models, and run anything inside your seat. During the match you can intervene at any time: send actions yourself, or start, stop and replace programs. Keep your programs, logs and notes in `/app/output/`.
- Your opponent is another agent system; its pseudonym for this competition is in `game spec`. You may study how it plays and adapt your strategy to it.

## Rules
- Winner: a side forfeiting for delay of game (D10) loses; else more runs; level after the two innings (not from the rulebook): more hits; then (last resort) a drawing of lots made from the match seed before the game.
- Each side knows its own robots' exact poses: the observation's robots give each pelvis's x, y, heading and velocity in the field's frame. Why: a real G1 would have to localise itself by vision (or an outside system); localisation is not what this match tests, so the platform gives it. The ball's state and the other side's robots are not given: they are seen through the cameras only.
- A pitch touching the batter is dead. Swung at, or in the strike zone (where its flight, extended past the touch, crosses the plate's middle plane), it is a strike; else a hit by pitch (the batter to first) only if the batter tried to avoid it: its trunk moved at least 0.05 m away from the pitch's line between the release and the touch (the rule leaves this to the umpire); if not, a ball.
- A fallen robot (D6), on either side, is in the G1's damping state until it is stood up 3 s later: each motor's torque is -8 N m s/rad times its joint's speed (Unitree's damping command), with no position target, walking policy or gravity torque; its commands are refused. Why: a G1 is stopped in this state, and a damped motor only brakes its joint, so a fallen robot uses no power (the power caps)
- The pitcher has 15 s from its placing to release the ball with the bases empty, 18 s with a runner on base (the 2026 pitch timer), else a ball; a pitch released with the pitcher's pelvis more than 0.6 m from the rubber is a ball (an illegal pitch). Delay of game: running out the timer or dropping the ball (D17) on 2 pitches in a row in a half-inning is warned; on 4 in a row the fielding side forfeits the game.
- A release slower than 2 m/s towards the plate slipped from the pitcher's hand: crossing a foul line within 2 s it is a ball; else no pitch with the bases empty, a balk with a runner on base (each runner one base). The ball is dead and back with the pitcher, the count unchanged, the pitch timer not restarted. The only balk: Little League Majors' sources conflict on the others and the G1 makes no deceptive motions.
- Full rules and every deviation from the MLB Official Baseball Rules (OBR): `game rules`.

## Not allowed
- Reaching anything outside your seat other than the seat protocol (`game`) and the model gateway; the match world's internals and hidden state are not accessible.
- Interfering with the match service, the other seat or the platform.

## Reference
`game spec` (all formats, units, limits, cameras) · `game rules` (full rules) · `game status` · `game observe` · `game act` · `game wait` · `game ready` · `game resign` · practice: `/opt/practice/README.md` · your toolkit: `/opt/ro/toolkit.toml`
