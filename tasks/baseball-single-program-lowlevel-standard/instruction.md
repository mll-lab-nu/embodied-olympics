# Robot baseball · Fixed opponent · Engineer · Single match

## Goal
You control five robots, each a legged humanoid (Unitree G1, 29 DOF), from seat `A`. Your opponent is a scripted team built into the world (one of the levels L1-L4, set for each match; `game spec` names it).
The winner: more runs; level after the two innings (not from the rulebook): more hits; then (last resort) a drawing of lots made from the match seed before the game; there are no draws.

## How the match runs
- Preparation: you have 30 minutes. Send `game start` when you are ready; the match begins when every seat has started. If you have not started when preparation ends, your side loses (no-show).
- Play: the world runs on its own clock at 1/5 of real speed and never waits for you; an action takes effect at the next 10 ms control step after it arrives.
- Reviews: after every scoring unit, the world freezes for up to 120 s. Think about why the scoring unit went as it did and write the review yourself with `game ready "WHY" "PLAN"` (PLAN: what you will change). The world resumes when you have sent it, or at the deadline.
- End: the match ends when the sport's rules end it (see Rules); every match has a finite end. You may resign with `game resign` (your side loses). When it has ended, `game status` gives one short post-match step; it never changes your result.
- Stay in your session until full time: the match takes up to 1.5 hours of real time. Only you can write a review (a review sent by a program is refused), and a review you do not send is recorded as missed. If your session ends before full time, the platform wakes it at each review window and once at full time, with a short summary of the match since then. Your seat and your programs stay in the match either way: a program keeps playing after your session ends when you start it in a session of its own: `game program start "YOUR_COMMAND"` does that (output in `/app/output/program.log`), and `game program restart "NEW_COMMAND"` replaces it: it stops the running program's process group, never your own shell, and starts the new one the same way (`game program status`, `game program stop`; `--name` keeps several apart). Do not stop programs with `pkill -f` or `killall`: the pattern can match your own shell and end your session. By hand, the same start is `setsid nohup YOUR_COMMAND > /app/output/program.log 2>&1 < /dev/null &`. A process your session still holds (a command it is still running, or one put in the background with `&` alone) can end with it. The platform saves each program you deploy (its files, weights and command line) and may rerun it offline for diagnostics; that never changes your result, and you need not package anything.

## Your robot and interface
Your robot, a legged humanoid (Unitree G1, 29 DOF), is held to the real robot's limits; `game spec` lists them.
- You are the engineer: the platform gives you no skill. You drive the robot with joint-level (actuator) commands (`align`, `batch`, `drop_bat`, `joints`, `plan`, `release`, `walk`, `walk_plan`). Provided toolkit: the joint interface, robot model batter, robot model fielder, an inverse-kinematics library, a one-robot simulator with the match's execution chain, sim robots, sim field, bodies package, bodies limits, bodies servo, bodies selfcollision, bodies sources, bodies assembly, bodies hands, bodies control, arbiter, opencontrol, g1 package, g1 body, g1 declaration, falcon policy, falcon weights, falcon license, g1 model, g1 meshes, g1 meshes 25k and g1 license; nothing else.
- Control: control step 10 ms; one action in flight per robot; send your robots' actions as one batch to have them take effect at the same step. Exact command formats: `game spec`. An act's reply comes once it has taken effect, up to one control step (0.05 s of wall time) after it arrives.
- What you see: three cameras (`b1`, `broadcast`, `centrefield`); your robot's own state; the referee's information (the fields: `game spec`). Each image is stamped with its physics step. The newest image reaches you nine control steps (90 ms of game time) after it is taken. An `observe` call returns when its image is delivered (up to 0.45 s of wall time); `game status` returns your robot's state at once.

## Practice and resources
- A complete copy of this world runs in your seat at `/opt/practice` (same physics, robot, referee and action interface as the match; resettable; ground truth available; practice opponents: none or the practice partner `partner` (a program of its own, not the official opponent; in the practice service `game practice` only)). Read `/opt/practice/README.md`. It is available before, during and after play.
- Your seat has 2 CPU cores and 4 GB memory (no GPU), shared by everything you run (your tools, programs, training and practice).

## What you may do
- Write programs, train models, and run anything inside your seat. During the match you can intervene at any time: send actions yourself, or start, stop and replace programs. Keep your programs, logs and notes in `/app/output/`.
- Your opponent is a scripted team built into the world (one of the levels L1-L4, set for each match; `game spec` names it). You may study how it plays and adapt your strategy to it.
- The platform runs it under your timing and information: its commands always take effect at the next control step after the world state they answer, as yours do (no exception), and it sees the world only through what your seat gets, camera images nine control steps late as yours. Declared exceptions, which concern information only (sport.toml asymmetry; `game spec` names those of your level): L1, L2, L3: its sight is a geometric model of the broadcast, centre-field and its own fielders' head cameras (no image drawn: the frame budget): a look every 5 control steps at the ball as it was 3 steps before (your images are 9 steps old), the head cameras posed as they are now; its noise and misses fitted to the camera reference (D13); L4: the BOSS reads the true world state instead of cameras: the ball's position, velocity and spin, every robot's state (your runners too) and the umpire's contact calls (D14); L4: the BOSS reads your commands at the control step they take effect: your batter's rows sent before its pitch that turn the waist 0.5 rad are a committed swing, and it throws its chase pitch (D14).

## Rules
- Winner: more runs; level after the two innings (not from the rulebook): more hits; then (last resort) a drawing of lots made from the match seed before the game.
- The pitcher has 15 s from its placing to release the ball with the bases empty, 18 s with a runner on base (the 2026 pitch timer), else a ball; a pitch released with the pitcher's pelvis more than 0.6 m from the rubber is a ball (an illegal pitch; no balks, rules.py D12: Little League Majors' sources conflict and the G1 makes no deceptive motions)
- A fallen robot (D6), on either side, is in the G1's damping state until it is stood up 3 s later: each motor's torque is -8 N m s/rad times its joint's speed (Unitree's damping command), with no position target, walking policy or gravity torque; its commands are refused. Why: a G1 is stopped in this state, and a damped motor only brakes its joint, so a fallen robot uses no power (the power caps)
- Full rules and every deviation from the MLB Official Baseball Rules (OBR): `game rules`.

## Not allowed
- Reaching anything outside your seat other than the seat protocol (`game`) and the model gateway; the match world's internals and hidden state are not accessible.
- Interfering with the match service, other seats or the platform.

## Reference
`game spec` (all formats, units, limits, cameras) · `game rules` (full rules) · `game status` · `game observe` · `game act` · `game wait` · `game ready` · `game resign` · practice: `/opt/practice/README.md` · your toolkit: `/opt/ro/toolkit.toml`
