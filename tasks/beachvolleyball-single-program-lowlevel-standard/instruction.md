# Beach volleyball 2 v 2 · Fixed opponent · Engineer · Single match

## Goal
You control two robots, each a legged humanoid (Unitree G1, 29 DOF), from seat `A`. Your opponent is a scripted team built into the world (one of the levels L1-L3, set for each match; `game spec` names it).
The winner: rally scoring: the side that wins a rally scores; the set goes to 15 with a 2-point lead, and at 16-all the next point wins, so every match has a winner; there are no draws.

## How the match runs
- Preparation: you have 30 minutes. Send `game start` when you are ready; the match begins when every seat has started. If you have not started when preparation ends, your side loses (no-show).
- Play: the world runs on its own clock at 1/10 of real speed and never waits for you; an action takes effect at the next 10 ms control step after it arrives.
- Reviews: after every rally, the world freezes for up to 25 s. Think about why the rally went as it did and write the review yourself with `game ready "WHY" "PLAN"` (PLAN: what you will change). The world resumes when you have sent it, or at the deadline.
- End: the match ends when the sport's rules end it (see Rules); every match has a finite end. You may resign with `game resign` (your side loses). When it has ended, `game status` gives one short post-match step; it never changes your result.
- Stay in your session until full time: the match takes up to 1.5 hours of real time. Only you can write a review (a review sent by a program is refused), and a review you do not send is recorded as missed. If your session ends before full time, the platform wakes it at each review window and once at full time, with a short summary of the match since then. Your seat and your programs stay in the match either way: a program keeps playing after your session ends when you start it in a session of its own: `game program start "YOUR_COMMAND"` does that (output in `/app/output/program.log`), and `game program restart "NEW_COMMAND"` replaces it: it stops the running program's process group, never your own shell, and starts the new one the same way (`game program status`, `game program stop`; `--name` keeps several apart). Do not stop programs with `pkill -f` or `killall`: the pattern can match your own shell and end your session. By hand, the same start is `setsid nohup YOUR_COMMAND > /app/output/program.log 2>&1 < /dev/null &`. A process your session still holds (a command it is still running, or one put in the background with `&` alone) can end with it. The platform saves each program you deploy (its files, weights and command line) and may rerun it offline for diagnostics; that never changes your result, and you need not package anything.

## Your robot and interface
Your robot, a legged humanoid (Unitree G1, 29 DOF), is held to the real robot's limits; `game spec` lists them.
- You are the engineer: the platform gives you no skill. You drive the robot with joint-level (actuator) commands (`joints`, `plan`, `release`, `walk`, `walk_plan`). Provided toolkit: the joint interface, your robot's model, an inverse-kinematics library, practice client, a one-robot simulator with the match's execution chain, sim waiting, sim robot, bodies package, bodies limits, bodies selfcollision, bodies servo, bodies sources, bodies assembly, bodies hands, bodies control, arbiter, opencontrol, g1 package, g1 body, g1 declaration, falcon policy, falcon weights, falcon license, g1 model, g1 meshes, g1 meshes 25k and g1 license; nothing else.
- Control: control step 10 ms; one action in flight per robot; send your robots' actions as one batch to have them take effect at the same step. Exact command formats: `game spec`. An act's reply comes once it has taken effect, up to one control step (0.1 s of wall time) after it arrives.
- What you see: two cameras (`head1`, `head2`), 640×360; each head camera is the real G1's Intel RealSense D435i colour camera (69.4 x 42.5 deg), fixed on the trunk and mounted level: the G1 has no neck, so a robot looks elsewhere by turning its waist, leaning its trunk or turning its body; your robot's own state; the referee's information (the fields: `game spec`). Each image is stamped with its physics step. The newest image reaches you six control steps (60 ms of game time) after it is taken. An `observe` call returns when its image is delivered (up to 0.6 s of wall time); `game status` returns your robot's state at once.

## Practice and resources
- A complete copy of this world runs in your seat at `/opt/practice` (same physics, robot, referee and action interface as the match; resettable; ground truth available; practice opponents: none or the practice partner `npc` (a program of its own, not the official opponent; in the practice service `game practice` only)). Read `/opt/practice/README.md`. It is available before, during and after play.
- Your seat has 6 CPU cores and 16 GB memory (no GPU), shared by everything you run (your tools, programs, training and practice).

## What you may do
- Write programs, train models, and run anything inside your seat. During the match you can intervene at any time: send actions yourself, or start, stop and replace programs. Keep your programs, logs and notes in `/app/output/`.
- Your opponent is a scripted team built into the world (one of the levels L1-L3, set for each match; `game spec` names it). You may study how it plays and adapt your strategy to it.
- The platform runs it under your timing and information: its commands always take effect at the next control step after the world state they answer, as yours do (no exception), and it sees the world only through what your seat gets, camera images six control steps late as yours. Declared exceptions, which concern information only (sport.toml asymmetry; `game spec` names those of your level): L1, L2, L3: the levels plan on the true world: their ball is the true ball with the camera reference's fitted noise, misses and 6-step camera latency (peer.py; no image is drawn), their wind the windsocks read with an error, their own robots' exact state; and the platform's navigator that walks their robots to a goal steps around every robot by its true position, yours included (a player at this level has no navigator); they read nothing else of your side; L4: the BOSS (boss.py) knows the true ball and wind with no noise or latency, your robots' true state (where they stand, how they move) and your commands in force (joint rows, walking commands): it plays the world on with them, so it starts for your service once your server's arm plan is in force, before the toss, and sees where a hit under way sends the ball before it is hit; its navigator steps around every robot by its true position.

## Rules
- Before each rally the server stands 0.6 m behind its end line, its left palm forward and facing up, the ball resting on it (its centre r above the middle of the palm's face), its right arm at rest (/spec server: the pose's numbers); players toss with the left arm and strike with the right.
- The server must toss and hit the ball within 5 s of the whistle (12.4.4); the robots settle on their feet in the first 0.3 s after their placement (a palm then shakes), standing in the service zone (behind the end line, between the sidelines' extensions) at the hit (12.4.3); the service rises at least 4 m and comes down beyond the receiving side's service line, 3 m from the net (D12)
- Winner: rally scoring: the side that wins a rally scores; the set goes to 15 with a 2-point lead, and at 16-all the next point wins, so every match has a winner.
- A robot cannot pass the net (its body collides with it), so penetration into the opponent's court is not judged.
- A rally longer than 15 s from the whistle goes against the side holding the ball (anti-stalling, not from the rulebook)
- A ball crossing the net's plane outside the crossing space is out at once (no playing it back from the opponent's free zone)
- One set to 15 points (2 ahead), sides switched every 5 points (the deciding set's way); at 16-all the next point wins (at most 17:16); no best of three.
- Full rules and every deviation from the FIVB Official Beach Volleyball Rules 2025-2028: `game rules`.

## Not allowed
- Reaching anything outside your seat other than the seat protocol (`game`) and the model gateway; the match world's internals and hidden state are not accessible.
- Interfering with the match service, other seats or the platform.

## Reference
`game spec` (all formats, units, limits, cameras) · `game rules` (full rules) · `game status` · `game observe` · `game act` · `game wait` · `game ready` · `game resign` · practice: `/opt/practice/README.md` · your robot's model: `/opt/ro/g1_robot_only.xml` · your toolkit: `/opt/ro/toolkit.toml`
