# Table tennis (G1) · Fixed opponent · Engineer · Series

## Goal
You control one robot, a legged humanoid (Unitree G1, 29 DOF), from seat `A`. Your opponent is a scripted player built into the world (one of the levels L1-L3, set for each match; `game spec` names it).
First to 5 points; from 4:4 a lead of 2 is needed; at 6:6 the next point wins (7 at most).
This match is part of a series; your seat carries over between matches (see Series). `game spec` says which match of the series this is.

## How the match runs
- Preparation: you have 30 minutes. Send `game start` when you are ready; the match begins when every seat has started. If you have not started when preparation ends, your side loses (no-show).
- Play: the world runs on its own clock at 1/10 of real speed and never waits for you; an action takes effect a fixed one control step (10 ms) after the step at which it arrives.
- Reviews: after every point, the world freezes for up to 300 s. Think about why the point went as it did and write the review yourself with `game ready "WHY" "PLAN"` (PLAN: what you will change). The world resumes when you have sent it, or at the deadline.
- End: the match ends when the sport's rules end it (see Rules); every match has a finite end. You may resign with `game resign` (your side loses).
- Your seat stays in the match until it ends, whether or not your own session is still running: programs you started keep playing.

## Your robot and interface
Your robot, a legged humanoid (Unitree G1, 29 DOF), is held to the real robot's limits; `game spec` lists them.
- You are the engineer: the platform gives you no skill. You drive the robot with joint-level (actuator) commands (`joints`, `toss`, `walk`). Provided toolkit: the joint interface, your robot's model, robot sim, bodies package, bodies limits, bodies selfcollision, bodies servo, bodies sources, bodies assembly, bodies hands, bodies control, arbiter, opencontrol, g1 package, g1 body, g1 declaration, falcon policy, falcon weights, falcon license, agile policy, agile weights, agile license, unitree policy, unitree policy license, g1 model, g1 meshes and g1 license; nothing else.
- Control: control step 10 ms; up to 2 actions in flight per robot. Exact command formats: `game spec`.
- What you see: two cameras (`behind`, `side`), four frames 40 ms apart each, 480×360; your robot's own state; the referee's information (the fields: `game spec`). Each image is stamped with its physics step. The newest image reaches you six control steps (60 ms of game time) after it is taken.

## Practice and resources
- A complete copy of this world runs in your seat at `/opt/practice` (same physics, robot, referee and action interface as the match; resettable; ground truth available; practice opponents: none). Read `/opt/practice/README.md`. It is available before, during and after play.
- Your seat has 6 CPU cores and 16 GB memory (no GPU), shared by everything you run (your tools, programs, training and practice).

## What you may do
- Write programs, train models, and run anything inside your seat. During the match you can intervene at any time: send actions yourself, or start, stop and replace programs. Keep your programs, logs and notes in `/app/output/`.
- Your opponent is a scripted player built into the world (one of the levels L1-L3, set for each match; `game spec` names it). You may study how it plays and adapt your strategy to it.

## Rules
- After exactly one bounce on your half, hit the ball once so that it lands on your opponent's half, directly or after touching the net (the upper table edges count, the vertical sides do not); the same holds for your opponent's returns.
- You lose the point for a volley, a double hit, two bounces, a miss, a ball that lands on your own half or out, the ball touching any part of your robot but the blade while it is over or travelling towards your half, or your robot or racket touching the net assembly (touching the table is allowed).
- The receiver's 13th good return in a rally wins it the point (expedite rule).
- At 40 points played (lets included) the player ahead wins, at a level score the player who won the last point.
- The players serve (ITTF 2.6; state.you_serve, state.serve): you serve the first 2 points, your opponent the next 2, and so on; from 4:4 the service changes after every point. state.serve: phase waiting -> open (0.8 s after the previous point) -> tossed -> done; deadline_in_s.
- Toss within 5 s of the serve opening, else a failed service (the third loses the match).
- Toss: {type: toss, pos: [x, y, z], height}: the ball rests at pos for 0.1 s, then rises height metres (0.16 <= height <= 1.0); pos behind your end line and above the table (y <= -1.39, 0.02 <= z <= 0.9), within 0.9 m of your pelvis horizontally.
- Full rules and every deviation from the ITTF Laws of Table Tennis (ITTF Statutes 2025, chapter 2): `game rules`.

## Not allowed
- Reaching anything outside your seat other than the seat protocol (`game`) and the model gateway; the match world's internals and hidden state are not accessible.
- Interfering with the match service, other seats or the platform.

## Series
- Your workspace `/app/output` and your home directory (including your tools' memory and session history) carry over to your next match. Nothing runs between matches.
- The carried state may use up to 20 GB, the same for every entrant (credentials and the tools' reinstalled programs and caches do not count). `game status` shows how much you use and warns at 80 %. You may go over it during a match, but if you are still over it when the match ends, that match's state is not carried: your next match starts from your last carried state.
- Each match uses a new seed.

## Reference
`game spec` (all formats, units, limits, cameras) · `game rules` (full rules) · `game status` · `game observe` · `game act` · `game wait` · `game ready` · `game resign` · practice: `/opt/practice/README.md` · your robot's model: `/opt/ro/g1_robot_only.xml`
