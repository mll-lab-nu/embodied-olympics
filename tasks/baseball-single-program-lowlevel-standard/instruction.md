# Robot baseball · Fixed opponent · Engineer · Single match

## Goal
You control one robot, a legged humanoid (Unitree G1, 29 DOF), from seat `A`. Your opponent is a scripted player built into the world (one of the levels L1-L3, set for each match; `game spec` names it).
The winner: more runs; level after the extra innings (not from the rulebook): more hits; then (last resort) a drawing of lots made from the match seed before the game; there are no draws.

## How the match runs
- Preparation: you have 30 minutes. Send `game start` when you are ready; the match begins when every seat has started. If you have not started when preparation ends, your side loses (no-show).
- Play: the world runs on its own clock at 1/10 of real speed and never waits for you; an action takes effect at the next 10 ms control step after it arrives.
- Reviews: after every scoring unit, the world freezes for up to 600 s. Think about why the scoring unit went as it did and write the review yourself with `game ready "WHY" "PLAN"` (PLAN: what you will change). The world resumes when you have sent it, or at the deadline.
- End: the match ends when the sport's rules end it (see Rules); every match has a finite end. You may resign with `game resign` (your side loses).
- Your seat stays in the match until it ends, whether or not your own session is still running: programs you started keep playing.

## Your robot and interface
Your robot, a legged humanoid (Unitree G1, 29 DOF), is held to the real robot's limits; `game spec` lists them.
- You are the engineer: the platform gives you no skill. You drive the robot with joint-level (actuator) commands (`align`, `batch`, `drop_bat`, `joints`, `plan`, `release`, `walk`, `walk_plan`). Provided toolkit: the joint interface, robot model batter, robot model fielder, an inverse-kinematics library, robot sim, sim robots, bodies package, bodies limits, bodies servo, bodies selfcollision, bodies sources, bodies assembly, bodies hands, bodies control, arbiter, opencontrol, g1 package, g1 body, g1 declaration, falcon policy, falcon weights, falcon license, agile policy, agile weights, agile license, unitree policy, unitree policy config, unitree policy license, g1 model, g1 meshes, g1 meshes 25k and g1 license; nothing else.
- Control: control step 10 ms; one action in flight per robot. Exact command formats: `game spec`.
- What you see: three cameras (`batter`, `broadcast`, `centrefield`); your robot's own state; the referee's information (the fields: `game spec`). Each image is stamped with its physics step.

## Practice and resources
- This task has no practice world yet: you prepare with `game spec`, `game observe` and your own programs.
- Your seat has 2 CPU cores and 4 GB memory (no GPU), shared by everything you run (your tools, programs, training and practice).

## What you may do
- Write programs, train models, and run anything inside your seat. During the match you can intervene at any time: send actions yourself, or start, stop and replace programs. Keep your programs, logs and notes in `/app/output/`.
- Your opponent is a scripted player built into the world (one of the levels L1-L3, set for each match; `game spec` names it). You may study how it plays and adapt your strategy to it.

## Rules
- One inning (and at most three extra innings, each half starting with ghost runners on first and second); a half-inning ends at 3 outs or after 4 runs; still level: more hits, then the lot; the side that bats first (FIRST_PLAYER) is the visitors.
- Winner: more runs; level after the extra innings (not from the rulebook): more hits; then (last resort) a drawing of lots made from the match seed before the game.
- The pitcher has 15 s from its placing to release the ball (the pitch timer with the bases empty), else a ball; a pitch released with the pitcher's pelvis more than 0.6 m from the rubber is a ball (an illegal pitch; no balks)
- After every pitch the robots are placed for the next: the batter in the right-handed batter's box with its bat, the pitcher just behind the rubber with a new ball in its hand, the fielders at their side's stations (the default ones until the fielding side sets its own: align; where D11 allows)
- Only the batter-runner is a robot: the runners on base are ghost runners (shown, not robots): a hit moves every ghost runner as many bases as the batter-runner reached, a walk or a hit by pitch only the forced ones, an out none; ghost runners are never out (no force or tag on them, no double plays, sacrifice flies, steals, leads, tag-ups); no sliding.
- Four G1 field (the pitcher and three fielders, entities pitcher, fielder1-3) and one bats (entity batter); a backstop net stands in for the catcher; there is one batter robot a side (no batting order) and no substitutes; the five robots are the same five every half-inning: the side that bats commands robot `batter`, the side that fields the other four.
- Every release (a pitch, a fielder's throw) scatters the ball's direction once it has left the hand (20 ms after the release): its elevation and its heading each by 0.32 degree per m/s of its speed (sigma: 2.2 degrees at 7 m/s, 3.2 at 10 m/s; an estimate: the faster the arm, the less control), drawn from the side's own stream (sport rule 11: independent of the other side's, the same for a seat whichever side it plays)
- Full rules and every deviation from the MLB Official Baseball Rules (OBR): `game rules`.

## Not allowed
- Reaching anything outside your seat other than the seat protocol (`game`) and the model gateway; the match world's internals and hidden state are not accessible.
- Interfering with the match service, other seats or the platform.

## Reference
`game spec` (all formats, units, limits, cameras) · `game rules` (full rules) · `game status` · `game observe` · `game act` · `game wait` · `game ready` · `game resign`
