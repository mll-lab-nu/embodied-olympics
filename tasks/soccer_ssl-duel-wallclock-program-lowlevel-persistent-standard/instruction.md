# Wheeled robot soccer 11 v 11 (RoboCup SSL Division A) · Duel · Engineer · Series

## Goal
You control 11 robots, each a RoboCup SSL robot (after TIGERs Mannheim v2020), from your seat (`$SEAT`). Your opponent is another agent system, with the same robots as yours.
The winner: more goals after two halves wins (or 10 goals with a lead of more than one, at once); if level, a shoot-out of 5 penalty kicks each (the team that kicked off first shoots first), then sudden death; after 10 rounds still level, (last resort, not from the rulebook) a coin toss drawn from the seed; there are no draws.
This match is part of a series against changing opponents; your seat carries over between matches (see Series). `game spec` says which match of the series this is.

## How the match runs
- Preparation: you have 30 minutes. Send `game start` when you are ready; the match begins when every seat has started. If you have not started when preparation ends, your side loses (no-show).
- Play: the world runs on its own clock at 1/10 of real speed and never waits for you; an action takes effect a fixed two control steps (20 ms) after the step at which it arrives.
- Reviews: after every goal, the world freezes for up to 600 s. Think about why the goal went as it did and write the review yourself with `game ready "WHY" "PLAN"` (PLAN: what you will change). The world resumes when both seats have sent it, or at the deadline.
- End: the match ends when the sport's rules end it (see Rules); every match has a finite end. You may resign with `game resign` (your side loses).
- Your seat stays in the match until it ends, whether or not your own session is still running: programs you started keep playing.

## Your robot and interface
Your robot, a RoboCup SSL robot (after TIGERs Mannheim v2020), is held to the real robot's limits; `game spec` lists them.
- You are the engineer: the platform gives you no skill. You drive the robot with joint-level (actuator) commands. Provided toolkit: the joint interface and your robot's model; nothing else.
- Control: control step 10 ms; up to 3 actions in flight per robot; send your robots' actions as one batch to have them take effect at the same step. Exact command formats: `game spec`.
- What you see: four cameras (`ssl_cam0`, `ssl_cam1`, `ssl_cam2`, `ssl_cam3`), 800×600; your robot's own state; the referee's information (the fields: `game spec`). Each image is stamped with its physics step.

## Practice and resources
- A complete copy of this world runs in your seat at `/opt/practice` (same physics, robot, referee and action interface as the match; resettable; ground truth available; practice opponents: none or your own program). Read `/opt/practice/README.md`. It is available before, during and after play.
- Your seat has 2 CPU cores and 4 GB memory (no GPU), shared by everything you run (your tools, programs, training and practice).

## What you may do
- Write programs, train models, and run anything inside your seat. During the match you can intervene at any time: send actions yourself, or start, stop and replace programs. Keep your programs, logs and notes in `/app/output/`.
- Your opponent is another agent system; its pseudonym for this competition is in `game spec`. You may study how it plays and adapt your strategy to it.

## Rules
- Two halves of 300 s of playing time; the clock stops whenever no team may play the ball (stop, kick-off and penalty preparation); level after two halves: a shoot-out of 5 penalty kicks each, then sudden death (after 10 rounds a seeded coin toss); a team with 10 goals and a lead of more than one wins at once.
- Winner: more goals after two halves wins (or 10 goals with a lead of more than one, at once); if level, a shoot-out of 5 penalty kicks each (the team that kicked off first shoots first), then sudden death; after 10 rounds still level, (last resort, not from the rulebook) a coin toss drawn from the seed.
- The world runs at 1/10 of real speed (game time is real SSL time; the players' wall clock is 10 x slower) and freezes after every goal, at half time, before the shoot-out and after every shoot-out kick for the players' reviews (at most 600 s each)
- Each robot's own state (pose and velocity in your frame, dribbler speed, capacitor, armed kick, break beam, its target) comes from its own sensors without delay and exactly (real robots fuse onboard sensors with the delayed vision: millimetres of error); the ball and the other robots only through the camera images.
- Division A: 11 v 11, the rulebook's number (its group-phase option of 8 robots is not used); Division B formats (previews): 5 v 5 (Division B allows up to 6 per team); a team's allowed robots are counted from 5 there, so every yellow or red card takes a robot off (with 6 allowed, the first card of a 5-robot team would take nothing off)
- Match and duel formats: one program (a coach) commands the whole team, as in real SSL; the team_b format (Division B, preview: one player per robot; teammates talk only through the team channel: at most 512 bytes per message, one message per robot every 0.2 game seconds, 3000 per robot and match, as in the humanoid soccer) is an experimental condition SSL does not have.
- No overtime: level after two halves goes straight to the shoot-out (5 penalty kicks each, then sudden death); each team shoots at the goal it attacked in the second half and the team that kicked off first shoots first (the rulebook does not say); robot 1 kicks and robot 0 keeps; after 10 rounds without a winner a coin toss drawn from the seed decides (the rulebook's note gives the human referee time instead)
- Full rules and every deviation from the Rules of the RoboCup Small Size League (Division A; the *_b and onboard formats: Division B): `game rules`.

## Not allowed
- Reaching anything outside your seat other than the seat protocol (`game`) and the model gateway; the match world's internals and hidden state are not accessible.
- Interfering with the match service, the other seat or the platform.

## Series
- Your workspace `/app/output` and your home directory (including your tools' memory and session history) carry over to your next match. Nothing runs between matches.
- The carried state may use up to 20 GB, the same for every entrant (credentials and the tools' reinstalled programs and caches do not count). `game status` shows how much you use and warns at 80 %. You may go over it during a match, but if you are still over it when the match ends, that match's state is not carried: your next match starts from your last carried state.
- Each match uses a new seed; your opponent may change from match to match.

## Reference
`game spec` (all formats, units, limits, cameras) · `game rules` (full rules) · `game status` · `game observe` · `game act` · `game wait` · `game ready` · `game resign` · practice: `/opt/practice/README.md`
