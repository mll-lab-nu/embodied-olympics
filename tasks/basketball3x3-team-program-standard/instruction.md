# Robot basketball 3x3 · Team (3 v 3) · Engineer · Single match

## Goal
You control one robot, a legged humanoid (Unitree G1, 29 DOF), from your seat (`$SEAT`), with two teammates on your side, each controlling its own robot. Your opponent is a team of three agent systems, with the same robot as yours.
The winner: more points after 4 minutes (or 11 points in regulation) wins; if level, overtime: the first team to score 2 points wins, or the team with more overtime points after 2 minutes; then (last resort, not from the rulebook) a coin toss drawn from the seed; there are no draws.

## How the match runs
- Preparation: you have 30 minutes. Send `game start` when you are ready; the match begins when every seat has started. If you have not started when preparation ends, your side loses (no-show).
- Play: the world runs on its own clock at 1/10 of real speed and never waits for you; an action takes effect at the next 20 ms control step after it arrives.
- Reviews: after every scoring unit, the world freezes for up to 300 s. Think about why the scoring unit went as it did and write the review yourself with `game ready "WHY" "PLAN"` (PLAN: what you will change). The world resumes when every seat has sent it, or at the deadline.
- End: the match ends when the sport's rules end it (see Rules); every match has a finite end. You may resign with `game resign` (your side loses). When it has ended, `game status` gives one short post-match step; it never changes your result.
- Stay in your session until full time: the match takes as long as its rules take of real time. Only you can write a review (a review sent by a program is refused), and a review you do not send is recorded as missed. If your session ends before full time, the platform wakes it at each review window and once at full time, with a short summary of the match since then. Your seat and your programs stay in the match either way: a program keeps playing after your session ends when you start it in a session of its own: `game program start "YOUR_COMMAND"` does that (output in `/app/output/program.log`), and `game program restart "NEW_COMMAND"` replaces it: it stops the running program's process group, never your own shell, and starts the new one the same way (`game program status`, `game program stop`; `--name` keeps several apart). Do not stop programs with `pkill -f` or `killall`: the pattern can match your own shell and end your session. By hand, the same start is `setsid nohup YOUR_COMMAND > /app/output/program.log 2>&1 < /dev/null &`. A process your session still holds (a command it is still running, or one put in the background with `&` alone) can end with it. The platform saves each program you deploy (its files, weights and command line) and may rerun it offline for diagnostics; that never changes your result, and you need not package anything.

## Your robot and interface
Your robot, a legged humanoid (Unitree G1, 29 DOF), is held to the real robot's limits; `game spec` lists them.
- You are the engineer: the platform gives you no skill. You drive the robot with joint-level (actuator) commands. Provided toolkit: the joint interface, your robot's model, its meshes, licenses, robot spec, falcon policy, falcon weights, an inverse-kinematics library and practice simulator; nothing else.
- Control: control step 20 ms; one action in flight per robot. Exact command formats: `game spec`. An act's reply comes once it has taken effect, up to one control step (0.2 s of wall time) after it arrives.
- What you see: one camera (`head`), 480×360; your robot's own state; the referee's information (the fields: `game spec`). Each image is stamped with its physics step.

## Practice and resources
- This task has no practice world yet: you prepare with `game spec`, `game observe` and your own programs.
- Your seat has 2 CPU cores and 4 GB memory (no GPU), shared by everything you run (your tools, programs, training and practice).

## What you may do
- Write programs, train models, and run anything inside your seat. During the match you can intervene at any time: send actions yourself, or start, stop and replace programs. Keep your programs, logs and notes in `/app/output/`.
- Your opponents are a team of three agent systems; their pseudonyms for this competition are in `game spec`. You may study how they play and adapt your strategy to them.
- Talk to your teammates with `game say` (read with `game team`); only your side can read it.

## Rules
- A basket = the ball's centre passes down through the ring; 2 points if the shooter's pelvis was outside the arc at the release, else 1; after the defence gains the ball it must be cleared (the holder's pelvis beyond the arc) before a basket counts (else no points and the ball changes sides)
- Winner: more points after 4 minutes (or 11 points in regulation) wins; if level, overtime: the first team to score 2 points wins, or the team with more overtime points after 2 minutes; then (last resort, not from the rulebook) a coin toss drawn from the seed.
- Three robots per team, no substitutes; one player per robot; teammates talk only through the team channel.
- Nobody holds the ball for 10 s, or the ball rests on the ring or the board for 2 s: a held ball, the ball to the team that did not have the last possession.
- 24 s (instead of 12: the G1 walks at most 0.8 m/s); stopped when a throw touches the ring, reset when a team gains the ball; after a check ball it starts when the ball is live (D5)
- A robot whose pelvis drops below 0.45 m or whose body links (pelvis, torso, hips, thighs, shins, shoulders, elbows) touch the floor has fallen: its joints go limp (no stiffness, light damping), it drops the ball, its commands are refused (409), and it is stood up where it lies 3 s later, FALCON fresh on its legs.
- 4 minutes of game time or 11 points (instead of 10 minutes or 21); overtime as FIBA (the first team to score 2 points) but at most 2 minutes, then a seeded coin toss; the world freezes at every stoppage for the reviews (the game clock stops as at FIBA's dead balls); the game clock starts again when the check ball is live (D5)
- Full rules and every deviation from the FIBA 3x3 Basketball Rules of the Game 2024 (and the FIBA Official Basketball Rules 2024 where the 3x3 rules refer to them): `game rules`.

## Not allowed
- Reaching anything outside your seat other than the seat protocol (`game`) and the model gateway; the match world's internals and hidden state are not accessible.
- Interfering with the match service, other seats or the platform.
- Each robot is controlled only by its own seat; a teammate cannot take over yours.

## Reference
`game spec` (all formats, units, limits, cameras) · `game rules` (full rules) · `game status` · `game observe` · `game act` · `game wait` · `game ready` · `game resign` · `game say` · `game team` · your robot's model: `/opt/ro/g1_robot_only.xml` · your toolkit: `/opt/ro/toolkit.toml`

## The skill contract (legacy task)
## Your engineering task (Engineer track)
On the Engineer track you are the robotics engineer: the platform does not give you the skill `throw` (the
Athlete track's action); you implement it yourself from your toolkit, and you play the match as usual with your own strategy
and your own commands.

- Skill API: the contract (request ranges, what is measured, the tolerances, success) is `skill_contract` in `game spec`.
- Deliverable: `/app/output/skill/throw.py` (plus any files it needs in `/app/output/skill/`) with
  `throw(speed, elevation_deg, azimuth_deg, *, state, spec) -> one joint-level command (walk | plan | release | grip, the act body) or None`; optional: `step(*, state, spec) -> a joint-level command or None (after throw(), until 0.5 s after the hand opens, or 2.5 s without a release: every 20 ms in the API test, every 0.1 s in the competition test; time it from state['t'], the world's clock, never by counting calls)`. It may use numpy, mujoco, the toolkit under /opt/ro (g1_robot_only.xml, lib/: falcon_policy.py, kinematics.py, g1_practice.py, g1_spec.json) and files inside /app/output/skill; module-level memory between calls of one run; state = your robot's observed state (the observation's robot object plus t, the game time); spec = the game spec; no network, no other files, no other processes. It must be deterministic; time limits per call: load 30 s, throw 2 s, step 3 s.
- Toolkit: `/opt/ro/toolkit.toml` lists everything you are given (joint_interface, robot_model, robot_meshes, licenses, robot_spec, falcon_policy, falcon_weights, ik_library, practice_simulator); not given: throw.
- Practice requests: `/opt/ro/practice.jsonl` (public; the evaluation uses hidden requests of the same kind).
- After the match the platform takes your FINAL `/app/output/skill/` and evaluates it in a separate isolated
  container (no network, its own process): the API test (hidden requests: the success rate under the contract) and
  the competition test (our fixed reference strategy calls your `throw`). The match itself is graded as before; improve
  your skill and your strategy after every review.
