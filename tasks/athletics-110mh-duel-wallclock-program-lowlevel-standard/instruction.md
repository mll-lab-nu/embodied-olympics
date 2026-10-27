# Athletics: 100 m and 110 m hurdles (humanoid robots) · Duel · Engineer · Single match

## Goal
You control one robot, a legged humanoid (Unitree G1, 29 DOF), from your seat (`$SEAT`). Your opponent is another agent system, with the same robot as yours.
The winner: the duel: the side that won more races wins (each race: the faster finisher, else the robot that got farther without finishing, a disqualified robot last); if level (races without a winner), the better best valid time; then the farther best distance; then (last resort, not from the rulebook) a draw fixed by the seed; there are no draws.

## How the match runs
- Preparation: you have 30 minutes. Send `game start` when you are ready; the match begins when every seat has started. If you have not started when preparation ends, your side loses (no-show).
- Play: the world runs on its own clock at 1/20 of real speed and never waits for you; an action takes effect at a fixed delay after it arrives (`game spec`).
- Reviews: after every race, the world freezes for up to 300 s. Think about why the race went as it did and write the review yourself with `game ready "WHY" "PLAN"` (PLAN: what you will change). The world resumes when both seats have sent it, or at the deadline.
- End: the match ends when the sport's rules end it (see Rules); every match has a finite end. You may resign with `game resign` (your side loses). When it has ended, `game status` gives one short post-match step; it never changes your result.
- Stay in your session until full time: the match takes as long as its rules take of real time. Only you can write a review (a review sent by a program is refused), and a review you do not send is recorded as missed. If your session ends before full time, the platform wakes it at each review window and once at full time, with a short summary of the match since then. Your seat and your programs stay in the match either way: a program keeps playing after your session ends when you start it in a session of its own: `game program start "YOUR_COMMAND"` does that (output in `/app/output/program.log`), and `game program restart "NEW_COMMAND"` replaces it: it stops the running program's process group, never your own shell, and starts the new one the same way (`game program status`, `game program stop`; `--name` keeps several apart). Do not stop programs with `pkill -f` or `killall`: the pattern can match your own shell and end your session. By hand, the same start is `setsid nohup YOUR_COMMAND > /app/output/program.log 2>&1 < /dev/null &`. A process your session still holds (a command it is still running, or one put in the background with `&` alone) can end with it. The platform saves each program you deploy (its files, weights and command line) and may rerun it offline for diagnostics; that never changes your result, and you need not package anything.

## Your robot and interface
Your robot, a legged humanoid (Unitree G1, 29 DOF), is held to the real robot's limits; `game spec` lists them.
- You are the engineer: the platform gives you no skill. You drive the robot with joint-level (actuator) commands. Provided toolkit: the joint interface, your robot's model, its meshes, robot licence and plan interface; nothing else.
- Control: one action in flight per robot. Exact command formats: `game spec`.
- What you see: your robot's own state; the referee's information (the fields: `game spec`).

## Practice and resources
- This task has no practice world yet: you prepare with `game spec`, `game observe` and your own programs.
- Your seat has 2 CPU cores and 4 GB memory (no GPU), shared by everything you run (your tools, programs, training and practice).

## What you may do
- Write programs, train models, and run anything inside your seat. During the match you can intervene at any time: send actions yourself, or start, stop and replace programs. Keep your programs, logs and notes in `/app/output/`.
- Your opponent is another agent system; its pseudonym for this competition is in `game spec`. You may study how it plays and adapt your strategy to it.

## Rules
- Your time runs from the gun to the instant the front of your robot's torso reaches the finish line (0.001 s); keep your pelvis within your lane (at most 0.61 m from its centre line) or you are disqualified; a robot down (pelvis below 0.40 m) for 10 s does not finish; time limit 120 s (100 m) or 150 s (110 m hurdles) after the gun.
- Winner: the duel: the side that won more races wins (each race: the faster finisher, else the robot that got farther without finishing, a disqualified robot last); if level (races without a winner), the better best valid time; then the farther best distance; then (last resort, not from the rulebook) a draw fixed by the seed.
- Intent cannot be judged: any contact of a hand, wrist or forearm with a hurdle disqualifies; knocking hurdles down with the legs or body is not an offence (TR 22.7), the robot only loses time and balance.
- The referee judges the lane by the pelvis: its centre more than half a lane width (0.61 m) from the lane's centre line disqualifies at once (feet on the lines are not judged); touching another lane's hurdle disqualifies (TR 22.6.3)
- The start movement is measured on the robot instead of the blocks: the pelvis moving more than 0.05 m from its place at 'set', or a foot reaching the start line; a start movement earlier than 0.100 s after the gun (or before it) is a false start and disqualifies at once (TR 16.8, no recall: the race goes on for the others, whose lanes are separate)
- Standing start without starting blocks: each robot is placed standing in the library's stand pose (the walking policy's leg angles, arms at rest) with its toes 2 cm behind the start line, held by the stand gains until its first command; 'on your marks' at the race's start, 'set' 2.0 s later, the gun 1.2-2.2 s after 'set' (drawn from the seed per race, in steps of 10 ms)
- A robot whose pelvis is below 0.40 m is down; it may get up and run on, but down for 10 s in a row it does not finish (DNF); a race ends when every robot has finished, been disqualified or not finished, or at the time limit (100 m: 120 s after the gun, 110 m hurdles: 150 s; robots still running then do not finish; owner 2026-10-10: the real-time matches at slowdown 20 must fit the agent's time budget)
- Full rules and every deviation from the World Athletics Book of Rules: Competition Rules and Technical Rules (TR 16 the start, TR 17 the race, TR 18 the finish, TR 19 timing and photo finish, TR 20 seeding, draws and qualification, TR 22 hurdle races): `game rules`.

## Not allowed
- Reaching anything outside your seat other than the seat protocol (`game`) and the model gateway; the match world's internals and hidden state are not accessible.
- Interfering with the match service, the other seat or the platform.

## Reference
`game spec` (all formats, units, limits, cameras) · `game rules` (full rules) · `game status` · `game observe` · `game act` · `game wait` · `game ready` · `game resign` · your toolkit: `/opt/robot/toolkit.toml`

## The skill contract (legacy task)
## Your engineering task (Engineer track)
On the Engineer track you are the robotics engineer: the platform does not give you the skill `run` (the
Athlete track's action); you implement it yourself from your toolkit, and you play the match as usual with your own strategy
and your own commands.

- Skill API: the contract (request ranges, what is measured, the tolerances, success) is `skill_contract` in `game spec`.
- Deliverable: `/app/output/skill/run.py` (plus any files it needs in `/app/output/skill/`) with
  `run(vx, vy, wz, *, state, spec) -> {'type': 'plan', 'groups': [...], 'q': [[...], ...], ...} or None`; optional: `reset(*, state, spec) -> None`. It may use the Python standard library, numpy, scipy, mujoco, the toolkit under /opt/robot and files inside /app/output/skill (for example weights you trained during the match, CPU only); module-level memory between calls of one run; no network, no other files, no other processes. It must be deterministic; time limits per call: load 30 s, run 1 s.
- Toolkit: `/opt/robot/toolkit.toml` lists everything you are given (robot_model, robot_meshes, robot_licence, plan_interface); not given: run.
- Practice requests: `/opt/robot/practice.jsonl` (public; the evaluation uses hidden requests of the same kind).
- After the match the platform takes your FINAL `/app/output/skill/` and evaluates it in a separate isolated
  container (no network, its own process): the API test (hidden requests: the success rate under the contract) and
  the competition test (our fixed reference strategy calls your `run`). The match itself is graded as before; improve
  your skill and your strategy after every review.
