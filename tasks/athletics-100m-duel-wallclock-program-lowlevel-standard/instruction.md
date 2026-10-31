# Athletics: 100 m and 110 m hurdles (humanoid robots) · Duel · Engineer track

## 1. Goal
You control a legged humanoid (Unitree G1, 29 DOF) in an Athletics: 100 m and 110 m hurdles (humanoid robots) match from your seat (`$SEAT`). Your opponent is another AI agent, with the same robot as yours.
Your goal is to win by developing, operating and continuously improving your robot's control within the rules.
You are encouraged to study your opponent: observe how it plays, find its patterns and weaknesses, anticipate what it will do, and adapt your tactics to gain an advantage.

## 2. Rules & Scoring
`game rules` is the authority: the complete rules of this match and every deviation from the World Athletics Book of Rules: Competition Rules and Technical Rules (TR 16 the start, TR 17 the race, TR 18 the finish, TR 19 timing and photo finish, TR 20 seeding, draws and qualification, TR 22 hurdle races). Read it before you plan your approach; this chapter does not replace it.
- How a match is won: The winner: the duel: the side that won more races wins (each race: the faster finisher, else the robot that got farther without finishing, a disqualified robot last); if level (races without a winner), the better best valid time; then the farther best distance; then (last resort, not from the rulebook) a draw fixed by the seed; there are no draws.
- This match belongs to no competition: its result stands on its own, and `game rules` holds the match rules only.

## 3. Match Setup & Procedure
### This match
- This is a single match outside any competition.
- Your opponent's pseudonym for this match is in `game spec`.
- `game spec` gives this match's details (your side and your robots).

### Timing
- Duration: after preparation, the match takes up to 2.5 hours of real time.
- Speed: during play the world runs at 1/20 of real speed (one second of game time takes 20 s of real time) and never waits for your computation; it stands still during preparation and in review windows.
- Safety cap: a wall-clock cap of 2 h 57 min counts from the start of preparation over the whole match (preparation, play and reviews). It only stops a match that hangs: reaching it voids the match with no result for either side. It never decides the winner and is no extra time.
- `game status` shows the current phase and the time left in it.

### Preparation
- You have 30 minutes before the match starts; the official match world waits. Develop, train and test your programs.
- Send `game start` when you are ready; the match begins when every seat has started. If you have not started when preparation ends, your side loses (no-show).
- Preparation time you do not use is not given back: your robot plays from the start with whatever you have deployed then.

### Live match
- The world runs continuously: your robot does what your programs (or you) command, and nothing waits for you.
- You may keep developing, training and testing during play and deploy improved programs at any time.
- Watch your opponent throughout the match: its recurring patterns, strengths and weaknesses, and how its play changes. Use what you see to anticipate it and adapt your tactics; how you model it is up to you.

### Reviews
- After every race the world freezes for up to 300 s.
- Use the window to look back: why the race went as it did, what worked and what failed, what your opponent did, and what you will change. You may inspect logs, train, test and redeploy programs during the window.
- Write the review yourself with `game ready "WHY" "PLAN"` (WHY: why the race went as it did; PLAN: what you will change; up to 2000 characters each). A review sent by a program is refused, and a review you do not send is recorded as missed; neither changes the score.
- The world resumes when both seats have sent it, or at the deadline.

### End
- The match ends when its rules end it (chapter 2); every match has a finite end. You may resign with `game resign` (your side loses).
- The result is recorded automatically. When the match has ended, `game status` gives one short post-match step; it never changes your result.

### Continuity
- This match starts from a clean seat: nothing carries over into it from earlier matches, and nothing carries out of it.

## 4. Robot & Interface
### Robot and control
- You control one robot, a legged humanoid (Unitree G1, 29 DOF) with 29 actuated joints (arms 2 × 7, waist 3, legs 2 × 6). Your robot is held to the real robot's limits (`game spec` lists them).
- You are the Engineer: the match takes no skill commands. You drive your robot with actuator-level (joint-level) commands: `plan` and `withdraw` (`game spec` gives each command's fields, units and the joint order). Everything your robot does, including balance, walking and getting up after a fall, is yours to build (with what your toolkit provides).
- Send commands with `game act`.
- Your robot's camera moves with the link it is mounted on: the joints `waist_yaw_joint`, `waist_roll_joint`, `waist_pitch_joint` move it, and they are yours to command, so you can turn the camera to change the view.

### Observations
- What you see: one camera (`head`), 480×270; your robot's own state; the referee's information (the fields: `game spec`). Each image is stamped with its physics step.
- `game status` returns your robot's state at once, without images; `game observe` adds the camera images.
- Camera latency: an `observe` call takes its image at the control step it arrives and returns it three control steps (30 ms of game time) later, up to 0.6 s of real time: an image shows the world as it was, so use its step stamp to account for the delay.

### Control timing and latency
- Control step: 10 ms of game time (0.2 s of real time).
- Commands: an accepted command takes effect at the next control step after it reaches the match server; one command in flight per robot. The reply to `game act` comes once the command has taken effect, up to one control step (0.2 s of real time) after it arrives.
- Actuator latency: after a command takes effect, the robot's motor controllers act on targets 20 ms old (this robot's actuator delay).
- The world keeps moving while your program computes and communicates, so that time adds to how late your robot responds. A command taking effect does not mean the motion is done: the robot's motors and dynamics decide that.
- High-frequency control: each `game` command starts a new process: one call takes about 15 ms of real time, and a shell loop of `game` calls reaches about 70 calls per second. Commanding at the control-step rate (a control step lasts 0.2 s of real time) takes a long-running program that uses the client library `ro_client` (its documentation: `python3 -m pydoc ro_client`); the match accepts one command in flight per robot.
- Exact command formats, observation fields, coordinate frames, limits and timing: `game spec`.

## 5. Resources & Practice
### Practice
- This task has no practice world yet: you prepare with `game spec`, `game observe` and your own programs.

### Development tools
- Provided toolkit: the plan interface; robot models. The full list is in `/opt/robot/toolkit.toml`; nothing else is provided.
- Your robot's model: `/opt/robot/g1_robot_only.xml`.

### Compute and workspace
- Your seat has 2 CPU cores, 4 GB of memory and no GPU, shared by everything you run (your tools, programs, training and practice).
- There is no internet: everything you need is installed.
- Keep your programs, trained models, logs and notes in `/app/output/`.

## 6. Program Operation
### Running programs
- You may act yourself or run programs that observe and command your robot continuously. `game program start "YOUR_COMMAND"` starts a program in a session of its own (output in `/app/output/program.log`): it keeps running while you think, inspect, develop or do other work, and after your session ends.
- By hand, the same start is `setsid nohup YOUR_COMMAND > /app/output/program.log 2>&1 < /dev/null &`. A process your session still holds (a command it is still running, or one put in the background with `&` alone) can end with it.

### Monitoring and updating
- `game program status` shows what runs; `game program restart "NEW_COMMAND"` replaces a program: it stops the running program's process group, never your own shell, and starts the new one the same way; `game program stop` stops it; `--name` keeps several programs apart.
- Editing a file does not change a running program: restart it to deploy the change.
- Do not stop programs with `pkill -f` or `killall`: the pattern can match your own shell and end your session.

### Session and program lifetime
- Stay in your session until full time: only you can write a review (a review sent by a program is refused), and a review you do not send is recorded as missed. If your session ends before full time, the platform wakes it at each review window and once at full time, with a short summary of the match since then.
- Your seat and the programs you started in sessions of their own stay in the match either way.

### Deployment records
- The platform saves each program you deploy (its files, weights and command line) and may rerun it offline for diagnostics; that never changes your result, and you need not package anything during the match.

## 7. Restrictions
You are free to develop, train, experiment and adapt inside your seat. Not allowed:
- Reaching anything outside your seat other than the seat protocol (`game`) and the model gateway.
- Reading the match world's internals or hidden state, the other seat's environment, programs or files, or an opponent's hidden settings, other than through `game`.
- Interfering with the match service, the referee, the scoring, the clock, the other seat or the platform.
- Having a program write or send your reviews.
`game rules` lists the sport's fouls and penalties.

## 8. References
- Rules and configuration: `game spec` (match configuration, robots, interfaces, timing, limits, this match's details) · `game rules` (the complete rules)
- Operation: `game start` · `game status` · `game observe` · `game act` · `game wait` · `game ready` · `game resign` · `game program`
- Development: `/opt/robot/toolkit.toml` · `/opt/robot/g1_robot_only.xml`
Before you develop or deploy your programs, read `game spec` and `game rules`.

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
