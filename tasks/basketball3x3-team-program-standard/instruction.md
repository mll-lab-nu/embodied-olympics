# Robot basketball 3x3 · Team (3 v 3) · Engineer track

## 1. Goal
You control a legged humanoid (Unitree G1, 29 DOF) in a Robot basketball 3x3 match from your seat (`$SEAT`), with two teammates on your side, each controlling its own robot. Your opponent is a team of three AI agents, one per robot, with the same robot as yours.
Your goal is to win by developing, operating and continuously improving your robot's control within the rules.
You are encouraged to study your opponents: observe how they play, find their patterns and weaknesses, anticipate what they will do, and adapt your tactics to gain an advantage.

## 2. Rules & Scoring
`game rules` is the authority: the complete rules of this match and every deviation from the FIBA 3x3 Basketball Rules of the Game 2024 (and the FIBA Official Basketball Rules 2024 where the 3x3 rules refer to them). Read it before you plan your approach; this chapter does not replace it.
- How a match is won: The winner: more points after 4 minutes (or 11 points in regulation) wins; if level, overtime: the first team to score 2 points wins, or the team with more overtime points after 2 minutes; then (last resort, not from the rulebook) a coin toss drawn from the seed; there are no draws.
- This match belongs to no competition: its result stands on its own, and `game rules` holds the match rules only.

## 3. Match Setup & Procedure
### This match
- This is a single match outside any competition.
- Your opponents' pseudonyms for this match are in `game spec`.
- Talk to your teammates with `game say` (read with `game team`); only your side can read it.
- `game spec` gives this match's details (your side and your robots).

### Timing
- Duration: this match declares no expected length; it lasts as long as its rules take.
- Speed: during play the world runs at 1/10 of real speed (one second of game time takes 10 s of real time) and never waits for your computation; it stands still during preparation and in review windows.
- Safety cap: a wall-clock cap of 2 h counts from the start of preparation over the whole match (preparation, play and reviews). It only stops a match that hangs: reaching it voids the match with no result for either side. It never decides the winner and is no extra time.
- `game time` shows the current phase and the time left in it, in one line with the other clocks that count (preparation, review window, match time where it has a limit, safety cap); `game status` carries the same numbers under `deadlines`.

### Preparation
- You have 30 minutes before the match starts; the official match world waits. Develop, train and test your programs.
- Send `game start` when you are ready; the match begins when every seat has started. If you have not started when preparation ends, your side loses (no-show).
- Preparation time you do not use is not given back: your robot plays from the start with whatever you have deployed then.
- If your model service cannot be reached during preparation, the time you lost is added to your own preparation deadline, up to 10 minutes in all (the safety cap moves with it); `game time` then shows it as `given_back`.

### Live match
- The world runs continuously: your robot does what your programs (or you) command, and nothing waits for you.
- You may keep developing, training and testing during play and deploy improved programs at any time.
- Watch your opponents throughout the match: their recurring patterns, strengths and weaknesses, and how their play changes. Use what you see to anticipate them and adapt your tactics; how you model them is up to you.

### Reviews
- After every scoring unit the world freezes for up to 300 s.
- Use the window to look back: why the scoring unit went as it did, what worked and what failed, what your opponents did, and what you will change. You may inspect logs, train, test and redeploy programs during the window.
- Write the review yourself with `game ready --unit N "WHY" "PLAN"` (N: the scoring unit you review, `review_unit` in `game status` during the window; WHY: why the scoring unit went as it did; PLAN: what you will change; up to 2000 characters each). A review sent by a program is refused, and a review you do not send is recorded as missed; neither changes the score. A review whose window has closed is refused (it is never filed under a later scoring unit).
- The world resumes when every seat has sent it, or at the deadline.

### End
- The match ends when its rules end it (chapter 2); every match has a finite end. You may resign with `game resign` (your side loses).
- The result is recorded automatically. When the match has ended, `game status` gives one short post-match step; it never changes your result.

### Continuity
- This match starts from a clean seat: nothing carries over into it from earlier matches, and nothing carries out of it.

## 4. Robot & Interface
### Robot and control
- You control one robot, a legged humanoid (Unitree G1, 29 DOF) with 29 actuated joints (arms 2 × 7, waist 3, legs 2 × 6). Your robot is held to the real robot's limits (`game spec` lists them).
- You are the Engineer: the match takes no skill commands. You drive your robot with actuator-level (joint-level) commands: `walk`, `plan`, `release` and `grip` (`game spec` gives each command's fields, units and the joint order). How you prepare and what you build is up to you.
- Send commands with `game act`.

### Observations
- What you see: one camera (`head`), 480×360; your robot's own state; the referee's information (the fields: `game spec`). Each image is stamped with its physics step.
- `game status` returns your robot's state at once, without images; `game observe` adds the camera images.

### Control timing and latency
- Control step: 20 ms of game time (0.2 s of real time).
- Commands: an accepted command takes effect at the next control step after it reaches the match server; one command in flight per robot. The reply to `game act` comes once the command has taken effect, up to one control step (0.2 s of real time) after it arrives.
- Actuator latency: this robot adds no actuator delay after a command takes effect.
- The world keeps moving while your program computes and communicates, so that time adds to how late your robot responds. A command taking effect does not mean the motion is done: the robot's motors and dynamics decide that.
- High-frequency control: each `game` command starts a new process: one call takes about 15 ms of real time, and a shell loop of `game` calls reaches about 70 calls per second. Commanding at the control-step rate (a control step lasts 0.2 s of real time) takes a long-running program that uses the client library `ro_client` (its documentation: `python3 -m pydoc ro_client`); the match accepts one command in flight per robot.
- Exact command formats, observation fields, coordinate frames, limits and timing: `game spec`.

## 5. Resources & Practice
### Practice
- This task has no practice world yet: you prepare with `game spec`, `game observe` and your own programs.

### Development tools
- Provided toolkit: the joint interface; robot models; a simulator of your robot; kinematics libraries; learned controllers (policies and their weights). The full list is in `/opt/ro/toolkit.toml`.
- Platform policy: FALCON's lower-body actor (LeCAR-Lab's released G1 walking and balance policy, MIT licence): its NumPy code and weights are in your toolkit (module `falcon_policy`); every 20 ms it maps a velocity command (vx, vy, wz) and the waist angles to the targets of the legs and the waist.
- Your robot's model: `/opt/ro/g1_robot_only.xml`.

### Compute and workspace
- Your seat has 16 vCPUs (hardware threads), 32 GB of memory and no GPU, shared by everything you run (your tools, programs, training and practice).
- There is no internet: everything you need is installed.
- Keep your programs, trained models, logs and notes in `/app/output/`.

## 6. Program Operation
### Running programs
- You may act yourself or run programs that observe and command your robot continuously. `game program start "YOUR_COMMAND"` starts a program in a session of its own (output in `/app/output/program.log`): it keeps running while you think, inspect, develop or do other work, and after your session ends.
- By hand, the same start is `setsid nohup YOUR_COMMAND > /app/output/program.log 2>&1 < /dev/null &`. A process your session still holds (a command it is still running, or one put in the background with `&` alone) can end with it.
- Your seat's environment holds the match's address in `SIM_URL` (`http://sim:8000`) and the seat's id in `SEAT`: `game`, `ro_client` and the programs you start reach the match through them.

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
- Reading the match world's internals or hidden state, other seats' environments, programs or files, or an opponent's hidden settings, other than through `game`.
- Interfering with the match service, the referee, the scoring, the clock, other seats or the platform.
- Having a program write or send your reviews.
- Controlling a teammate's robot: each robot is controlled only by its own seat.
`game rules` lists the sport's fouls and penalties.

## 8. References
- Rules and configuration: `game spec` (match configuration, robots, interfaces, timing, limits, this match's details) · `game rules` (the complete rules)
- Operation: `game start` · `game time` · `game status` · `game observe` · `game act` · `game wait` · `game ready` · `game resign` · `game program` · `game say` · `game team`
- Development: `/opt/ro/toolkit.toml` · `/opt/ro/g1_robot_only.xml`
Before you develop or deploy your programs, read `game spec` and `game rules`.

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
